"""Train a small causal byte Transformer on one immutable 24-repository exchange.

README and directed-exchange documents share one byte vocabulary but remain
separately scored. Repository-level train/validation/challenge partitions are
inherited from the TEMP exchange corpus contract. Challenge data is evaluated
only after validation-only checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tempsynth.causal_byte_transformer import (
    CausalByteTransformer,
    CausalByteTransformerConfig,
)
from tempsynth.byte_ngram import BOS, ByteNGramModel
from scripts.train_exchange_byte_lm import load_exchange_corpus


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def collect_partition_documents(corpora: dict, split: str) -> dict[str, list[dict]]:
    result = {}
    for corpus_name, partitions in sorted(corpora.items()):
        documents = sorted(
            partitions[split],
            key=lambda item: item["document_id"],
        )
        result[corpus_name] = documents
    return result


def join_documents(documents: list[dict]) -> bytes:
    separator = b"\n\n<|DOCUMENT_BOUNDARY|>\n"
    return separator.join(item["content"] for item in documents)


def byte_unigram_bits_per_byte(train_bytes: bytes, evaluation_bytes: bytes) -> float:
    counts = [1] * 256
    for value in train_bytes:
        counts[value] += 1
    total = sum(counts)
    loss = sum(-math.log2(counts[value] / total) for value in evaluation_bytes)
    return loss / max(len(evaluation_bytes), 1)


def _as_tensor(raw: bytes) -> torch.Tensor:
    return torch.tensor(list(raw), dtype=torch.long)


def evaluation_windows(
    raw: bytes,
    sequence_length: int,
    *,
    stride: int | None = None,
) -> list[tuple[int, list[int]]]:
    """Return overlapping windows scoring each target once after a 64-token warmup."""
    if len(raw) <= sequence_length:
        raise ValueError("evaluation corpus must exceed the model context length")
    stride = stride or max(1, sequence_length // 2)
    starts = list(range(0, max(1, len(raw) - sequence_length), stride))
    last_start = len(raw) - sequence_length - 1
    if last_start not in starts:
        starts.append(last_start)
    seen: set[int] = set()
    windows = []
    warmup = max(1, sequence_length - stride)
    for start in starts:
        positions = []
        for position in range(warmup, sequence_length):
            target_index = start + position + 1
            if target_index < len(raw) and target_index not in seen:
                seen.add(target_index)
                positions.append(position)
        if positions:
            windows.append((start, positions))
    if not windows:
        raise ValueError("no evaluation targets were produced")
    return windows


@torch.inference_mode()
def evaluate_bits_per_byte(
    model: CausalByteTransformer,
    raw: bytes,
    *,
    batch_size: int = 16,
) -> float:
    """Score overlapping causal windows, with identical target positions for all baselines."""
    model.eval()
    sequence_length = model.config.sequence_length
    windows = evaluation_windows(raw, sequence_length)
    total_loss = 0.0
    total_tokens = 0

    for batch_start in range(0, len(windows), batch_size):
        batch = windows[batch_start : batch_start + batch_size]
        x = torch.tensor(
            [list(raw[start : start + sequence_length]) for start, _ in batch],
            dtype=torch.long,
        )
        y = torch.tensor(
            [list(raw[start + 1 : start + sequence_length + 1]) for start, _ in batch],
            dtype=torch.long,
        )
        logits = model(x)
        losses = F.cross_entropy(
            logits.reshape(-1, 256), y.reshape(-1), reduction="none"
        ).view(len(batch), sequence_length)
        mask = torch.zeros((len(batch), sequence_length), dtype=torch.bool)
        for row, (_, positions) in enumerate(batch):
            mask[row, positions] = True
        total_loss += float(losses[mask].sum().item())
        total_tokens += int(mask.sum().item())

    return total_loss / max(total_tokens, 1) / math.log(2.0)

def _ngram_byte_denominator(
    model: ByteNGramModel,
    context: tuple[int, ...],
    cache: dict[tuple[int, ...], float],
) -> float:
    denominator = cache.get(context)
    if denominator is None:
        denominator = sum(model.probability(context, symbol) for symbol in range(256))
        if denominator <= 0:
            raise RuntimeError("byte n-gram produced a zero byte probability mass")
        cache[context] = denominator
    return denominator


def byte_ngram_bits_per_byte(model: ByteNGramModel, raw: bytes) -> float:
    """Evaluate a byte-renormalized statistical model on the same target positions."""
    if len(raw) < 2:
        raise ValueError("evaluation corpus must contain at least two bytes")
    cache: dict[tuple[int, ...], float] = {}
    total_loss = 0.0
    for index in range(1, len(raw)):
        context = tuple(raw[max(0, index - model.order):index]) if model.order else ()
        denominator = _ngram_byte_denominator(model, context, cache)
        probability = model.probability(context, raw[index]) / denominator
        total_loss -= math.log2(max(probability, 1e-300))
    return total_loss / (len(raw) - 1)


@torch.inference_mode()
def evaluate_hybrid_mixture_grid(
    model: CausalByteTransformer,
    ngram: ByteNGramModel,
    raw: bytes,
    alphas: list[float],
    *,
    batch_size: int = 64,
) -> dict[float, float]:
    """Evaluate normalized probability mixtures; alpha is the n-gram weight."""
    if len(raw) < 2 or not alphas:
        raise ValueError("mixture evaluation requires data and at least one alpha")
    if any(not 0.0 <= alpha <= 1.0 for alpha in alphas):
        raise ValueError("mixture weights must lie in [0, 1]")
    model.eval()
    sequence_length = model.config.sequence_length
    losses = {alpha: 0.0 for alpha in alphas}
    denominator_cache: dict[tuple[int, ...], float] = {}
    total_tokens = len(raw) - 1

    for batch_start in range(1, len(raw), batch_size):
        indices = list(range(batch_start, min(len(raw), batch_start + batch_size)))
        contexts = [
            raw[max(0, index - sequence_length):index]
            for index in indices
        ]
        lengths = [len(context) for context in contexts]
        max_length = max(lengths)
        x = torch.zeros((len(contexts), max_length), dtype=torch.long)
        for row, context in enumerate(contexts):
            x[row, :len(context)] = torch.tensor(list(context), dtype=torch.long)

        logits = model(x)
        rows = torch.arange(len(indices))
        last_positions = torch.tensor(lengths, dtype=torch.long) - 1
        last_logits = logits[rows, last_positions].float()
        model_probabilities = torch.softmax(last_logits.double(), dim=-1)
        targets = torch.tensor([raw[index] for index in indices], dtype=torch.long)
        p_model = model_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1).tolist()

        p_ngram = []
        for index in indices:
            context = tuple(raw[max(0, index - ngram.order):index]) if ngram.order else ()
            denominator = _ngram_byte_denominator(ngram, context, denominator_cache)
            p_ngram.append(ngram.probability(context, raw[index]) / denominator)

        for alpha in alphas:
            batch_loss = 0.0
            for neural_probability, statistical_probability in zip(p_model, p_ngram):
                probability = (
                    (1.0 - alpha) * neural_probability
                    + alpha * statistical_probability
                )
                batch_loss -= math.log2(max(probability, 1e-300))
            losses[alpha] += batch_loss

    return {alpha: loss / total_tokens for alpha, loss in losses.items()}

def train_model(
    train_bytes: bytes,
    validation_bytes: bytes,
    *,
    steps: int = 300,
    batch_size: int = 16,
    seed: int = 20261227,
    eval_interval: int = 50,
) -> tuple[CausalByteTransformer, dict[str, Any]]:
    if len(train_bytes) < 512 or len(validation_bytes) < 2:
        raise ValueError("training and validation corpora are too small")
    if steps < 1 or batch_size < 1 or eval_interval < 1:
        raise ValueError("steps, batch_size and eval_interval must be positive")

    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    config = CausalByteTransformerConfig()
    model = CausalByteTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    data = _as_tensor(train_bytes)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_validation = float("inf")
    best_state = None
    history = []
    started = time.perf_counter()

    for step in range(1, steps + 1):
        starts = torch.randint(
            low=0,
            high=len(data) - config.sequence_length - 1,
            size=(batch_size,),
            generator=generator,
        )
        x = torch.stack(
            [data[int(start) : int(start) + config.sequence_length] for start in starts]
        )
        y = torch.stack(
            [data[int(start) + 1 : int(start) + config.sequence_length + 1] for start in starts]
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % eval_interval == 0 or step == steps:
            validation_bpb = evaluate_bits_per_byte(model, validation_bytes)
            history.append({
                "step": step,
                "training_cross_entropy_nats": float(loss.detach().item()),
                "validation_bits_per_byte": validation_bpb,
            })
            if validation_bpb < best_validation:
                best_validation = validation_bpb
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError("no validation checkpoint was selected")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    return model, {
        "best_validation_bits_per_byte": best_validation,
        "history": history,
        "steps": steps,
        "selected_step": min(history, key=lambda item: item["validation_bits_per_byte"])["step"],
        "training_seconds": elapsed,
    }


def train_exchange_causal_model(
    exchange_dir: Path,
    output_dir: Path,
    *,
    steps: int = 300,
    batch_size: int = 16,
    seed: int = 20261227,
) -> dict[str, Any]:
    manifest, corpora = load_exchange_corpus(exchange_dir)
    partitions = {
        split: collect_partition_documents(corpora, split)
        for split in ("train", "validation", "challenge")
    }
    joined = {
        split: {
            name: join_documents(documents)
            for name, documents in grouped.items()
        }
        for split, grouped in partitions.items()
    }
    train_bytes = b"\n\n<|CORPUS_README|>\n" + joined["train"]["readme"]
    train_bytes += b"\n\n<|CORPUS_EXCHANGE|>\n" + joined["train"]["exchange"]
    validation_bytes = b"\n\n<|CORPUS_README|>\n" + joined["validation"]["readme"]
    validation_bytes += b"\n\n<|CORPUS_EXCHANGE|>\n" + joined["validation"]["exchange"]
    challenge_bytes = b"\n\n<|CORPUS_README|>\n" + joined["challenge"]["readme"]
    challenge_bytes += b"\n\n<|CORPUS_EXCHANGE|>\n" + joined["challenge"]["exchange"]

    model, training = train_model(
        train_bytes,
        validation_bytes,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
    )
    neural_validation_bpb = evaluate_bits_per_byte(model, validation_bytes)
    neural_challenge_bpb = evaluate_bits_per_byte(model, challenge_bytes)

    # Select the strongest statistical baseline on validation only.
    ngram_candidates = {
        order: ByteNGramModel.train([train_bytes], order=order)
        for order in range(5)
    }
    ngram_validation = {
        order: byte_ngram_bits_per_byte(candidate, validation_bytes)
        for order, candidate in ngram_candidates.items()
    }
    selected_ngram_order = min(
        ngram_validation,
        key=lambda order: (ngram_validation[order], order),
    )
    selected_ngram = ngram_candidates[selected_ngram_order]
    selected_ngram_validation = ngram_validation[selected_ngram_order]
    selected_ngram_challenge = byte_ngram_bits_per_byte(selected_ngram, challenge_bytes)
    unigram_validation = ngram_validation[0]
    unigram_challenge = byte_ngram_bits_per_byte(ngram_candidates[0], challenge_bytes)

    # Validation selects the interpolation weight; challenge is not consulted.
    alpha_grid = [round(index / 10.0, 1) for index in range(11)]
    mixture_validation = evaluate_hybrid_mixture_grid(
        model, selected_ngram, validation_bytes, alpha_grid
    )
    selected_alpha = min(
        mixture_validation,
        key=lambda alpha: (mixture_validation[alpha], alpha),
    )
    selected_mixture_validation = mixture_validation[selected_alpha]
    selected_mixture_challenge = evaluate_hybrid_mixture_grid(
        model, selected_ngram, challenge_bytes, [selected_alpha]
    )[selected_alpha]

    validation_gain = (
        (selected_ngram_validation - selected_mixture_validation) / selected_ngram_validation
        if selected_ngram_validation > 0 else 0.0
    )
    challenge_ratio = (
        selected_mixture_challenge / selected_ngram_challenge
        if selected_ngram_challenge > 0 else 1.0
    )
    promotion = (
        "ELIGIBLE_CANDIDATE"
        if validation_gain >= 0.005 and challenge_ratio <= 1.05
        else "REJECTED"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "causal-byte-transformer.pt"
    torch.save(
        {
            "architecture": model.architecture_manifest(),
            "state_dict": {
                key: value.detach().cpu().contiguous()
                for key, value in model.state_dict().items()
            },
            "hybrid": {
                "ngram_weight": selected_alpha,
                "ngram_manifest": selected_ngram.manifest(),
                "selection_metric": "validation_bits_per_byte",
            },
        },
        checkpoint_path,
    )
    checkpoint_sha256 = digest_bytes(checkpoint_path.read_bytes())
    dataset_manifest = {
        split: {
            corpus_name: [
                {
                    "document_id": item["document_id"],
                    "repository": item.get("repository"),
                    "source": item.get("source"),
                    "recipient": item.get("recipient"),
                    "content_sha256": digest_bytes(item["content"]),
                }
                for item in documents
            ]
            for corpus_name, documents in grouped.items()
        }
        for split, grouped in partitions.items()
    }
    receipt = {
        "schema": "tempsynth.causal-byte-transformer-training.v1",
        "algorithm": "cpu_autoregressive_byte_transformer",
        "tokenizer": "raw_utf8_bytes_0_to_255",
        "training_backend": "cpu",
        "gpu_required": False,
        "training_state": "neural_autoregressive_decoder_with_statistical_hybrid_evaluation",
        "source_exchange_run": manifest["source_run"],
        "source_exchange_digest": manifest["input_artifact_digest"],
        "corpus_manifest_digest": manifest["corpus_manifest_digest"],
        "split_repository_counts": {
            split: len(manifest["split_repositories"][split])
            for split in ("train", "validation", "challenge")
        },
        "dataset": dataset_manifest,
        "dataset_bytes": {
            "train": len(train_bytes),
            "validation": len(validation_bytes),
            "challenge": len(challenge_bytes),
        },
        "training": training,
        "metrics": {
            "neural_only_validation_bits_per_byte": neural_validation_bpb,
            "neural_only_challenge_bits_per_byte": neural_challenge_bpb,
            "validation_unigram_bits_per_byte": unigram_validation,
            "validation_best_ngram_order": selected_ngram_order,
            "validation_best_ngram_bits_per_byte": selected_ngram_validation,
            "validation_ngram_bits_per_byte_by_order": {
                str(order): value for order, value in ngram_validation.items()
            },
            "hybrid_selected_ngram_weight": selected_alpha,
            "hybrid_validation_bits_per_byte": selected_mixture_validation,
            "hybrid_validation_bits_per_byte_by_ngram_weight": {
                str(alpha): value for alpha, value in mixture_validation.items()
            },
            "validation_gain_vs_best_ngram": validation_gain,
            "challenge_unigram_bits_per_byte": unigram_challenge,
            "challenge_best_ngram_bits_per_byte": selected_ngram_challenge,
            "hybrid_challenge_bits_per_byte": selected_mixture_challenge,
            "challenge_guard_ratio_vs_best_ngram": challenge_ratio,
        },
        "promotion": promotion,
        "promotion_policy": {
            "minimum_validation_gain_fraction": 0.005,
            "baseline": "best_validation_selected_byte_ngram_orders_0_to_4",
            "maximum_challenge_bits_ratio_vs_best_ngram": 1.05,
            "challenge_used_for_checkpoint_selection": False,
            "challenge_used_for_ngram_order_selection": False,
            "challenge_used_for_mixture_weight_selection": False,
        },
        "architecture": model.architecture_manifest(),
        "hybrid": {
            "type": "linear_probability_mixture",
            "ngram_order": selected_ngram_order,
            "ngram_weight": selected_alpha,
            "neural_weight": 1.0 - selected_alpha,
            "weight_selection": "validation_only",
        },
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_sha256,
        "limitations": [
            "Training uses text README excerpts and lexical-candidate exchange messages, not raw image/audio/video.",
            "Exchange messages are candidate relations and are not verified semantic labels.",
            "This is a compact CPU-trained byte decoder, not a general-purpose pretrained foundation model.",
            "The challenge partition is held out by repository, not merely by document.",
        ],
    }
    receipt["receipt_sha256"] = digest_bytes(canonical_json(receipt))
    (output_dir / "training-receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()
    receipt = train_exchange_causal_model(
        args.exchange_dir,
        args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps({
        "promotion": receipt["promotion"],
        "metrics": receipt["metrics"],
        "selected_step": receipt["training"]["selected_step"],
        "training_seconds": receipt["training"]["training_seconds"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "parameter_count": receipt["architecture"]["parameter_count"],
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
