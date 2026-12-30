"""Train a small causal byte Transformer on one immutable 25-repository exchange.

README and directed-exchange documents share one byte vocabulary but remain
separately scored. Repository-level train/validation/challenge partitions are
inherited from the TEMP exchange corpus contract. Challenge data is audit-only and does not influence checkpoint, mixture, or
promotion selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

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
        # Evaluate in float64 so the alpha=0 hybrid endpoint agrees with the
        # mixture evaluator, which computes its normalized probabilities in
        # float64. The model parameters and forward pass remain float32.
        losses = F.cross_entropy(
            logits.double().reshape(-1, 256),
            y.reshape(-1),
            reduction="none",
        ).view(len(batch), sequence_length)
        mask = torch.zeros((len(batch), sequence_length), dtype=torch.bool)
        for row, (_, positions) in enumerate(batch):
            mask[row, positions] = True
        total_loss += float(losses[mask].sum().item())
        total_tokens += int(mask.sum().item())

    return total_loss / max(total_tokens, 1) / math.log(2.0)


def byte_ngram_bits_per_byte(
    model: ByteNGramModel,
    raw: bytes,
    *,
    sequence_length: int = 128,
) -> float:
    """Evaluate the byte-renormalized n-gram on the exact neural target windows."""
    windows = evaluation_windows(raw, sequence_length)
    total_loss = 0.0
    total_tokens = 0
    for start, positions in windows:
        for position in positions:
            index = start + position + 1
            context = tuple(raw[max(0, index - model.order):index]) if model.order else ()
            probability = model.byte_probability(context, raw[index])
            total_loss -= math.log2(max(probability, 1e-300))
            total_tokens += 1
    return total_loss / max(total_tokens, 1)


@torch.inference_mode()
def evaluate_hybrid_mixture_grid(
    model: CausalByteTransformer,
    ngram: ByteNGramModel,
    raw: bytes,
    alphas: list[float],
    *,
    batch_size: int = 16,
) -> dict[float, float]:
    """Evaluate normalized probability mixtures over identical rolling windows."""
    if not alphas:
        raise ValueError("mixture evaluation requires at least one alpha")
    if any(not 0.0 <= alpha <= 1.0 for alpha in alphas):
        raise ValueError("mixture weights must lie in [0, 1]")
    model.eval()
    sequence_length = model.config.sequence_length
    windows = evaluation_windows(raw, sequence_length)
    losses = {alpha: 0.0 for alpha in alphas}
    total_tokens = sum(len(positions) for _, positions in windows)

    for batch_start in range(0, len(windows), batch_size):
        batch = windows[batch_start : batch_start + batch_size]
        x = torch.tensor(
            [list(raw[start : start + sequence_length]) for start, _ in batch],
            dtype=torch.long,
        )
        logits = model(x)
        probabilities = torch.softmax(logits.double(), dim=-1)

        for row, (start, positions) in enumerate(batch):
            for position in positions:
                index = start + position + 1
                target = raw[index]
                p_model = float(probabilities[row, position, target].item())
                context = tuple(raw[max(0, index - ngram.order):index]) if ngram.order else ()
                p_ngram = ngram.byte_probability(context, target)
                for alpha in alphas:
                    probability = (1.0 - alpha) * p_model + alpha * p_ngram
                    losses[alpha] -= math.log2(max(probability, 1e-300))

    return {alpha: loss / max(total_tokens, 1) for alpha, loss in losses.items()}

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



def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def load_source_evidence_documents(
    observations_path: Path,
    split_repositories: dict[str, list[str]],
) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """Convert static source observations into provenance-bound, identity-free text documents."""
    root = json.loads(observations_path.read_text(encoding="utf-8"))
    if isinstance(root, list):
        profiles = root
    elif isinstance(root, dict):
        profiles = [
            value for value in root.values()
            if isinstance(value, dict) and isinstance(value.get("repository"), str)
        ]
    else:
        raise ValueError("observations.json must contain repository profiles")

    repository_split = {
        repository: split
        for split, repositories in split_repositories.items()
        for repository in repositories
    }
    observed_repositories = {profile.get("repository") for profile in profiles}
    if observed_repositories != set(repository_split):
        raise ValueError(
            "source evidence repository set does not match the pinned exchange split"
        )

    documents = {split: [] for split in ("train", "validation", "challenge")}
    artifact_count = 0
    for profile in sorted(profiles, key=lambda item: item["repository"]):
        repository = profile["repository"]
        split = repository_split[repository]
        source_bundle = profile.get("source_artifacts") or {}
        files = _as_list(source_bundle.get("files"))
        for artifact in sorted(files, key=lambda item: item.get("path", "")):
            counts = artifact.get("counts") or {}
            payload = {
                "schema": "tempsynth.repository-source-evidence.v1",
                "artifact_kind": artifact.get("artifact_kind"),
                "parser": artifact.get("parser"),
                "counts": {
                    key: int(counts.get(key, 0) or 0)
                    for key in ("operations", "invariants", "interfaces", "test_evidence")
                },
                "operations": [
                    {
                        "name": item.get("name"),
                        "parameters": item.get("parameters", []),
                        "return_annotation": item.get("return_annotation"),
                        "async": bool(item.get("async", False)),
                        "docstring_excerpt": item.get("docstring_excerpt"),
                        "assertion_count": int(item.get("assertion_count", 0) or 0),
                        "source_status": item.get("source_status"),
                    }
                    for item in _as_list(artifact.get("operations"))
                ],
                "invariants": [
                    {
                        "expression": item.get("expression"),
                        "kind": item.get("kind"),
                        "source_status": item.get("source_status"),
                    }
                    for item in _as_list(artifact.get("invariants"))
                ],
                "interfaces": [
                    {
                        "name": item.get("name"),
                        "interface_kind": item.get("interface_kind"),
                        "parameter_names": item.get("parameter_names", []),
                        "property_names": item.get("property_names", []),
                        "field_types": item.get("field_types", []),
                        "required": item.get("required", []),
                        "source_status": item.get("source_status"),
                    }
                    for item in _as_list(artifact.get("interfaces"))
                ],
                "test_evidence": [
                    {
                        "test_name": item.get("test_name"),
                        "assertion_count": int(item.get("assertion_count", 0) or 0),
                        "source_status": item.get("source_status"),
                    }
                    for item in _as_list(artifact.get("test_evidence"))
                ],
                "workflow_pins": [
                    {
                        "workflow_path": item.get("workflow_path"),
                        "pin_present": bool(item.get("pinned_ref")),
                        "source_status": item.get("source_status"),
                    }
                    for item in _as_list(artifact.get("workflow_pins"))
                ],
                "schema_ids": sorted(_as_list(artifact.get("schema_ids"))),
            }
            content = canonical_json(payload)
            if len(content) <= 2:
                continue
            documents[split].append({
                "document_id": f"source-evidence:{repository}:{artifact.get('path', 'unknown')}",
                "repository": repository,
                "source": artifact.get("path"),
                "content": content,
            })
            artifact_count += 1

    if any(not documents[split] for split in documents):
        raise ValueError("one or more repository splits have no source evidence documents")
    receipt = {
        "observations_sha256": digest_bytes(observations_path.read_bytes()),
        "profile_count": len(profiles),
        "artifact_count": artifact_count,
        "documents_by_split": {
            split: len(items) for split, items in documents.items()
        },
        "bytes_by_split": {
            split: sum(len(item["content"]) for item in items)
            for split, items in documents.items()
        },
        "content_policy": "typed static evidence only; no repository identity or source hashes in predictive text",
    }
    return documents, receipt


def utf8_safe_prefix(raw: bytes, max_length: int) -> bytes:
    """Return the longest valid UTF-8 prefix not exceeding the requested byte length."""
    if not isinstance(raw, bytes):
        raise TypeError("raw must be bytes")
    if type(max_length) is not int or max_length < 0:
        raise ValueError("max_length must be a non-negative integer")
    for length in range(min(max_length, len(raw)), -1, -1):
        candidate = raw[:length]
        try:
            candidate.decode("utf-8", errors="strict")
            return candidate
        except UnicodeDecodeError as error:
            if error.reason == "unexpected end of data" and error.end == length:
                continue
            raise ValueError("source corpus contains invalid UTF-8 before the prefix boundary") from error
    return b""


def valid_utf8_next_byte_mask(
    history: Sequence[int],
    remaining_bytes: int,
) -> tuple[bool, ...]:
    """Return legal next bytes that keep the prefix valid UTF-8 and finish within the byte budget."""
    if type(remaining_bytes) is not int or remaining_bytes < 1:
        raise ValueError("remaining_bytes must be a positive integer")
    if any(type(value) is not int or value < 0 or value > 255 for value in history):
        raise ValueError("UTF-8 history must contain integer byte values")
    raw_history = bytes(history)
    try:
        raw_history.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        if error.reason != "unexpected end of data" or error.end != len(raw_history):
            raise ValueError("UTF-8 history contains an invalid prefix") from error

    def start_mask() -> tuple[bool, ...]:
        allowed = [False] * 256
        for value in range(0x00, 0x80):
            allowed[value] = True
        if remaining_bytes >= 2:
            for value in range(0xC2, 0xE0):
                allowed[value] = True
        if remaining_bytes >= 3:
            for value in range(0xE0, 0xF0):
                allowed[value] = True
        if remaining_bytes >= 4:
            for value in range(0xF0, 0xF5):
                allowed[value] = True
        return tuple(allowed)

    if not history:
        return start_mask()

    index = len(history) - 1
    while index >= 0 and 0x80 <= int(history[index]) <= 0xBF:
        index -= 1
    if index < 0:
        raise ValueError("UTF-8 history ends in orphan continuation bytes")

    lead = int(history[index])
    trailing = len(history) - index - 1
    if lead <= 0x7F:
        if trailing:
            raise ValueError("ASCII byte cannot own continuation bytes")
        return start_mask()
    if 0xC2 <= lead <= 0xDF:
        expected, second_min, second_max = 1, 0x80, 0xBF
    elif lead == 0xE0:
        expected, second_min, second_max = 2, 0xA0, 0xBF
    elif 0xE1 <= lead <= 0xEC or 0xEE <= lead <= 0xEF:
        expected, second_min, second_max = 2, 0x80, 0xBF
    elif lead == 0xED:
        expected, second_min, second_max = 2, 0x80, 0x9F
    elif lead == 0xF0:
        expected, second_min, second_max = 3, 0x90, 0xBF
    elif 0xF1 <= lead <= 0xF3:
        expected, second_min, second_max = 3, 0x80, 0xBF
    elif lead == 0xF4:
        expected, second_min, second_max = 3, 0x80, 0x8F
    else:
        raise ValueError("UTF-8 history contains an invalid leading byte")

    if trailing > expected:
        raise ValueError("UTF-8 history contains too many continuation bytes")
    if trailing:
        first_continuation = int(history[index + 1])
        if not second_min <= first_continuation <= second_max:
            raise ValueError("UTF-8 history contains an invalid second byte")
        if any(not 0x80 <= int(value) <= 0xBF for value in history[index + 2 :]):
            raise ValueError("UTF-8 history contains an invalid continuation byte")
    if trailing == expected:
        return start_mask()

    needed = expected - trailing
    if remaining_bytes < needed:
        raise ValueError("remaining byte budget cannot finish the pending UTF-8 sequence")
    low, high = (second_min, second_max) if trailing == 0 else (0x80, 0xBF)
    allowed = [False] * 256
    for value in range(low, high + 1):
        allowed[value] = True
    return tuple(allowed)


@torch.inference_mode()
def generate_hybrid_bytes(
    model: CausalByteTransformer,
    ngram: ByteNGramModel,
    prompt: bytes,
    *,
    max_new_bytes: int,
    ngram_weight: float,
    utf8_constrained: bool = True,
) -> bytes:
    """Generate a bounded byte continuation, optionally enforcing valid UTF-8 at every step."""
    if not 0.0 <= ngram_weight <= 1.0:
        raise ValueError("ngram_weight must be in [0, 1]")
    if type(max_new_bytes) is not int or max_new_bytes < 0:
        raise ValueError("max_new_bytes must be a non-negative integer")
    model.eval()
    history = list(prompt)
    if utf8_constrained:
        try:
            bytes(history).decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("UTF-8-constrained generation requires a valid UTF-8 prompt") from error
    initial_length = len(history)
    for generated_index in range(max_new_bytes):
        context = history[-model.config.sequence_length:] or [10]
        token_ids = torch.tensor([context], dtype=torch.long)
        logits = model(token_ids)[0, -1].double()
        neural = torch.softmax(logits, dim=-1).tolist()
        probabilities = [
            (1.0 - ngram_weight) * neural[symbol]
            + ngram_weight * ngram.byte_probability(history, symbol)
            for symbol in range(256)
        ]
        if utf8_constrained:
            allowed = valid_utf8_next_byte_mask(
                history,
                max_new_bytes - generated_index,
            )
            probabilities = [
                probability if allowed[symbol] else 0.0
                for symbol, probability in enumerate(probabilities)
            ]
        next_byte = max(range(256), key=lambda symbol: (probabilities[symbol], -symbol))
        if probabilities[next_byte] <= 0.0:
            raise ValueError("no positive-probability byte satisfies the UTF-8 constraint")
        history.append(next_byte)
    return bytes(history[initial_length:])


def generation_diagnostics(
    model: CausalByteTransformer,
    ngram: ByteNGramModel,
    corpus_partitions: dict[str, list[dict]],
    *,
    ngram_weight: float,
) -> dict[str, Any]:
    samples = []
    for corpus_name in ("readme", "exchange", "source_evidence"):
        candidates = [
            item for item in corpus_partitions.get(corpus_name, [])
            if len(item["content"]) >= 96
        ]
        for item in candidates[:4]:
            raw = item["content"]
            prompt = utf8_safe_prefix(raw, min(128, len(raw) - 32))
            target = utf8_safe_prefix(
                raw[len(prompt):],
                min(64, len(raw) - len(prompt)),
            )
            if len(target) < 32:
                continue
            generated = generate_hybrid_bytes(
                model,
                ngram,
                prompt,
                max_new_bytes=len(target),
                ngram_weight=ngram_weight,
                utf8_constrained=True,
            )
            fourgrams = [
                generated[index : index + 4]
                for index in range(max(0, len(generated) - 3))
            ]
            counts = Counter(fourgrams)
            try:
                generated.decode("utf-8", errors="strict")
                valid_utf8 = True
            except UnicodeDecodeError:
                valid_utf8 = False
            samples.append({
                "document_id": item["document_id"],
                "corpus": corpus_name,
                "prompt_sha256": digest_bytes(prompt),
                "target_sha256": digest_bytes(target),
                "generated_sha256": digest_bytes(generated),
                "prompt_bytes": len(prompt),
                "target_bytes": len(target),
                "target_byte_accuracy": sum(
                    left == right for left, right in zip(generated, target)
                ) / max(len(target), 1),
                "exact_match": generated == target,
                "valid_utf8": valid_utf8,
                "utf8_constrained": True,
                "unique_4gram_fraction": (
                    len(set(fourgrams)) / len(fourgrams) if fourgrams else 1.0
                ),
                "maximum_4gram_repeat": max(counts.values(), default=0),
            })

    if not samples:
        raise ValueError("no corpus documents were long enough for generation diagnostics")
    return {
        "sample_count": len(samples),
        "mean_target_byte_accuracy": sum(x["target_byte_accuracy"] for x in samples) / len(samples),
        "exact_match_rate": sum(int(x["exact_match"]) for x in samples) / len(samples),
        "valid_utf8_fraction": sum(int(x["valid_utf8"]) for x in samples) / len(samples),
        "mean_unique_4gram_fraction": sum(x["unique_4gram_fraction"] for x in samples) / len(samples),
        "maximum_4gram_repeat": max(x["maximum_4gram_repeat"] for x in samples),
        "utf8_constrained": True,
        "samples": samples,
    }



def train_exchange_causal_model(
    exchange_dir: Path,
    output_dir: Path,
    *,
    steps: int = 800,
    batch_size: int = 16,
    seed: int = 20261227,
) -> dict[str, Any]:
    manifest, corpora = load_exchange_corpus(exchange_dir)
    source_documents, source_evidence_receipt = load_source_evidence_documents(
        exchange_dir / "observations.json",
        manifest["split_repositories"],
    )
    partitions = {
        split: collect_partition_documents(corpora, split)
        for split in ("train", "validation", "challenge")
    }
    for split in partitions:
        partitions[split]["source_evidence"] = sorted(
            source_documents[split], key=lambda item: item["document_id"]
        )

    joined = {
        split: {
            name: join_documents(documents)
            for name, documents in grouped.items()
        }
        for split, grouped in partitions.items()
    }
    corpus_markers = {
        "readme": b"\\n\\n<|CORPUS_README|>\\n",
        "exchange": b"\\n\\n<|CORPUS_EXCHANGE|>\\n",
        "source_evidence": b"\\n\\n<|CORPUS_SOURCE_EVIDENCE|>\\n",
    }
    combined = {
        split: b"".join(
            corpus_markers[name] + joined[split][name]
            for name in ("readme", "exchange", "source_evidence")
        )
        for split in ("train", "validation", "challenge")
    }
    train_bytes = combined["train"]
    validation_bytes = combined["validation"]
    challenge_bytes = combined["challenge"]

    model, training = train_model(
        train_bytes,
        validation_bytes,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        eval_interval=max(50, steps // 4),
    )
    neural_validation_bpb = evaluate_bits_per_byte(model, validation_bytes)
    neural_challenge_bpb = evaluate_bits_per_byte(model, challenge_bytes)

    # Select the strongest statistical baseline on validation only.
    ngram_candidates = {
        order: ByteNGramModel.train([train_bytes], order=order)
        for order in range(5)
    }
    ngram_validation = {
        order: byte_ngram_bits_per_byte(
            candidate,
            validation_bytes,
            sequence_length=model.config.sequence_length,
        )
        for order, candidate in ngram_candidates.items()
    }
    selected_ngram_order = min(
        ngram_validation,
        key=lambda order: (ngram_validation[order], order),
    )
    selected_ngram = ngram_candidates[selected_ngram_order]
    selected_ngram_validation = ngram_validation[selected_ngram_order]
    selected_ngram_challenge = byte_ngram_bits_per_byte(
        selected_ngram,
        challenge_bytes,
        sequence_length=model.config.sequence_length,
    )
    unigram_validation = ngram_validation[0]
    unigram_challenge = byte_ngram_bits_per_byte(
        ngram_candidates[0],
        challenge_bytes,
        sequence_length=model.config.sequence_length,
    )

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
    generation = generation_diagnostics(
        model,
        selected_ngram,
        partitions["validation"],
        ngram_weight=selected_alpha,
    )
    generation_ngram_baseline = generation_diagnostics(
        model,
        selected_ngram,
        partitions["validation"],
        ngram_weight=1.0,
    )
    generation_gain_vs_ngram = (
        generation["mean_target_byte_accuracy"]
        - generation_ngram_baseline["mean_target_byte_accuracy"]
    )
    challenge_generation = generation_diagnostics(
        model,
        selected_ngram,
        partitions["challenge"],
        ngram_weight=selected_alpha,
    )
    challenge_generation_ngram_baseline = generation_diagnostics(
        model,
        selected_ngram,
        partitions["challenge"],
        ngram_weight=1.0,
    )
    challenge_generation_gain_vs_ngram = (
        challenge_generation["mean_target_byte_accuracy"]
        - challenge_generation_ngram_baseline["mean_target_byte_accuracy"]
    )
    generation_gate = (
        generation["sample_count"] >= 4
        and generation["valid_utf8_fraction"] >= 1.0
        and generation["mean_unique_4gram_fraction"] >= 0.35
        and generation["maximum_4gram_repeat"] <= 8
        and generation_gain_vs_ngram >= -0.01
    )
    # Promotion gates use validation only. Challenge metrics are reported as an
    # untouched audit set and cannot change candidate eligibility.
    loss_gate = validation_gain >= 0.005
    promotion = (
        "ELIGIBLE_CANDIDATE"
        if loss_gate and generation_gate
        else "REJECTED"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "causal-byte-transformer.pt"
    ngram_path = output_dir / "byte-ngram-baseline.json"
    ngram_bytes = selected_ngram.to_json_bytes()
    ngram_path.write_bytes(ngram_bytes)
    ngram_sha256 = digest_bytes(ngram_bytes)
    torch.save(
        {
            "architecture": model.architecture_manifest(),
            "state_dict": {
                key: value.detach().cpu().contiguous()
                for key, value in model.state_dict().items()
            },
            "hybrid": {
                "ngram_weight": selected_alpha,
                "ngram_order": selected_ngram_order,
                "ngram_file": ngram_path.name,
                "ngram_sha256": ngram_sha256,
                "ngram_fingerprint": selected_ngram.fingerprint,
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
    dataset_bytes_by_corpus = {
        split: {
            corpus_name: len(raw)
            for corpus_name, raw in grouped.items()
        }
        for split, grouped in joined.items()
    }
    receipt = {
        "schema": "tempsynth.causal-byte-transformer-training.v3",
        "algorithm": "cpu_autoregressive_byte_transformer_with_byte_ngram_hybrid",
        "tokenizer": "raw_utf8_bytes_0_to_255",
        "training_backend": "cpu",
        "gpu_required": False,
        "training_state": "neural_autoregressive_decoder_with_statistical_hybrid_evaluation",
        "source_exchange_run": manifest["source_run"],
        "source_exchange_digest": manifest["input_artifact_digest"],
        "corpus_manifest_digest": manifest["corpus_manifest_digest"],
        "source_evidence": source_evidence_receipt,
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
        "dataset_bytes_by_corpus": dataset_bytes_by_corpus,
        "evaluation_policy": {
            "context_length": model.config.sequence_length,
            "window_stride": max(1, model.config.sequence_length // 2),
            "warmup_tokens_per_window": max(1, model.config.sequence_length // 2),
            "neural_and_ngram_target_positions_identical": True,
            "challenge_used_for_selection": False,
            "challenge_used_for_promotion_gate": False,
            "generation_gate_evaluation_split": "validation",
            "challenge_role": "audit_only",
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
        "promotion_gates": {
            "loss_gate_passed": loss_gate,
            "generation_gate_passed": generation_gate,
            "challenge_audit_only": True,
        },
        "generation_diagnostics": generation,
        "generation_ngram_baseline": generation_ngram_baseline,
        "generation_gain_vs_ngram": generation_gain_vs_ngram,
        "challenge_generation_diagnostics": challenge_generation,
        "challenge_generation_ngram_baseline": challenge_generation_ngram_baseline,
        "challenge_generation_gain_vs_ngram": challenge_generation_gain_vs_ngram,
        "promotion_policy": {
            "minimum_validation_gain_fraction": 0.005,
            "baseline": "best_validation_selected_byte_ngram_orders_0_to_4",
            "minimum_valid_utf8_fraction": 1.0,
            "minimum_target_byte_accuracy_gain_vs_ngram": -0.01,
            "minimum_mean_unique_4gram_fraction": 0.35,
            "maximum_4gram_repeat": 8,
            "minimum_generation_sample_count": 4,
            "generation_gate_required": True,
            "generation_gate_evaluation_split": "validation",
            "generation_gate_kind": "heuristic_sanity_check_with_utf8_constrained_decoding_not_semantic_quality_assessment",
            "challenge_used_for_checkpoint_selection": False,
            "challenge_used_for_ngram_order_selection": False,
            "challenge_used_for_mixture_weight_selection": False,
            "challenge_used_for_promotion_gate": False,
            "challenge_audit_only": True,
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
        "ngram_checkpoint_file": ngram_path.name,
        "ngram_checkpoint_sha256": ngram_sha256,
        "ngram_fingerprint": selected_ngram.fingerprint,
        "limitations": [
            "Training uses README excerpts, directed exchange messages and typed static source observations, not raw image/audio/video.",
            "Exchange messages are candidate relations and are not verified semantic labels.",
            "Source evidence is static observation; it does not prove runtime behavior or semantic correctness.",
            "This is a compact CPU-trained byte decoder, not a general-purpose pretrained foundation model.",
            "Generation repetition and byte-accuracy gates are heuristic sanity checks, not semantic-quality evaluations.",
            "UTF-8-constrained decoding guarantees text validity, not semantic coherence.",
            "Promotion gates use validation; the repository-disjoint challenge partition is audit-only.",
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
    parser.add_argument("--steps", type=int, default=800)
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
