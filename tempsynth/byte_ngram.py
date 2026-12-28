"""Deterministic CPU byte n-gram language models trained from integer counts.

This is a statistical autoregressive baseline, not a neural Transformer. Training
uses integer counts only; floating-point arithmetic is confined to evaluation
(log loss/perplexity) and is never used to update model state.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

BOS = 256
EOS = 257
VOCAB_SIZE = 258
SCHEMA = "tempsynth.byte-ngram.v1"


@dataclass(frozen=True)
class ByteNGramModel:
    order: int
    counts: tuple[tuple[tuple[int, ...], int, int], ...]
    alpha_numerator: int = 1
    alpha_denominator: int = 256
    schema: str = SCHEMA
    _count_map: Mapping[tuple[tuple[int, ...], int], int] = field(
        init=False, repr=False, compare=False
    )
    _total_map: Mapping[tuple[int, ...], int] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError("unsupported byte n-gram schema")
        if not isinstance(self.order, int) or not 0 <= self.order <= 8:
            raise ValueError("order must be an integer in [0, 8]")
        if (not isinstance(self.alpha_numerator, int) or self.alpha_numerator <= 0 or
                not isinstance(self.alpha_denominator, int) or self.alpha_denominator <= 0):
            raise ValueError("smoothing alpha must be a positive rational")
        count_map: dict[tuple[tuple[int, ...], int], int] = {}
        total_map: Counter[tuple[int, ...]] = Counter()
        previous_key = None
        for context, symbol, count in self.counts:
            if not isinstance(context, tuple) or len(context) > self.order:
                raise ValueError("invalid context")
            if any(not isinstance(token, int) or token < 0 or token >= VOCAB_SIZE
                   for token in context):
                raise ValueError("context token outside model vocabulary")
            if not isinstance(symbol, int) or not 0 <= symbol < VOCAB_SIZE:
                raise ValueError("symbol outside model vocabulary")
            if not isinstance(count, int) or count <= 0:
                raise ValueError("counts must be positive integers")
            key = (context, symbol)
            if key in count_map:
                raise ValueError("duplicate context/symbol count")
            if previous_key is not None and key < previous_key:
                raise ValueError("counts must be in canonical sorted order")
            previous_key = key
            count_map[key] = count
            total_map[context] += count
        if not count_map or () not in total_map:
            raise ValueError("a non-empty model with an empty-context distribution is required")
        object.__setattr__(self, "_count_map", MappingProxyType(count_map))
        object.__setattr__(self, "_total_map", MappingProxyType(dict(total_map)))

    @classmethod
    def train(
        cls,
        documents: Iterable[bytes],
        *,
        order: int = 3,
        alpha_numerator: int = 1,
        alpha_denominator: int = 256,
    ) -> "ByteNGramModel":
        docs = tuple(documents)
        if not docs:
            raise ValueError("at least one training document is required")
        if any(not isinstance(document, bytes) for document in docs):
            raise ValueError("training documents must be bytes")
        if not isinstance(order, int) or not 0 <= order <= 8:
            raise ValueError("order must be an integer in [0, 8]")
        if alpha_numerator <= 0 or alpha_denominator <= 0:
            raise ValueError("smoothing alpha must be a positive rational")

        counts: Counter[tuple[tuple[int, ...], int]] = Counter()
        for document in docs:
            tokens = [BOS] * order + list(document) + [EOS]
            for index in range(order, len(tokens)):
                history = tokens[index - order:index] if order else []
                symbol = tokens[index]
                for context_length in range(order + 1):
                    context = tuple(history[-context_length:]) if context_length else ()
                    counts[(context, symbol)] += 1

        rows = tuple(
            (context, symbol, count)
            for (context, symbol), count in sorted(
                counts.items(), key=lambda item: (item[0][0], item[0][1])
            )
        )
        return cls(
            order=order,
            counts=rows,
            alpha_numerator=alpha_numerator,
            alpha_denominator=alpha_denominator,
        )

    def probability(self, history: Sequence[int], symbol: int) -> float:
        if not isinstance(symbol, int) or not 0 <= symbol < VOCAB_SIZE:
            raise ValueError("symbol outside model vocabulary")
        if any(not isinstance(token, int) or not 0 <= token < VOCAB_SIZE
               for token in history):
            raise ValueError("history token outside model vocabulary")
        maximum = min(self.order, len(history))
        for context_length in range(maximum, -1, -1):
            context = tuple(history[-context_length:]) if context_length else ()
            total = self._total_map.get(context, 0)
            if total:
                count = self._count_map.get((context, symbol), 0)
                numerator = count * self.alpha_denominator + self.alpha_numerator
                denominator = (total * self.alpha_denominator +
                               self.alpha_numerator * VOCAB_SIZE)
                return numerator / denominator
        return 1.0 / VOCAB_SIZE

    def byte_probability(self, history: Sequence[int], symbol: int) -> float:
        """Return a probability normalized over the 256 byte symbols only.

        The regular probability() includes BOS/EOS in its 258-symbol vocabulary.
        This method renormalizes the same backoff distribution over emitted bytes,
        which is required when mixing a byte n-gram with a 256-way neural decoder.
        """
        if not isinstance(symbol, int) or not 0 <= symbol < 256:
            raise ValueError("byte symbol must be in [0, 255]")
        if any(not isinstance(token, int) or not 0 <= token < VOCAB_SIZE
               for token in history):
            raise ValueError("history token outside model vocabulary")
        maximum = min(self.order, len(history))
        for context_length in range(maximum, -1, -1):
            context = tuple(history[-context_length:]) if context_length else ()
            total = self._total_map.get(context, 0)
            if total:
                bos_count = self._count_map.get((context, BOS), 0)
                eos_count = self._count_map.get((context, EOS), 0)
                byte_total = total - bos_count - eos_count
                byte_mass = (
                    byte_total * self.alpha_denominator
                    + self.alpha_numerator * 256
                )
                numerator = (
                    self._count_map.get((context, symbol), 0) * self.alpha_denominator
                    + self.alpha_numerator
                )
                return numerator / byte_mass
        return 1.0 / 256.0

    def predict_next(self, history: Sequence[int]) -> tuple[int, float]:
        """Greedy next-token prediction; ties resolve to the lower token ID."""
        return max(
            ((token, self.probability(history, token)) for token in range(VOCAB_SIZE)),
            key=lambda item: (item[1], -item[0]),
        )

    def bits_per_token(self, document: bytes) -> float:
        if not isinstance(document, bytes):
            raise ValueError("evaluation document must be bytes")
        history = [BOS] * self.order
        total_loss = 0.0
        token_count = 0
        for symbol in (*document, EOS):
            probability = self.probability(history, symbol)
            total_loss -= math.log2(probability)
            token_count += 1
            history.append(symbol)
            if len(history) > self.order:
                history = history[-self.order:] if self.order else []
        return total_loss / token_count

    def generate(self, prefix: bytes = b"", *, max_new_tokens: int = 128) -> bytes:
        if not isinstance(prefix, bytes):
            raise ValueError("generation prefix must be bytes")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        history = [BOS] * self.order + list(prefix)
        output = bytearray()
        for _ in range(max_new_tokens):
            symbol, _ = self.predict_next(history)
            if symbol == EOS:
                break
            if symbol < 256:
                output.append(symbol)
            history.append(symbol)
            if len(history) > self.order:
                history = history[-self.order:] if self.order else []
        return bytes(output)

    def evaluate(self, documents: Iterable[bytes]) -> dict:
        docs = tuple(documents)
        if not docs:
            raise ValueError("at least one evaluation document is required")
        weighted_bits = 0.0
        token_count = 0
        for document in docs:
            bits = self.bits_per_token(document)
            tokens = len(document) + 1
            weighted_bits += bits * tokens
            token_count += tokens
        mean_bits = weighted_bits / token_count
        return {
            "document_count": len(docs),
            "byte_count": sum(len(document) for document in docs),
            "token_count_including_eos": token_count,
            "bits_per_token": mean_bits,
            "perplexity": 2.0 ** mean_bits,
            "uniform_bits_per_token": math.log2(VOCAB_SIZE),
        }

    def manifest(self) -> dict:
        return {
            "schema": self.schema,
            "order": self.order,
            "vocabulary_size": VOCAB_SIZE,
            "special_tokens": {"BOS": BOS, "EOS": EOS},
            "smoothing": {
                "kind": "additive_rational",
                "numerator": self.alpha_numerator,
                "denominator": self.alpha_denominator,
            },
            "training_state": "integer_counts_only",
            "counts": [
                [list(context), symbol, count]
                for context, symbol, count in self.counts
            ],
        }

    @classmethod
    def from_manifest(cls, manifest: dict) -> "ByteNGramModel":
        if manifest.get("schema") != SCHEMA:
            raise ValueError("unsupported byte n-gram manifest")
        smoothing = manifest.get("smoothing", {})
        rows = tuple(
            (tuple(int(token) for token in context), int(symbol), int(count))
            for context, symbol, count in manifest.get("counts", [])
        )
        return cls(
            order=int(manifest["order"]),
            counts=rows,
            alpha_numerator=int(smoothing["numerator"]),
            alpha_denominator=int(smoothing["denominator"]),
            schema=manifest["schema"],
        )

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "ByteNGramModel":
        return cls.from_manifest(json.loads(payload.decode("utf-8")))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json_bytes()).hexdigest()


def train_byte_ngram(
    documents: Iterable[bytes],
    *,
    order: int = 3,
    alpha_numerator: int = 1,
    alpha_denominator: int = 256,
) -> ByteNGramModel:
    return ByteNGramModel.train(
        documents,
        order=order,
        alpha_numerator=alpha_numerator,
        alpha_denominator=alpha_denominator,
    )
