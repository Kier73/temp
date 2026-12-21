"""Explicit byte-context probability models; no training or hidden updates."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping


@dataclass(frozen=True)
class ContextByteModel:
    """A manually authored variable-order byte model with uniform residual mass.

    Each context stores probabilities for selected byte values. Remaining
    probability mass is divided uniformly among the unspecified byte values.
    The empty context (b"") is mandatory and acts as the base distribution.
    """

    contexts: tuple[tuple[bytes, tuple[tuple[int, float], ...]], ...]
    schema: str = "tempsynth.context-byte-model.v1"

    @classmethod
    def from_probabilities(
        cls, probabilities: Mapping[bytes, Mapping[int, float]]
    ) -> "ContextByteModel":
        rows = []
        for context, distribution in probabilities.items():
            if not isinstance(context, bytes):
                raise ValueError("contexts must be bytes")
            pairs = tuple(sorted((int(symbol), float(p)) for symbol, p in distribution.items()))
            rows.append((context, pairs))
        rows.sort(key=lambda item: (len(item[0]), item[0]))
        model = cls(tuple(rows))
        model.validate()
        return model

    def validate(self) -> None:
        if not any(context == b"" for context, _ in self.contexts):
            raise ValueError("an empty-context base distribution is required")
        seen = set()
        for context, pairs in self.contexts:
            if context in seen:
                raise ValueError("duplicate context")
            seen.add(context)
            symbols = [symbol for symbol, _ in pairs]
            if len(symbols) != len(set(symbols)):
                raise ValueError("duplicate symbol in distribution")
            if any(symbol < 0 or symbol > 255 for symbol in symbols):
                raise ValueError("symbols must be byte values in [0, 255]")
            if any(not math.isfinite(p) or p <= 0.0 for _, p in pairs):
                raise ValueError("explicit probabilities must be finite and positive")
            total = math.fsum(p for _, p in pairs)
            if total > 1.0 + 1e-12:
                raise ValueError("explicit probability mass cannot exceed one")
            if len(pairs) == 256 and not math.isclose(total, 1.0, abs_tol=1e-12):
                raise ValueError("a complete 256-symbol distribution must sum to one")

    @property
    def max_context_length(self) -> int:
        return max(len(context) for context, _ in self.contexts)

    def _distribution(self, context: bytes) -> dict[int, float]:
        return dict(next(pairs for key, pairs in self.contexts if key == context))

    def _select_context(self, history: bytes) -> bytes:
        available = {context for context, _ in self.contexts}
        for size in range(min(len(history), self.max_context_length), -1, -1):
            candidate = history[-size:] if size else b""
            if candidate in available:
                return candidate
        return b""

    def probability(self, history: bytes, symbol: int) -> float:
        if not 0 <= symbol <= 255:
            raise ValueError("symbol must be a byte value")
        context = self._select_context(history)
        distribution = self._distribution(context)
        if symbol in distribution:
            return distribution[symbol]
        residual = 1.0 - math.fsum(distribution.values())
        remaining = 256 - len(distribution)
        if remaining <= 0 or residual <= 0.0:
            return 0.0
        return residual / remaining

    def predict_next(self, history: bytes) -> tuple[int, float]:
        """Return the most probable byte, breaking ties by lower byte value."""
        candidates = ((symbol, self.probability(history, symbol)) for symbol in range(256))
        return max(candidates, key=lambda item: (item[1], -item[0]))

    def bits_per_byte(self, data: bytes) -> float:
        """Evaluate sequential log loss in bits/byte using only preceding bytes."""
        if not data:
            raise ValueError("evaluation data must not be empty")
        losses = []
        for index, symbol in enumerate(data):
            p = self.probability(data[:index], symbol)
            if p <= 0.0:
                return math.inf
            losses.append(-math.log2(p))
        return math.fsum(losses) / len(data)

    def manifest(self) -> dict:
        return {
            "schema": self.schema,
            "contexts": [
                {"context_hex": context.hex(), "probabilities": [[s, p] for s, p in pairs]}
                for context, pairs in self.contexts
            ],
            "residual_policy": "uniform_over_unspecified_byte_values",
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
