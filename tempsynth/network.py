"""Small deterministic feed-forward networks with explicit parameters.

This module intentionally avoids numerical frameworks. It is a transparent
construction substrate, not a high-performance tensor runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Sequence


class NetworkError(ValueError):
    """Invalid model specification or input."""


def _activate(name: str, value: float) -> float:
    if name == "linear":
        return value
    if name == "relu":
        return max(0.0, value)
    if name == "step":
        return 1.0 if value >= 0.0 else 0.0
    if name == "tanh":
        return math.tanh(value)
    raise NetworkError(f"unsupported activation: {name}")


@dataclass(frozen=True)
class Layer:
    """A dense layer; weights are rows (outputs) by columns (inputs)."""

    weights: tuple[tuple[float, ...], ...]
    biases: tuple[float, ...]
    activation: str = "linear"

    def __post_init__(self) -> None:
        if not self.weights or not self.biases:
            raise NetworkError("layers must have at least one output")
        if len(self.weights) != len(self.biases):
            raise NetworkError("one bias is required per output")
        width = len(self.weights[0])
        if width == 0 or any(len(row) != width for row in self.weights):
            raise NetworkError("weight matrix must be non-empty and rectangular")
        if self.activation not in {"linear", "relu", "step", "tanh"}:
            raise NetworkError(f"unsupported activation: {self.activation}")
        values = [v for row in self.weights for v in row] + list(self.biases)
        if not all(math.isfinite(float(v)) for v in values):
            raise NetworkError("weights and biases must be finite")

    @property
    def input_size(self) -> int:
        return len(self.weights[0])

    @property
    def output_size(self) -> int:
        return len(self.weights)

    @property
    def parameter_count(self) -> int:
        return sum(len(row) for row in self.weights) + len(self.biases)

    @property
    def nonzero_weight_count(self) -> int:
        return sum(1 for row in self.weights for weight in row if weight != 0.0)

    def run(self, inputs: Sequence[float]) -> tuple[float, ...]:
        if len(inputs) != self.input_size:
            raise NetworkError(
                f"expected {self.input_size} inputs, received {len(inputs)}"
            )
        outputs = []
        for row, bias in zip(self.weights, self.biases):
            total = math.fsum(w * float(x) for w, x in zip(row, inputs)) + bias
            outputs.append(_activate(self.activation, total))
        return tuple(outputs)

    def manifest(self) -> dict:
        return {
            "weights": [list(row) for row in self.weights],
            "biases": list(self.biases),
            "activation": self.activation,
        }


@dataclass(frozen=True)
class SparseLayer:
    """A sparse layer storing only declared non-zero input connections.

    Each output row contains (input_index, weight) pairs. Missing connections
    contribute exactly zero. Duplicate indices and explicit zero weights are
    rejected so the representation has one canonical sparse form.
    """

    input_size: int
    connections: tuple[tuple[tuple[int, float], ...], ...]
    biases: tuple[float, ...]
    activation: str = "linear"

    def __post_init__(self) -> None:
        if self.input_size < 1 or not self.connections or not self.biases:
            raise NetworkError("sparse layer dimensions must be positive")
        if len(self.connections) != len(self.biases):
            raise NetworkError("one bias is required per output")
        if self.activation not in {"linear", "relu", "step", "tanh"}:
            raise NetworkError(f"unsupported activation: {self.activation}")
        if not all(math.isfinite(float(v)) for v in self.biases):
            raise NetworkError("biases must be finite")
        for row in self.connections:
            indices = [index for index, _ in row]
            if len(indices) != len(set(indices)):
                raise NetworkError("duplicate sparse input index")
            for index, weight in row:
                if not 0 <= index < self.input_size:
                    raise NetworkError("sparse input index out of range")
                if not math.isfinite(float(weight)) or weight == 0.0:
                    raise NetworkError("sparse weights must be finite and non-zero")

    @property
    def output_size(self) -> int:
        return len(self.connections)

    @property
    def parameter_count(self) -> int:
        return sum(len(row) for row in self.connections) + len(self.biases)

    @property
    def nonzero_weight_count(self) -> int:
        return sum(len(row) for row in self.connections)

    def run(self, inputs: Sequence[float]) -> tuple[float, ...]:
        if len(inputs) != self.input_size:
            raise NetworkError(
                f"expected {self.input_size} inputs, received {len(inputs)}"
            )
        outputs = []
        for row, bias in zip(self.connections, self.biases):
            total = math.fsum(weight * float(inputs[index]) for index, weight in row)
            outputs.append(_activate(self.activation, total + bias))
        return tuple(outputs)

    def manifest(self) -> dict:
        return {
            "kind": "sparse",
            "input_size": self.input_size,
            "connections": [
                [[index, weight] for index, weight in row]
                for row in self.connections
            ],
            "biases": list(self.biases),
            "activation": self.activation,
        }


@dataclass(frozen=True)
class ManualNetwork:
    """A sequential composition of explicitly parameterized dense/sparse layers."""

    input_size: int
    layers: tuple[Layer | SparseLayer, ...]
    name: str = "manual-network"

    def __post_init__(self) -> None:
        if self.input_size < 1:
            raise NetworkError("input_size must be positive")
        if not self.layers:
            raise NetworkError("network must contain at least one layer")
        expected = self.input_size
        for index, layer in enumerate(self.layers):
            if layer.input_size != expected:
                raise NetworkError(
                    f"layer {index} expects {layer.input_size}; previous width is {expected}"
                )
            expected = layer.output_size
        if not self.name.strip():
            raise NetworkError("name must not be empty")

    @property
    def output_size(self) -> int:
        return self.layers[-1].output_size

    @property
    def parameter_count(self) -> int:
        return sum(layer.parameter_count for layer in self.layers)

    @property
    def nonzero_weight_count(self) -> int:
        return sum(layer.nonzero_weight_count for layer in self.layers)

    def run(self, inputs: Iterable[float]) -> tuple[float, ...]:
        values = tuple(float(x) for x in inputs)
        if len(values) != self.input_size:
            raise NetworkError(
                f"expected {self.input_size} inputs, received {len(values)}"
            )
        if not all(math.isfinite(x) for x in values):
            raise NetworkError("inputs must be finite")
        for layer in self.layers:
            values = layer.run(values)
        return values

    def manifest(self) -> dict:
        return {
            "schema": "tempsynth.manual-network.v1",
            "name": self.name,
            "input_size": self.input_size,
            "layers": [layer.manifest() for layer in self.layers],
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
