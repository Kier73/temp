"""Strict zero-float Q16.16 fixed-point neural substrate for tempsynth.

Governing Equations (bit-identical to vDNA-Lang Ribosome ISA & VLDGenomicAlgebra.lean):
  1. Scale S = 2^16 = 65536, signed 32-bit saturation [-2^31, 2^31 - 1].
  2. Ties-to-even Q16.16 multiplication:
       a (*) b = clamp_i32(round_tie_even((a * b) / 2^16))
  3. Saturating Q16.16 addition:
       a (+) b = clamp_i32(a + b)
  4. Branchless tropical activations (exact 0-LSB vDNA-Lang lowering):
       linear(x)    = clamp_i32(x)
       relu(x)      = max(0, x)
       step(x)      = 65536 * min(1, max(0, clamp_i32(x + 1)))
       hard_tanh(x) = min(+65536, max(-65536, x))
       pwl_tanh(x)  = (clamp(x, -32768, 32768) (*) 32768) (+) (clamp(x, -98304, 98304) (*) 32768)
  5. Lean-certified Lax Monoidal Zonotope error closure (VLDGenomicAlgebra.lax_monoidal_q16_sound):
       L_l = max_i sum_j |W_{i,j}|,  rho_l = ceil((L_l * rho_{l-1}) / 2^16) + eps_l

Zero floating-point literals, zero true divisions (/), zero float()/math imports.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence

from .composition import CompositionError, EvaluatorRegistry


Q16_SCALE: int = 65536
Q16_HALF: int = 32768
Q16_THREE_HALVES: int = 98304
I32_MIN: int = -(1 << 31)
I32_MAX: int = (1 << 31) - 1

Q16_NETWORK_SCHEMA: str = "tempsynth.q16-network.v1"
SUPPORTED_Q16_ACTIVATIONS: frozenset[str] = frozenset(
    {"linear", "relu", "step", "hard_tanh", "pwl_tanh"}
)

_RAW_FLOAT_RE = re.compile(
    r'(?:"(?:\\.|[^"\\])*")|(?P<bad>-0(?=[,\s\}\]]|$)|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+|[eE][+-]?[0-9]+)|\bNaN\b|\bInfinity\b)'
)


class Q16Error(ValueError):
    """Raised on malformed, non-integer, out-of-range, or float-contaminated Q16 artifacts."""


def assert_zero_float_json(raw_json: str) -> None:
    """Enforce SAVCE T-06 raw-token zero-float purity on serialized JSON text."""
    if not isinstance(raw_json, str):
        raise Q16Error("Serialized JSON input must be a string")
    for m in _RAW_FLOAT_RE.finditer(raw_json):
        if m.group("bad") is not None:
            raise Q16Error(f"Zero-float violation detected in JSON token: {m.group('bad')!r}")


def canonical_zero_float_json(obj: Any) -> str:
    """Serialize an object to canonical ASCII JSON and enforce SAVCE T-06 zero-float purity."""
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    assert_zero_float_json(txt)
    return txt


def domain_digest_zero_float(domain: str, payload: Mapping[str, Any]) -> str:
    """Domain-separated SHA-256 matching The Virtual Layer & vDNA-Lang canonical boundaries."""
    raw = canonical_zero_float_json(dict(payload)).encode("ascii")
    return hashlib.sha256(domain.encode("ascii") + b"\x00" + raw).hexdigest()


def _req_i32(value: Any, label: str) -> int:
    if type(value) is not int:
        raise Q16Error(f"{label} must be a strict int (zero-float), got {type(value).__name__}")
    if value < I32_MIN or value > I32_MAX:
        raise Q16Error(f"{label} out of int32 range [{I32_MIN}, {I32_MAX}]: {value}")
    return value


def clamp_i32(x: int) -> int:
    if x > I32_MAX:
        return I32_MAX
    if x < I32_MIN:
        return I32_MIN
    return x


def q16_add_sat(a: int, b: int) -> int:
    """Exact saturating signed 32-bit Q16.16 addition (bit-identical to vDNA OP_Q16_ADD_SAT)."""
    return clamp_i32(a + b)


def q16_sub_sat(a: int, b: int) -> int:
    """Exact saturating signed 32-bit Q16.16 subtraction (bit-identical to vDNA OP_Q16_SUB_SAT)."""
    return clamp_i32(a - b)


def q16_mul_tie_even(a: int, b: int) -> int:
    """Exact signed Q16.16 multiplication with round-to-nearest ties-to-even + i32 saturation.

    Bit-identical to vDNA-Lang `OP_Q16_MUL_TIE_EVEN` (`vdna_ref.q16_mul_tie_even`).
    """
    prod = a * b
    neg = prod < 0
    ap = -prod if neg else prod
    q = ap >> 16
    rem = ap & 0xFFFF
    if rem > 0x8000 or (rem == 0x8000 and (q & 1) == 1):
        q += 1
    res = -q if neg else q
    return clamp_i32(res)


def q16_mac_tie_even(acc: int, a: int, b: int) -> int:
    """Exact fused Q16.16 MAC matching vDNA-Lang `OP_Q16_MAC_TIE_EVEN`."""
    return q16_add_sat(acc, q16_mul_tie_even(a, b))


def q16_mul_ceil_nat(a: int, b: int) -> int:
    """Exact ceiling Q16.16 multiplication matching `VLDGenomicAlgebra.q16MulCeil` in Lean 4."""
    if type(a) is not int or type(b) is not int or a < 0 or b < 0:
        raise Q16Error("q16_mul_ceil_nat requires non-negative strict ints")
    return (a * b + (Q16_SCALE - 1)) // Q16_SCALE


def q16_from_rational(numerator: int, denominator: int = 1) -> int:
    """Convert an exact integer ratio `numerator / denominator` to Q16.16 with ties-to-even rounding."""
    if type(numerator) is not int or type(denominator) is not int or denominator == 0:
        raise Q16Error("q16_from_rational requires strict ints with non-zero denominator")
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    scaled = numerator * Q16_SCALE
    neg = scaled < 0
    num_abs = -scaled if neg else scaled
    q, rem = divmod(num_abs, denominator)
    twice_rem = rem << 1
    if twice_rem > denominator or (twice_rem == denominator and (q & 1) == 1):
        q += 1
    res = -q if neg else q
    return clamp_i32(res)


def q16_activate(name: str, x: int) -> int:
    """Exact zero-float Q16.16 activation matching branchless vDNA-Lang tropical lowering."""
    x = clamp_i32(x)
    if name == "linear":
        return x
    if name == "relu":
        return x if x > 0 else 0
    if name == "step":
        # Branchless identity for all int32: 65536 * min(1, max(0, clamp_i32(x + 1)))
        xp1 = clamp_i32(x + 1)
        pos = xp1 if xp1 > 0 else 0
        bit = pos if pos < 1 else 1
        return bit * Q16_SCALE
    if name == "hard_tanh":
        lo = x if x > -Q16_SCALE else -Q16_SCALE
        return lo if lo < Q16_SCALE else Q16_SCALE
    if name == "pwl_tanh":
        c1 = x if x > -Q16_HALF else -Q16_HALF
        c1 = c1 if c1 < Q16_HALF else Q16_HALF
        c2 = x if x > -Q16_THREE_HALVES else -Q16_THREE_HALVES
        c2 = c2 if c2 < Q16_THREE_HALVES else Q16_THREE_HALVES
        return q16_add_sat(q16_mul_tie_even(c1, Q16_HALF), q16_mul_tie_even(c2, Q16_HALF))
    raise Q16Error(f"Unsupported Q16 activation: {name!r}")


@dataclass(frozen=True)
class Q16Layer:
    """Strict zero-float Q16.16 dense layer; weights/biases are signed 32-bit integers."""

    weights: tuple[tuple[int, ...], ...]
    biases: tuple[int, ...]
    activation: str = "linear"

    def __post_init__(self) -> None:
        if not self.weights or not self.biases:
            raise Q16Error("Q16Layer must have at least one output")
        if len(self.weights) != len(self.biases):
            raise Q16Error("Q16Layer requires one bias per output row")
        width = len(self.weights[0])
        if width == 0 or any(len(row) != width for row in self.weights):
            raise Q16Error("Q16Layer weight matrix must be non-empty and rectangular")
        if self.activation not in SUPPORTED_Q16_ACTIVATIONS:
            raise Q16Error(f"Unsupported Q16 activation: {self.activation!r}")
        for r_idx, row in enumerate(self.weights):
            for c_idx, w in enumerate(row):
                _req_i32(w, f"weights[{r_idx}][{c_idx}]")
        for b_idx, b in enumerate(self.biases):
            _req_i32(b, f"biases[{b_idx}]")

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
        return sum(1 for row in self.weights for w in row if w != 0)

    def lipschitz_q16(self) -> int:
        """Exact Q16.16 l_inf operator norm L = max_i sum_j |W_{i,j}| (activation L <= 1)."""
        return max(sum(abs(w) for w in row) for row in self.weights)

    def rounding_eps_q16(self) -> int:
        """Sound upper bound (in Q16.16 LSBs) on rounding slack per output row."""
        max_nnz = max(sum(1 for w in row if w != 0) for row in self.weights)
        act_eps = 2 if self.activation == "pwl_tanh" else 0
        return max_nnz + act_eps

    def run_q16(self, inputs: Sequence[int]) -> tuple[int, ...]:
        if len(inputs) != self.input_size:
            raise Q16Error(f"Expected {self.input_size} Q16 inputs, got {len(inputs)}")
        clean = tuple(_req_i32(x, f"inputs[{i}]") for i, x in enumerate(inputs))
        outputs: list[int] = []
        for row, bias in zip(self.weights, self.biases):
            acc = bias
            for w, x in zip(row, clean):
                if w != 0:
                    acc = q16_mac_tie_even(acc, w, x)
            outputs.append(q16_activate(self.activation, acc))
        return tuple(outputs)

    def manifest(self) -> dict[str, Any]:
        return {
            "activation": self.activation,
            "biases": list(self.biases),
            "kind": "dense_q16",
            "weights": [list(row) for row in self.weights],
        }


@dataclass(frozen=True)
class Q16SparseLayer:
    """Strict zero-float Q16.16 sparse layer storing canonical non-zero (index, weight_q16) pairs."""

    input_size: int
    connections: tuple[tuple[tuple[int, int], ...], ...]
    biases: tuple[int, ...]
    activation: str = "linear"

    def __post_init__(self) -> None:
        if type(self.input_size) is not int or self.input_size < 1:
            raise Q16Error("Q16SparseLayer input_size must be a positive strict int")
        if not self.connections or len(self.connections) != len(self.biases):
            raise Q16Error("Q16SparseLayer requires one bias per output row")
        if self.activation not in SUPPORTED_Q16_ACTIVATIONS:
            raise Q16Error(f"Unsupported Q16 activation: {self.activation!r}")
        for b_idx, b in enumerate(self.biases):
            _req_i32(b, f"biases[{b_idx}]")
        for r_idx, row in enumerate(self.connections):
            seen: set[int] = set()
            for idx, w in row:
                if type(idx) is not int or not (0 <= idx < self.input_size):
                    raise Q16Error(f"Sparse index out of range in row {r_idx}: {idx!r}")
                if idx in seen:
                    raise Q16Error(f"Duplicate sparse index {idx} in row {r_idx}")
                seen.add(idx)
                wv = _req_i32(w, f"connections[{r_idx}][{idx}]")
                if wv == 0:
                    raise Q16Error(f"Explicit zero weight forbidden in sparse row {r_idx}")

    @property
    def output_size(self) -> int:
        return len(self.connections)

    @property
    def parameter_count(self) -> int:
        return sum(len(row) for row in self.connections) + len(self.biases)

    @property
    def nonzero_weight_count(self) -> int:
        return sum(len(row) for row in self.connections)

    def lipschitz_q16(self) -> int:
        return max((sum(abs(w) for _, w in row) for row in self.connections), default=0)

    def rounding_eps_q16(self) -> int:
        max_nnz = max((len(row) for row in self.connections), default=0)
        act_eps = 2 if self.activation == "pwl_tanh" else 0
        return max_nnz + act_eps

    def run_q16(self, inputs: Sequence[int]) -> tuple[int, ...]:
        if len(inputs) != self.input_size:
            raise Q16Error(f"Expected {self.input_size} Q16 inputs, got {len(inputs)}")
        clean = tuple(_req_i32(x, f"inputs[{i}]") for i, x in enumerate(inputs))
        outputs: list[int] = []
        for row, bias in zip(self.connections, self.biases):
            acc = bias
            for idx, w in row:
                acc = q16_mac_tie_even(acc, w, clean[idx])
            outputs.append(q16_activate(self.activation, acc))
        return tuple(outputs)

    def manifest(self) -> dict[str, Any]:
        return {
            "activation": self.activation,
            "biases": list(self.biases),
            "connections": [[[idx, w] for idx, w in row] for row in self.connections],
            "input_size": self.input_size,
            "kind": "sparse_q16",
        }


@dataclass(frozen=True)
class Q16Network:
    """Strict zero-float Q16.16 sequential network with Lean-certified Zonotope error closure."""

    input_size: int
    layers: tuple[Q16Layer | Q16SparseLayer, ...]
    name: str = "q16-network"

    def __post_init__(self) -> None:
        if type(self.input_size) is not int or self.input_size < 1:
            raise Q16Error("Q16Network input_size must be a positive strict int")
        if not self.layers:
            raise Q16Error("Q16Network must contain at least one layer")
        expected = self.input_size
        for idx, layer in enumerate(self.layers):
            if not isinstance(layer, (Q16Layer, Q16SparseLayer)):
                raise Q16Error(f"Layer {idx} must be Q16Layer or Q16SparseLayer")
            if layer.input_size != expected:
                raise Q16Error(f"Layer {idx} expects {layer.input_size} inputs, previous width is {expected}")
            expected = layer.output_size
        if not isinstance(self.name, str) or not self.name.strip():
            raise Q16Error("Q16Network name must be non-empty")

    @property
    def output_size(self) -> int:
        return self.layers[-1].output_size

    @property
    def parameter_count(self) -> int:
        return sum(layer.parameter_count for layer in self.layers)

    @property
    def nonzero_weight_count(self) -> int:
        return sum(layer.nonzero_weight_count for layer in self.layers)

    def run_q16(self, inputs: Iterable[int]) -> tuple[int, ...]:
        values = tuple(_req_i32(x, f"input[{i}]") for i, x in enumerate(inputs))
        if len(values) != self.input_size:
            raise Q16Error(f"Expected {self.input_size} Q16 inputs, got {len(values)}")
        for layer in self.layers:
            values = layer.run_q16(values)
        return values

    def certify_zonotope_bound(self, rho0_q16: int = 0) -> dict[str, Any]:
        """Propagate exact Q16.16 Zonotope Lipschitz & rounding closure matching `VLDGenomicAlgebra.lean`."""
        if type(rho0_q16) is not int or rho0_q16 < 0:
            raise Q16Error("rho0_q16 must be a non-negative strict int")
        total_lip = Q16_SCALE
        rho = rho0_q16
        per_layer: list[dict[str, int]] = []
        has_discontinuous = False
        for idx, layer in enumerate(self.layers):
            if layer.activation == "step":
                has_discontinuous = True
            lip = layer.lipschitz_q16()
            eps = layer.rounding_eps_q16()
            total_lip = q16_mul_ceil_nat(lip, total_lip)
            rho = q16_mul_ceil_nat(lip, rho) + eps
            per_layer.append({
                "layer_index": idx,
                "lipschitz_q16": lip,
                "rounding_eps_q16": eps,
                "cumulative_rho_q16": rho,
            })
        return {
            "contains_float": False,
            "continuous_lipschitz_valid": not has_discontinuous,
            "initial_rho_q16": rho0_q16,
            "final_rho_q16": rho,
            "total_lipschitz_q16": total_lip,
            "layers": per_layer,
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "contains_float": False,
            "input_size": self.input_size,
            "layers": [layer.manifest() for layer in self.layers],
            "name": self.name,
            "scale": Q16_SCALE,
            "schema": Q16_NETWORK_SCHEMA,
        }

    @property
    def fingerprint(self) -> str:
        return domain_digest_zero_float(Q16_NETWORK_SCHEMA, self.manifest())


def q16_network_from_manifest(spec: Mapping[str, Any]) -> Q16Network:
    """Reconstruct and strictly validate a zero-float `Q16Network` from its canonical manifest."""
    expected_keys = {"schema", "contains_float", "name", "scale", "input_size", "layers"}
    if not isinstance(spec, Mapping) or set(spec) != expected_keys:
        raise Q16Error("Invalid Q16Network manifest keys")
    if spec["schema"] != Q16_NETWORK_SCHEMA or spec["contains_float"] is not False:
        raise Q16Error("Q16Network manifest must declare schema tempsynth.q16-network.v1 and contains_float=false")
    if spec["scale"] != Q16_SCALE:
        raise Q16Error(f"Unsupported Q16 scale: {spec['scale']!r}")
    canonical_zero_float_json(dict(spec))

    layers: list[Q16Layer | Q16SparseLayer] = []
    for item in spec["layers"]:
        if not isinstance(item, Mapping):
            raise Q16Error("Layer manifest must be a JSON object")
        kind = item.get("kind")
        if kind == "sparse_q16":
            layers.append(
                Q16SparseLayer(
                    input_size=_req_i32(item["input_size"], "layer.input_size"),
                    connections=tuple(
                        tuple((_req_i32(idx, "idx"), _req_i32(w, "w")) for idx, w in row)
                        for row in item["connections"]
                    ),
                    biases=tuple(_req_i32(b, "b") for b in item["biases"]),
                    activation=str(item["activation"]),
                )
            )
        elif kind == "dense_q16":
            layers.append(
                Q16Layer(
                    weights=tuple(tuple(_req_i32(w, "w") for w in row) for row in item["weights"]),
                    biases=tuple(_req_i32(b, "b") for b in item["biases"]),
                    activation=str(item["activation"]),
                )
            )
        else:
            raise Q16Error(f"Unsupported Q16 layer kind: {kind!r}")
    return Q16Network(
        input_size=_req_i32(spec["input_size"], "input_size"),
        layers=tuple(layers),
        name=str(spec["name"]),
    )


def register_q16_evaluators(registry: EvaluatorRegistry) -> None:
    """Register strict zero-float Q16.16 network evaluator (`q16_network` v1) in a TEMP registry."""

    def q16_network_eval(config: Mapping[str, Any], inputs: Mapping[str, Any]) -> list[int]:
        if set(config) != {"model", "model_fingerprint"} or set(inputs) != {"values_q16"}:
            raise CompositionError("q16_network adapter contract mismatch")
        try:
            model = q16_network_from_manifest(config["model"])
        except Q16Error as exc:
            raise CompositionError(str(exc)) from exc
        if model.fingerprint != config["model_fingerprint"]:
            raise CompositionError("embedded q16_network fingerprint mismatch")
        raw_vals = inputs["values_q16"]
        if not isinstance(raw_vals, list):
            raise CompositionError("values_q16 must be a list of strict int32 values")
        try:
            return list(model.run_q16(raw_vals))
        except Q16Error as exc:
            raise CompositionError(str(exc)) from exc

    registry.register("q16_network", "1", q16_network_eval)
