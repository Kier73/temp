"""Multi-target zero-float lowering for tempsynth Q16.16 networks:

1. `quantize_manual_network_to_q16`:
     Exact binary-rational quantization `ManualNetwork -> Q16Network` (contains_float == False).
2. `lower_q16_to_vdna`:
     Lowers any Q16Network (layer widths <= 16, activations in {linear, relu, step, hard_tanh, pwl_tanh})
     into a real 64-byte WAL64-framed vDNA-Lang Stage 1 binary strand + quaternary ACGT `.vdnat` text
     with optional Reed-Solomon RS(32,28) error correction. Executes with 0 LSB drift on the real
     `vDNA-Lang` ribosome (`vdna_ref.execute_strand`).
3. `lower_q16_to_vlkc_affine_z32`:
     Lowers square linear integer-weight Q16Networks to an exact `vl.key-state-capsule.v1` (`affine_z32`)
     specification for O(log N) 3-way Python / Native Rust / 0-import WASM horizon jumping.
4. `lower_q16_to_procedural_genome_cert`:
     Emits a dual-auditable `vl.procedural-model-genome.v1` structural certificate matching
     `The Virtual Layer/verifiers/audit.{py,mjs}`.
"""
from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .network import Layer, ManualNetwork, SparseLayer
from .q16 import (
    Q16_HALF,
    Q16_SCALE,
    Q16_THREE_HALVES,
    Q16Layer,
    Q16Network,
    Q16SparseLayer,
    assert_zero_float_json,
    canonical_zero_float_json,
    domain_digest_zero_float,
    q16_from_rational,
)

# ============================================================================
# Native vDNA-Lang Stage 1 Codon ISA Constants (zero external dependencies)
# ============================================================================
_VDNA_MAGIC = b"vDNA"
_VDNA_SPEC_VERSION = 1
_VDNA_PROFILE_SEQUENTIAL = 0x01
_VDNA_ECC_NONE = 0
_VDNA_ECC_RS32_28 = 1

_OP_NOP_JUNK = 0x00
_OP_ORF_START = 0x03
_OP_ORF_STOP = 0x0C
_OP_IMM_32 = 0x18
_OP_SLOT_GET = 0x24
_OP_SLOT_SET = 0x25
_OP_DUP = 0x2A
_OP_I32_MUL = 0x42
_OP_Q16_ADD_SAT = 0x48
_OP_Q16_MUL_TIE_EVEN = 0x4A
_OP_Q16_MAC_TIE_EVEN = 0x4B
_OP_TROP_MAX_ADD = 0xAC
_OP_TROP_MIN_ADD = 0xAD

_BASE_CHARS = "ACGT"
_BYTE_TO_CODON = tuple(
    _BASE_CHARS[(b >> 6) & 3]
    + _BASE_CHARS[(b >> 4) & 3]
    + _BASE_CHARS[(b >> 2) & 3]
    + _BASE_CHARS[b & 3]
    for b in range(256)
)
_F2_INGRESS_MAT = (0x8F, 0x1F, 0x3E, 0x7C, 0xF8, 0xF1, 0xE3, 0xC7)
_F2_INGRESS_BIAS = 0xA5
_MASK32 = 0xFFFF_FFFF


class LoweringError(ValueError):
    """Raised fail-closed when a Q16Network exceeds a target substrate's exact algebraic envelope."""


def _gf256_mul(a: int, b: int) -> int:
    a &= 0xFF
    b &= 0xFF
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


def _build_rs_gen() -> tuple[int, ...]:
    exp = [0] * 512
    x = 1
    for i in range(255):
        exp[i] = x
        x = _gf256_mul(x, 0x03)
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    g = [1]
    for i in range(4):
        root = exp[i]
        ng = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            ng[j] ^= c
            ng[j + 1] ^= _gf256_mul(c, root)
        g = ng
    return tuple(g)


_RS_GEN = _build_rs_gen()


def _rs32_28_encode_block(msg28: bytes) -> bytes:
    rem = [0, 0, 0, 0]
    for b in msg28:
        fb = b ^ rem[0]
        rem[0] = rem[1] ^ _gf256_mul(_RS_GEN[1], fb)
        rem[1] = rem[2] ^ _gf256_mul(_RS_GEN[2], fb)
        rem[2] = rem[3] ^ _gf256_mul(_RS_GEN[3], fb)
        rem[3] = _gf256_mul(_RS_GEN[4], fb)
    return msg28 + bytes(rem)


def _gf2_affine_8x8(x: int, mat: Sequence[int], bias: int) -> int:
    out = 0
    for r in range(8):
        bit = (mat[r] & x).bit_count() & 1
        out |= bit << r
    return out ^ (bias & 0xFF)


def _compute_f2_syndrome_u64(payload: bytes) -> int:
    lanes = [0x5A, 0xC3, 0x96, 0x69, 0x3C, 0xA5, 0xF0, 0x0F]
    for i, b in enumerate(payload):
        idx = i & 7
        t = _gf2_affine_8x8(b ^ ((i * 13) & 0xFF), _F2_INGRESS_MAT, _F2_INGRESS_BIAS)
        lanes[idx] = _gf2_affine_8x8(lanes[idx] ^ t, _F2_INGRESS_MAT, (i * 29) & 0xFF)
    out = 0
    for i in range(8):
        out |= lanes[i] << (8 * i)
    return out


def _encode_vdnat(data: bytes, group_per_line: int = 16) -> str:
    codons = [_BYTE_TO_CODON[b] for b in data]
    if group_per_line <= 0:
        return "".join(codons)
    return "\n".join(
        " ".join(codons[i : i + group_per_line])
        for i in range(0, len(codons), group_per_line)
    )


def _float_to_q16_exact(value: Any) -> int:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise LoweringError(f"Expected real numeric scalar for Q16 quantization, got {type(value).__name__}")
    try:
        frac = Fraction(value)
    except (ValueError, OverflowError, TypeError) as exc:
        raise LoweringError(f"Non-finite or invalid scalar for Q16 quantization: {value!r}") from exc
    return q16_from_rational(frac.numerator, frac.denominator)


def quantize_manual_network_to_q16(network: ManualNetwork) -> Q16Network:
    """Deterministically convert a floating-point `ManualNetwork` into a zero-float `Q16Network`."""
    if not isinstance(network, ManualNetwork):
        raise LoweringError("Expected a tempsynth ManualNetwork")
    q_layers: list[Q16Layer | Q16SparseLayer] = []
    for layer in network.layers:
        act = "pwl_tanh" if layer.activation == "tanh" else layer.activation
        if isinstance(layer, SparseLayer):
            conns = tuple(
                tuple(
                    (idx, q_w)
                    for idx, w in row
                    for q_w in (_float_to_q16_exact(w),)
                    if q_w != 0
                )
                for row in layer.connections
            )
            biases = tuple(_float_to_q16_exact(b) for b in layer.biases)
            q_layers.append(
                Q16SparseLayer(
                    input_size=layer.input_size,
                    connections=conns,
                    biases=biases,
                    activation=act,
                )
            )
        elif isinstance(layer, Layer):
            weights = tuple(
                tuple(_float_to_q16_exact(w) for w in row)
                for row in layer.weights
            )
            biases = tuple(_float_to_q16_exact(b) for b in layer.biases)
            q_layers.append(Q16Layer(weights=weights, biases=biases, activation=act))
        else:
            raise LoweringError(f"Unsupported layer type: {type(layer).__name__}")
    return Q16Network(
        input_size=network.input_size,
        layers=tuple(q_layers),
        name=f"{network.name}-q16",
    )


@dataclass(frozen=True)
class VDNALoweringArtifact:
    """Executable vDNA-Lang Stage 1 strand lowered with 0 LSB drift from a Q16Network."""

    network_fingerprint: str
    strand_bytes: bytes
    vdnat_text: str
    payload_sha256: str
    strand_sha256: str
    ecc_rs32_28: bool
    input_slots: tuple[int, ...]
    output_slots: tuple[int, ...]
    estimated_atp: int
    zonotope_bound: dict[str, Any]

    def manifest(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "contains_float": False,
            "ecc_rs32_28": self.ecc_rs32_28,
            "estimated_atp": self.estimated_atp,
            "input_slots": list(self.input_slots),
            "network_fingerprint": self.network_fingerprint,
            "output_slots": list(self.output_slots),
            "payload_sha256": self.payload_sha256,
            "schema": "tempsynth.vdna-lowering.v1",
            "strand_bytes_len": len(self.strand_bytes),
            "strand_sha256": self.strand_sha256,
            "vdnat_codons": len(self.strand_bytes),
            "zonotope_bound": self.zonotope_bound,
        }
        canonical_zero_float_json(body)
        return {**body, "artifact_digest": domain_digest_zero_float("tempsynth.vdna-lowering.v1", body)}


def _emit_imm32(buf: bytearray, val: int) -> int:
    buf.append(_OP_IMM_32)
    buf.extend(struct.pack("<i", val))
    return 2


def _emit_activation_opcodes(buf: bytearray, activation: str, scratch_slot: int) -> int:
    """Emit exact 0-LSB branchless vDNA-Lang opcodes transforming top-of-stack Q16 value.

    Uses only Stage 1–3 core opcodes supported by both `vdna_ref.py` and the shipped 0-import
    `vdna_vm_v3.wasm` micro-VM (no `OP_SWAP` dependency; `pwl_tanh` reuses `scratch_slot`,
    which is the neuron's own disjoint target `out_slot` overwritten immediately afterward).
    """
    if activation == "linear":
        return 0
    if activation == "relu":
        cost = _emit_imm32(buf, 0)
        buf.append(_OP_TROP_MAX_ADD)
        return cost + 2
    if activation == "step":
        cost = _emit_imm32(buf, 1)
        buf.append(_OP_Q16_ADD_SAT)
        cost += 2
        cost += _emit_imm32(buf, 0)
        buf.append(_OP_TROP_MAX_ADD)
        cost += 2
        cost += _emit_imm32(buf, 1)
        buf.append(_OP_TROP_MIN_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_SCALE)
        buf.append(_OP_I32_MUL)
        return cost + 2
    if activation == "hard_tanh":
        cost = _emit_imm32(buf, -Q16_SCALE)
        buf.append(_OP_TROP_MAX_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_SCALE)
        buf.append(_OP_TROP_MIN_ADD)
        return cost + 2
    if activation == "pwl_tanh":
        # SWAP-free 0-import WASM-compatible lowering using the neuron's own out_slot as scratch:
        # Stack: [x] -> SLOT_SET scratch -> [] (slots[scratch] = x)
        # -> SLOT_GET scratch -> [x] -> clamp(-32768, 32768) * 32768 -> [t1]
        # -> SLOT_GET scratch -> [t1, x] -> clamp(-98304, 98304) * 32768 -> [t1, t2]
        # -> Q16_ADD_SAT -> [t1 + t2] (out_slot is then immediately overwritten with t1 + t2).
        s = scratch_slot & 31
        buf.append(_OP_SLOT_SET)
        buf.append(s)
        cost = 2
        buf.append(_OP_SLOT_GET)
        buf.append(s)
        cost += 2
        cost += _emit_imm32(buf, -Q16_HALF)
        buf.append(_OP_TROP_MAX_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_HALF)
        buf.append(_OP_TROP_MIN_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_HALF)
        buf.append(_OP_Q16_MUL_TIE_EVEN)
        cost += 2
        buf.append(_OP_SLOT_GET)
        buf.append(s)
        cost += 2
        cost += _emit_imm32(buf, -Q16_THREE_HALVES)
        buf.append(_OP_TROP_MAX_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_THREE_HALVES)
        buf.append(_OP_TROP_MIN_ADD)
        cost += 2
        cost += _emit_imm32(buf, Q16_HALF)
        buf.append(_OP_Q16_MUL_TIE_EVEN)
        cost += 2
        buf.append(_OP_Q16_ADD_SAT)
        return cost + 2
    raise LoweringError(f"Unsupported activation for vDNA lowering: {activation!r}")


def lower_q16_to_vdna(
    network: Q16Network,
    *,
    ecc_rs32_28: bool = False,
    motif_id: int = 1,
    atp_bound: int = 1_000_000,
) -> VDNALoweringArtifact:
    """Lower a `Q16Network` into a native WAL64-framed `vDNA-Lang` binary + `.vdnat` strand.

    Uses ping-pong register banks `0..15` and `16..31` inside the 32-slot vDNA ribosome.
    Input vector `x_q16` is passed via `init_slots=list(x_q16)`. After execution, output values
    sit both on the ribosome stack `[y_0, ..., y_{out-1}]` and in `output_slots`.
    """
    if not isinstance(network, Q16Network):
        raise LoweringError("Expected a Q16Network")
    if network.input_size > 16 or any(layer.output_size > 16 for layer in network.layers):
        raise LoweringError(
            "Q16Network width exceeds 16-slot ping-pong register budget for 32-slot vDNA ribosome"
        )
    if type(ecc_rs32_28) is not bool:
        raise LoweringError("ecc_rs32_28 must be a strict bool")
    if type(motif_id) is not int or motif_id < 0 or motif_id > _MASK32:
        raise LoweringError("motif_id must be a uint32 strict int")
    if type(atp_bound) is not int or atp_bound < 0 or atp_bound > _MASK32:
        raise LoweringError("atp_bound must be a uint32 strict int in [0, 2^32 - 1]")

    body = bytearray()
    atp_cost = 0
    in_base = 0
    out_base = 16

    for layer_idx, layer in enumerate(network.layers):
        is_last = layer_idx == len(network.layers) - 1
        if isinstance(layer, Q16Layer):
            rows_iter = [
                ([(j, w) for j, w in enumerate(row) if w != 0], bias)
                for row, bias in zip(layer.weights, layer.biases)
            ]
        else:
            rows_iter = [
                (list(row), bias)
                for row, bias in zip(layer.connections, layer.biases)
            ]

        for out_idx, (terms, bias) in enumerate(rows_iter):
            # Accumulate bias + sum_j q16_mul_tie_even(w, slot[in_base + j]) via OP_Q16_MAC_TIE_EVEN
            # OP_Q16_MAC_TIE_EVEN pops (acc, b, a) in reverse stack order: push a, push b, push acc
            # Wait: stack order for [a, b, acc] -> acc=pop(), b=pop(), a=pop() => q16_add_sat(acc, q16_mul_tie_even(a, b))
            # So we start with acc = bias on stack, and for each (j, w):
            # push w, push slot[in_base+j], OP_Q16_MUL_TIE_EVEN, OP_Q16_ADD_SAT!
            # Wait: q16_add_sat(acc, q16_mul_tie_even(w, x)) is IDENTICAL to Q16Layer.run_q16!
            atp_cost += _emit_imm32(body, bias)
            for j, w in terms:
                atp_cost += _emit_imm32(body, w)
                body.append(_OP_SLOT_GET)
                body.append((in_base + j) & 31)
                atp_cost += 2
                body.append(_OP_Q16_MUL_TIE_EVEN)
                atp_cost += 2
                body.append(_OP_Q16_ADD_SAT)
                atp_cost += 2

            atp_cost += _emit_activation_opcodes(body, layer.activation, out_base + out_idx)

            if is_last:
                body.append(_OP_DUP)
                atp_cost += 1
            body.append(_OP_SLOT_SET)
            body.append((out_base + out_idx) & 31)
            atp_cost += 2

        if not is_last:
            in_base, out_base = out_base, in_base

    min_required_atp = atp_cost + 64
    if min_required_atp > _MASK32:
        raise LoweringError(f"Lowered strand ATP requirement {min_required_atp} exceeds uint32 ORF header bound")
    effective_atp_bound = max(atp_bound, min_required_atp)
    orf_hdr = struct.pack("<IHHI", motif_id, 0x0001, 0x0001, effective_atp_bound)
    payload = bytes([_OP_ORF_START]) + orf_hdr + bytes(body) + bytes([_OP_ORF_STOP])

    ecc_mode = _VDNA_ECC_RS32_28 if ecc_rs32_28 else _VDNA_ECC_NONE
    wire_payload = payload
    if ecc_rs32_28:
        padded = bytearray(payload)
        while len(padded) % 28 != 0:
            padded.append(_OP_NOP_JUNK)
        enc = bytearray()
        for off in range(0, len(padded), 28):
            enc.extend(_rs32_28_encode_block(bytes(padded[off : off + 28])))
        wire_payload = bytes(enc)

    payload_digest = hashlib.sha256(payload).digest()
    syndrome = _compute_f2_syndrome_u64(payload)
    header = struct.pack(
        "<4sHBBII32sQQ",
        _VDNA_MAGIC,
        _VDNA_SPEC_VERSION,
        _VDNA_PROFILE_SEQUENTIAL,
        ecc_mode,
        len(payload),
        0,
        payload_digest,
        syndrome,
        0,
    )
    strand_bytes = header + wire_payload
    return VDNALoweringArtifact(
        network_fingerprint=network.fingerprint,
        strand_bytes=strand_bytes,
        vdnat_text=_encode_vdnat(strand_bytes),
        payload_sha256=payload_digest.hex(),
        strand_sha256=hashlib.sha256(strand_bytes).hexdigest(),
        ecc_rs32_28=bool(ecc_rs32_28),
        input_slots=tuple(range(network.input_size)),
        output_slots=tuple(range(out_base, out_base + network.output_size)),
        estimated_atp=atp_cost,
        zonotope_bound=network.certify_zonotope_bound(0),
    )


@dataclass(frozen=True)
class VDNATileSpec:
    """Single 32-slot vDNA Stage 1 micro-strand tile within an arbitrary-width tiled Q16 lowering."""

    layer_index: int
    neuron_index: int
    tile_index: int
    is_final_tile: bool
    input_indices: tuple[int, ...]
    strand_bytes: bytes
    strand_sha256: str
    estimated_atp: int


@dataclass(frozen=True)
class VDNATiledLoweringArtifact:
    """Arbitrary-width 0-LSB tiled vDNA Stage 1 lowering for any Q16Network (no 16-wide wall)."""

    network_fingerprint: str
    input_size: int
    output_size: int
    layer_output_sizes: tuple[int, ...]
    tiles: tuple[VDNATileSpec, ...]
    ecc_rs32_28: bool
    total_estimated_atp: int
    zonotope_bound: dict[str, Any]

    def manifest(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "contains_float": False,
            "ecc_rs32_28": self.ecc_rs32_28,
            "input_size": self.input_size,
            "layer_output_sizes": list(self.layer_output_sizes),
            "network_fingerprint": self.network_fingerprint,
            "output_size": self.output_size,
            "schema": "tempsynth.vdna-tiled-lowering.v1",
            "tile_count": len(self.tiles),
            "tile_digests": [t.strand_sha256 for t in self.tiles],
            "total_estimated_atp": self.total_estimated_atp,
            "zonotope_bound": self.zonotope_bound,
        }
        canonical_zero_float_json(body)
        return {**body, "artifact_digest": domain_digest_zero_float("tempsynth.vdna-tiled-lowering.v1", body)}


def _pack_vdna_orf_strand(
    body: bytes,
    *,
    atp_cost: int,
    ecc_rs32_28: bool,
    motif_id: int,
    atp_bound: int,
) -> tuple[bytes, bytes]:
    min_required_atp = atp_cost + 64
    if min_required_atp > _MASK32:
        raise LoweringError(f"Lowered strand ATP requirement {min_required_atp} exceeds uint32 ORF header bound")
    effective_atp_bound = max(atp_bound, min_required_atp)
    orf_hdr = struct.pack("<IHHI", motif_id & _MASK32, 0x0001, 0x0001, effective_atp_bound)
    payload = bytes([_OP_ORF_START]) + orf_hdr + bytes(body) + bytes([_OP_ORF_STOP])

    ecc_mode = _VDNA_ECC_RS32_28 if ecc_rs32_28 else _VDNA_ECC_NONE
    wire_payload = payload
    if ecc_rs32_28:
        padded = bytearray(payload)
        while len(padded) % 28 != 0:
            padded.append(_OP_NOP_JUNK)
        enc = bytearray()
        for off in range(0, len(padded), 28):
            enc.extend(_rs32_28_encode_block(bytes(padded[off : off + 28])))
        wire_payload = bytes(enc)

    payload_digest = hashlib.sha256(payload).digest()
    syndrome = _compute_f2_syndrome_u64(payload)
    header = struct.pack(
        "<4sHBBII32sQQ",
        _VDNA_MAGIC,
        _VDNA_SPEC_VERSION,
        _VDNA_PROFILE_SEQUENTIAL,
        ecc_mode,
        len(payload),
        0,
        payload_digest,
        syndrome,
        0,
    )
    return header + wire_payload, payload_digest


def lower_q16_to_vdna_tiled(
    network: Q16Network,
    *,
    ecc_rs32_28: bool = False,
    motif_id: int = 1,
    atp_bound: int = 1_000_000,
    tile_width: int = 16,
) -> VDNATiledLoweringArtifact:
    """Lower an ARBITRARY-WIDTH multi-layer `Q16Network` (32, 64, 128, 1024+ neurons!) into
    an exact 0-LSB sequence of 32-slot vDNA Stage 1 micro-strands preserving exact sequential
    Q16.16 tie-to-even + saturating-add semantics."""
    if not isinstance(network, Q16Network):
        raise LoweringError("Expected a Q16Network")
    if type(ecc_rs32_28) is not bool:
        raise LoweringError("ecc_rs32_28 must be a strict bool")
    if type(motif_id) is not int or motif_id < 0 or motif_id > _MASK32:
        raise LoweringError("motif_id must be a uint32 strict int")
    if type(atp_bound) is not int or atp_bound < 0 or atp_bound > _MASK32:
        raise LoweringError("atp_bound must be a uint32 strict int in [0, 2^32 - 1]")
    if type(tile_width) is not int or not (1 <= tile_width <= 30):
        raise LoweringError("tile_width must be in [1, 30] for 32-slot vDNA ribosome tiles")

    tiles: list[VDNATileSpec] = []
    total_atp = 0
    layer_out_sizes: list[int] = []
    cur_motif = motif_id

    for layer_idx, layer in enumerate(network.layers):
        layer_out_sizes.append(layer.output_size)
        if isinstance(layer, Q16Layer):
            rows_iter = [
                ([(j, w) for j, w in enumerate(row) if w != 0], bias)
                for row, bias in zip(layer.weights, layer.biases)
            ]
        else:
            rows_iter = [
                (list(row), bias)
                for row, bias in zip(layer.connections, layer.biases)
            ]
        for neuron_idx, (terms, bias) in enumerate(rows_iter):
            chunks: list[list[tuple[int, int]]] = (
                [terms[i : i + tile_width] for i in range(0, len(terms), tile_width)]
                if terms
                else [[]]
            )
            for t_idx, chunk in enumerate(chunks):
                is_first = t_idx == 0
                is_final = t_idx == len(chunks) - 1
                body = bytearray()
                atp_cost = 0
                if is_first:
                    atp_cost += _emit_imm32(body, bias)
                else:
                    # Running partial accumulator passed in slot `len(chunk)`!
                    body.append(_OP_SLOT_GET)
                    body.append(len(chunk) & 31)
                    atp_cost += 2
                for local_slot, (_j, w) in enumerate(chunk):
                    atp_cost += _emit_imm32(body, w)
                    body.append(_OP_SLOT_GET)
                    body.append(local_slot & 31)
                    atp_cost += 2
                    body.append(_OP_Q16_MUL_TIE_EVEN)
                    atp_cost += 2
                    body.append(_OP_Q16_ADD_SAT)
                    atp_cost += 2
                if is_final:
                    atp_cost += _emit_activation_opcodes(body, layer.activation, 31)
                body.append(_OP_DUP)
                atp_cost += 1
                body.append(_OP_SLOT_SET)
                body.append(31)
                atp_cost += 2
                strand_bytes, _ = _pack_vdna_orf_strand(
                    bytes(body),
                    atp_cost=atp_cost,
                    ecc_rs32_28=ecc_rs32_28,
                    motif_id=cur_motif,
                    atp_bound=atp_bound,
                )
                cur_motif = (cur_motif + 1) & _MASK32
                total_atp += atp_cost
                tiles.append(
                    VDNATileSpec(
                        layer_index=layer_idx,
                        neuron_index=neuron_idx,
                        tile_index=t_idx,
                        is_final_tile=is_final,
                        input_indices=tuple(j for j, _ in chunk),
                        strand_bytes=strand_bytes,
                        strand_sha256=hashlib.sha256(strand_bytes).hexdigest(),
                        estimated_atp=atp_cost,
                    )
                )

    return VDNATiledLoweringArtifact(
        network_fingerprint=network.fingerprint,
        input_size=network.input_size,
        output_size=network.output_size,
        layer_output_sizes=tuple(layer_out_sizes),
        tiles=tuple(tiles),
        ecc_rs32_28=bool(ecc_rs32_28),
        total_estimated_atp=total_atp,
        zonotope_bound=network.certify_zonotope_bound(0),
    )


def execute_tiled_vdna_artifact(
    artifact: VDNATiledLoweringArtifact,
    x_q16: Sequence[int],
    execute_strand_fn: Any,
    *,
    atp_budget: int = 1_000_000,
) -> tuple[int, ...]:
    """Execute a `VDNATiledLoweringArtifact` tile-by-tile on any real vDNA Stage 1 ribosome
    (`vdna_ref.execute_strand`), returning exact 0-LSB Q16 outputs for arbitrary network widths."""
    if len(x_q16) != artifact.input_size:
        raise LoweringError(f"Expected {artifact.input_size} Q16 inputs, got {len(x_q16)}")
    cur_vec = [int(v) for v in x_q16]
    # Group tiles by layer_index in order
    tiles_by_layer: dict[int, list[VDNATileSpec]] = {}
    for t in artifact.tiles:
        tiles_by_layer.setdefault(t.layer_index, []).append(t)
    for l_idx, out_sz in enumerate(artifact.layer_output_sizes):
        layer_tiles = tiles_by_layer.get(l_idx, [])
        next_vec = [0] * out_sz
        acc_by_neuron: dict[int, int] = {}
        for tile in layer_tiles:
            slots = [cur_vec[j] for j in tile.input_indices]
            if tile.tile_index > 0:
                slots.append(acc_by_neuron[tile.neuron_index])
            res = execute_strand_fn(tile.strand_bytes, atp_budget=atp_budget, init_slots=slots)
            if getattr(res, "status", None) != "OK" or not getattr(res, "stack", None):
                raise LoweringError(
                    f"Tiled vDNA execution failed at L{l_idx} N{tile.neuron_index} T{tile.tile_index}: {getattr(res, 'fault_code', res)}"
                )
            val = int(res.stack[-1])
            if tile.is_final_tile:
                next_vec[tile.neuron_index] = val
            else:
                acc_by_neuron[tile.neuron_index] = val
        cur_vec = next_vec
    return tuple(cur_vec)


def lower_q16_to_vlkc_affine_z32_spec(
    network: Q16Network,
    *,
    capsule_id: str,
    init_state_z32: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Fold a square linear integer-weight `Q16Network` of ARBITRARY dimension into exact `VLKC affine_z32` parameters.

    Fails closed (`LoweringError`) if any layer is non-linear, non-square overall, or has
    fractional Q16.16 weights/biases (not multiples of `Q16_SCALE = 65536`), so `VLKC affine_z32`
    is NEVER approximated or forged on nonlinear/fractional maps.
    """
    if not isinstance(network, Q16Network):
        raise LoweringError("Expected a Q16Network")
    if type(capsule_id) is not str or not capsule_id.strip():
        raise LoweringError("capsule_id must be a non-empty string")
    if network.input_size != network.output_size:
        raise LoweringError(
            f"VLKC affine_z32 requires square operator (in={network.input_size} != out={network.output_size})"
        )
    dim = network.input_size
    if dim < 1:
        raise LoweringError(f"VLKC affine_z32 requires input_size >= 1, got input_size={dim}")
    # Compose exact integer affine map: y = M x + b (mod 2^32)
    cur_m: list[list[int]] = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
    cur_b: list[int] = [0] * dim

    for l_idx, layer in enumerate(network.layers):
        if layer.activation != "linear":
            raise LoweringError(
                f"Layer {l_idx} has non-linear activation {layer.activation!r}; "
                "cannot lower to exact VLKC affine_z32 (use lower_q16_to_vdna instead)"
            )
        if isinstance(layer, Q16Layer):
            rows_w = layer.weights
        else:
            dense = [[0] * layer.input_size for _ in range(layer.output_size)]
            for r_i, r_terms in enumerate(layer.connections):
                for c_i, w in r_terms:
                    dense[r_i][c_i] = w
            rows_w = tuple(tuple(r) for r in dense)

        int_w: list[list[int]] = []
        for r_i, row in enumerate(rows_w):
            int_row: list[int] = []
            for c_i, w in enumerate(row):
                if w % Q16_SCALE != 0:
                    raise LoweringError(
                        f"Layer {l_idx}[{r_i},{c_i}] weight {w} is fractional in Q16.16; "
                        "exact Z/2^32Z affine_z32 requires integer weights (divisible by 65536)"
                    )
                int_row.append((w // Q16_SCALE) & _MASK32)
            int_w.append(int_row)
        int_b: list[int] = []
        for b_i, b in enumerate(layer.biases):
            if b % Q16_SCALE != 0:
                raise LoweringError(
                    f"Layer {l_idx} bias[{b_i}]={b} is fractional in Q16.16; "
                    "exact Z/2^32Z affine_z32 requires integer biases (divisible by 65536)"
                )
            int_b.append((b // Q16_SCALE) & _MASK32)

        # Compose: new_M = int_w @ cur_m, new_b = int_w @ cur_b + int_b (mod 2^32)
        new_m = [
            [
                sum(int_w[i][k] * cur_m[k][j] for k in range(len(cur_m))) & _MASK32
                for j in range(dim)
            ]
            for i in range(layer.output_size)
        ]
        new_b = [
            (sum(int_w[i][k] * cur_b[k] for k in range(len(cur_b))) + int_b[i]) & _MASK32
            for i in range(layer.output_size)
        ]
        cur_m, cur_b = new_m, new_b

    # Augmented (dim+1) x (dim+1) homogeneous matrix for VLKC affine_z32: [M | b; 0 | 1]
    aug_dim = dim + 1
    aug_mat: list[list[int]] = [cur_m[i] + [cur_b[i]] for i in range(dim)]
    aug_mat.append([0] * dim + [1])

    if init_state_z32 is None:
        state_vals = [0] * dim + [1]
    else:
        if len(init_state_z32) != dim or any(type(v) is not int for v in init_state_z32):
            raise LoweringError(f"init_state_z32 must contain {dim} strict ints")
        state_vals = [v & _MASK32 for v in init_state_z32] + [1]

    spec = {
        "capsule_id": capsule_id,
        "contains_float": False,
        "dim": aug_dim,
        "matrix": aug_mat,
        "network_fingerprint": network.fingerprint,
        "schema": "tempsynth.vlkc-affine-z32-spec.v1",
        "substrate": "affine_z32",
        "values": state_vals,
    }
    assert_zero_float_json(canonical_zero_float_json(spec))
    return spec


def lower_q16_to_procedural_genome_cert(
    network: Q16Network,
    *,
    model_id: str,
) -> dict[str, Any]:
    """Emit a dual-auditable `vl.procedural-model-genome.v1` certificate matching `The Virtual Layer`
    (`verifiers/audit.py` and `verifiers/audit.mjs`, exact 13-key root / 14-key per-tensor schema).
    """
    if not isinstance(network, Q16Network):
        raise LoweringError("Expected a Q16Network")
    if not isinstance(model_id, str) or not model_id.strip():
        raise LoweringError("model_id must be non-empty")

    tensors: list[dict[str, Any]] = []
    sum_dense = 0
    sum_proc = 0
    for idx, layer in enumerate(network.layers):
        rows = layer.output_size
        cols = layer.input_size
        w_dense = 4 * rows * cols
        nnz = layer.nonzero_weight_count
        w_proc = 12 * nnz
        w_name = f"layer_{idx:03d}.weight"
        w_digest = domain_digest_zero_float(
            "tempsynth.q16-tensor.v1",
            {"layer": idx, "manifest": layer.manifest(), "role": "weight"},
        )
        tensors.append({
            "dense_bytes": w_dense,
            "factor_digest": w_digest,
            "frob_err_den": 1,
            "frob_err_num": 0,
            "has_diag": False,
            "kind": "structural_2d",
            "name": w_name,
            "orbit_len": 0,
            "procedural_bytes": w_proc,
            "rank": 0,
            "rel_frob_err_den": 1,
            "rel_frob_err_num": 0,
            "shape": [rows, cols],
            "sparse_nnz": nnz,
        })
        sum_dense += w_dense
        sum_proc += w_proc

        b_dense = 4 * rows
        b_name = f"layer_{idx:03d}.bias"
        b_digest = domain_digest_zero_float(
            "tempsynth.q16-tensor.v1",
            {"biases": list(layer.biases), "layer": idx, "role": "bias"},
        )
        tensors.append({
            "dense_bytes": b_dense,
            "factor_digest": b_digest,
            "frob_err_den": 1,
            "frob_err_num": 0,
            "has_diag": False,
            "kind": "dense_vector",
            "name": b_name,
            "orbit_len": 0,
            "procedural_bytes": b_dense,
            "rank": 0,
            "rel_frob_err_den": 1,
            "rel_frob_err_num": 0,
            "shape": [rows],
            "sparse_nnz": 0,
        })
        sum_dense += b_dense
        sum_proc += b_dense

    tensors.sort(key=lambda item: item["name"])
    zono = network.certify_zonotope_bound(0)
    body: dict[str, Any] = {
        "architecture": {
            "input_size": network.input_size,
            "layer_count": len(network.layers),
            "network_fingerprint": network.fingerprint,
            "output_size": network.output_size,
            "q16_scale": Q16_SCALE,
            "zonotope_final_rho_q16": zono["final_rho_q16"],
        },
        "compression_ratio_den": sum_proc,
        "compression_ratio_num": sum_dense,
        "dense_bytes_total": sum_dense,
        "max_rel_frob_error_den": 1,
        "max_rel_frob_error_num": 0,
        "model_id": model_id,
        "procedural_bytes_total": sum_proc,
        "schema": "vl.procedural-model-genome.v1",
        "seed_digest": network.fingerprint,
        "synthesis_mode": "procedural_seed",
        "tensors": tensors,
    }
    canonical_zero_float_json(body)
    return {**body, "genome_digest": domain_digest_zero_float("vl.procedural-model-genome.v1", body)}
