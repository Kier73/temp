r"""Observation-to-Verified-Silicon Compiler (`tempsynth.observation_to_silicon`).

Compiles real standalone black-box synthesized `.interpreter.json` artifacts
(`intelligent_emulation.synthesized-interpreter.v1`) end-to-end into formally
optimized, zero-SGD, zero-float hardware silicon:

$$\mathcal{M}_{\text{obs}}\;(\texttt{.interpreter.json})
  \;\xrightarrow{\text{Ingest \& Seal-Check}}\; \mathcal{C}_{\text{raw}}
  \;\xrightarrow{\text{VLD ProofProducingEGraph}}\; (\mathcal{C}_{\text{opt}}, \Pi_{\text{eq}})
  \;\xrightarrow{\text{Zero-SGD Handwrite}}\; \mathcal{N}_{\text{Q16}}
  \;\xrightarrow{\text{0-LSB Lower}}\; (\text{vDNA-Lang},\; \text{Verilog-2001 RTL})
  \;\xrightarrow{\text{Live } \texttt{iverilog}/\texttt{vvp}}\; 0\text{ mismatches!}$$

Strictly zero-float pure-integer module (SAVCE T-06: zero float literals,
zero true division `/`, zero `float()`, zero `math` imports).

Supports all three operational families synthesized by `Intelligent-Emulation-main`:
  1. `mealy_transducer` (e.g., `hidden_mode_protocol.interpreter.json`, 7 states, 5 symbols, 5 outputs)
  2. `register_isa` (e.g., `unknown_isa.interpreter.json`, 8 secret-permuted opcodes, 3x8-bit regs + Z/C flags)
  3. `modular_stream` (e.g., `stream_checksum.interpreter.json`, mod 251, W=2, P=2, sync guard 0x7E —
     realized with ZERO division and ZERO `%` via exact pure-ReLU binary-restoring modular subtraction!)

Also implements a Hard Drift-to-Silicon Re-Synthesis Stress Test injecting a subtle
non-immediate protocol mutation (`7 -> 8` states), detecting the concrete counterexample
witness, re-synthesizing with monotone suffix retention (`E_1 subseteq E_2`), re-optimizing
through VLD's `ProofProducingEGraph`, and re-verifying bit-exact parity live in WSL2
`iverilog`/`vvp`.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .handwrite_ai import (
    ActiveLStarQuotientLearner,
    BlackBoxStatefulWorld,
    handwrite_q16_automaton_network,
)
from .lowering import (
    VDNATiledLoweringArtifact,
    execute_tiled_vdna_artifact,
    lower_q16_to_vdna_tiled,
)
from .q16 import (
    Q16_SCALE,
    Q16Error,
    Q16Network,
    Q16SparseLayer,
    assert_zero_float_json,
    canonical_zero_float_json,
    domain_digest_zero_float,
)
from .rtl_lowering import (
    Q16VerilogArtifact,
    audit_verilog_zero_float,
    emit_q16_verilog_testbench,
    lower_q16_to_verilog,
)

OBSERVATION_TO_SILICON_SCHEMA: str = "tempsynth.observation-to-verified-silicon.v1"
DRIFT_TO_SILICON_SCHEMA: str = "tempsynth.drift-to-verified-silicon.v1"
INTERPRETER_SCHEMA: str = "intelligent_emulation.synthesized-interpreter.v1"
CAPABILITY_ENVELOPE_SCHEMA: str = "vl.capability-envelope.v1"

_VEC_LINE_RE = re.compile(r"^VEC\s+(\d+):\s*(.*)$")


class ObservationToSiliconError(Q16Error):
    """Raised fail-closed on tampered interpreters, proof failures, overflow, or RTL mismatches."""


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_vld_importable() -> None:
    vld_src = _workspace_root().joinpath("Virtual-Layer-Dynamics-main", "src")
    if vld_src.is_dir():
        s = str(vld_src)
        if s not in sys.path:
            sys.path.insert(0, s)


def _load_vld_optimizer() -> tuple[Any, Any, Any]:
    """Import VLD's `IntentExpr`, `egraph_optimizer`, and standalone `independent_audit`."""
    _ensure_vld_importable()
    try:
        from vld import compiler as vld_compiler  # type: ignore[import-not-found]
        from vld import egraph_optimizer as vld_egraph  # type: ignore[import-not-found]
        from vld import independent_audit as vld_audit  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ObservationToSiliconError(
            f"Virtual-Layer-Dynamics-main (`vld.egraph_optimizer`) is required: {exc}"
        ) from exc
    return vld_compiler, vld_egraph, vld_audit


def _load_vdna_ref_module() -> Any | None:
    p = _workspace_root().joinpath("vDNA-Lang", "reference", "stage1", "vdna_ref.py")
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_live_vdna_ref_silicon", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canonical_ie_bytes(payload: Any) -> bytes:
    """Exact canonical UTF-8 JSON bytes matching `Intelligent-Emulation-main` `kernel.canonical_bytes`."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _ie_digest(payload: Any) -> str:
    return hashlib.sha256(_canonical_ie_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Fail-Closed Standalone `.interpreter.json` Ingestion & Reference Execution
# ============================================================================


@dataclass(frozen=True)
class IngestedInterpreter:
    """Tamper-verified standalone interpreter loaded directly from `.interpreter.json`."""

    system_id: str
    version: str
    model_kind: str
    interface: dict[str, Any]
    model_spec: dict[str, Any]
    invariants: tuple[str, ...]
    interpreter_digest: str
    source_path: str
    source_file_sha256: str

    @classmethod
    def from_dict(
        cls,
        doc: Mapping[str, Any],
        *,
        source_path: str = "<memory>",
        source_file_sha256: str = "",
    ) -> IngestedInterpreter:
        if not isinstance(doc, Mapping):
            raise ObservationToSiliconError("Interpreter artifact must be a JSON object.")
        if doc.get("schema") != INTERPRETER_SCHEMA:
            raise ObservationToSiliconError(
                f"Unsupported interpreter schema {doc.get('schema')!r}; expected {INTERPRETER_SCHEMA!r}."
            )
        model_kind = str(doc.get("model_kind", ""))
        if model_kind not in {"mealy_transducer", "register_isa", "modular_stream"}:
            raise ObservationToSiliconError(f"Unsupported model_kind {model_kind!r}.")
        declared_digest = str(doc.get("interpreter_digest", ""))
        unsigned = {
            "interface": copy.deepcopy(doc.get("interface")),
            "invariants": list(doc.get("invariants", ())),
            "model_kind": model_kind,
            "model_spec": copy.deepcopy(doc.get("model_spec")),
            "schema": INTERPRETER_SCHEMA,
            "system_id": str(doc.get("system_id", "")),
            "version": str(doc.get("version", "")),
        }
        expected_digest = _ie_digest(unsigned)
        if declared_digest != expected_digest:
            raise ObservationToSiliconError(
                f"Tampered interpreter artifact: declared digest {declared_digest!r} != computed {expected_digest!r}."
            )
        return cls(
            system_id=unsigned["system_id"],
            version=unsigned["version"],
            model_kind=model_kind,
            interface=dict(unsigned["interface"]),
            model_spec=dict(unsigned["model_spec"]),
            invariants=tuple(str(x) for x in unsigned["invariants"]),
            interpreter_digest=declared_digest,
            source_path=source_path,
            source_file_sha256=source_file_sha256 or hashlib.sha256(_canonical_ie_bytes(doc)).hexdigest(),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> IngestedInterpreter:
        p = Path(path).resolve()
        if not p.is_file():
            raise ObservationToSiliconError(f"Interpreter artifact not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw, source_path=str(p), source_file_sha256=_file_sha256(p))

    def initial_state(self) -> dict[str, Any]:
        if self.model_kind == "mealy_transducer":
            return {"state": str(self.model_spec["initial_state"]), "last_output": None}
        if self.model_kind == "register_isa":
            return copy.deepcopy(self.model_spec["initial_state"])
        if self.model_kind == "modular_stream":
            order = int(self.model_spec["window_order"])
            return {
                "acc": int(self.model_spec["initial_acc"]),
                "window": [0] * order,
                "phase": 0,
                "frame_sync": False,
            }
        raise ObservationToSiliconError(f"Unsupported model_kind {self.model_kind!r}")

    def step(self, state: Mapping[str, Any], event: Any) -> tuple[dict[str, Any], Any]:
        if self.model_kind == "mealy_transducer":
            cur = str(state["state"])
            sym = str(event)
            cell = self.model_spec["transitions"][cur][sym]
            out = copy.deepcopy(cell["output"])
            return {"state": str(cell["next_state"]), "last_output": out}, out

        if self.model_kind == "register_isa":
            op = str(event["op"])
            rule = self.model_spec["opcode_rules"][op]
            nxt = _apply_isa_micro_op(
                state,
                op_kind=str(rule["op_kind"]),
                flag_mode=str(rule["flag_mode"]),
                dst=str(event["dst"]),
                src=str(event["src"]),
                imm=int(event["imm"]),
            )
            return nxt, copy.deepcopy(nxt)

        if self.model_kind == "modular_stream":
            b = int(event)
            mod = int(self.model_spec["modulus"])
            order = int(self.model_spec["window_order"])
            period = int(self.model_spec["phase_period"])
            init_acc = int(self.model_spec["initial_acc"])
            structured = bool(self.model_spec.get("structured_output", False))
            guards = self.model_spec.get("sync_guards", {})
            guard = guards.get(str(b))
            acc = int(state["acc"])
            window = [int(x) for x in state["window"]]
            phase = int(state["phase"])
            if guard is not None:
                emitted_acc = (int(guard["out_acc_coeff"]) * acc + int(guard["out_bias"])) % mod
                emitted_sync = bool(guard.get("frame_sync", True))
                if bool(guard.get("resets_state", True)):
                    nxt_acc = int(guard.get("reset_acc", init_acc)) % mod
                    nxt_window = [0] * order
                    nxt_phase = 0
                else:
                    nxt_acc = emitted_acc
                    nxt_window = ([b] + window)[:order] if order > 0 else []
                    nxt_phase = (phase + 1) % period
                nxt_state = {
                    "acc": nxt_acc,
                    "window": nxt_window,
                    "phase": nxt_phase,
                    "frame_sync": emitted_sync,
                }
                out: Any = {"acc": emitted_acc, "frame_sync": emitted_sync} if structured else emitted_acc
                return nxt_state, out
            law = self.model_spec["phase_laws"][phase]
            nxt_acc = (
                int(law["acc_weight"]) * acc
                + int(law["input_weight"]) * b
                + sum(int(w) * window[i] for i, w in enumerate(law["window_weights"]))
                + int(law["bias"])
            ) % mod
            nxt_window = ([b] + window)[:order] if order > 0 else []
            nxt_phase = (phase + 1) % period
            nxt_state = {
                "acc": nxt_acc,
                "window": nxt_window,
                "phase": nxt_phase,
                "frame_sync": False,
            }
            out = {"acc": nxt_acc, "frame_sync": False} if structured else nxt_acc
            return nxt_state, out

        raise ObservationToSiliconError(f"Unsupported model_kind {self.model_kind!r}")

    def run(self, sequence: Sequence[Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        st = self.initial_state()
        outs: list[Any] = []
        for ev in sequence:
            st, out = self.step(st, ev)
            outs.append(out)
        return tuple(outs), st


def _apply_isa_micro_op(
    state: Mapping[str, Any],
    *,
    op_kind: str,
    flag_mode: str,
    dst: str,
    src: str,
    imm: int,
) -> dict[str, Any]:
    regs = {k: int(v) & 0xFF for k, v in state["registers"].items()}
    flags = {k: int(v) & 1 for k, v in state["flags"].items()}
    d_val = regs[dst]
    s_val = regs[src]
    z_in = flags.get("Z", 0)
    c_in = flags.get("C", 0)
    raw_carry = c_in

    if op_kind == "nop":
        res = d_val
    elif op_kind == "clear":
        res = 0
        raw_carry = 0
    elif op_kind == "load_imm":
        res = imm & 0xFF
    elif op_kind == "mov":
        res = s_val
    elif op_kind == "inc":
        total = d_val + 1
        res = total & 0xFF
        raw_carry = (total >> 8) & 1
    elif op_kind == "dec":
        res = (d_val - 1) & 0xFF
        raw_carry = 1 if d_val == 0 else 0
    elif op_kind == "add":
        total = d_val + s_val
        res = total & 0xFF
        raw_carry = (total >> 8) & 1
    elif op_kind == "sub":
        res = (d_val - s_val) & 0xFF
        raw_carry = 1 if d_val < s_val else 0
    elif op_kind == "xor":
        res = d_val ^ s_val
        raw_carry = 0
    elif op_kind == "and":
        res = d_val & s_val
        raw_carry = 0
    elif op_kind == "or":
        res = d_val | s_val
        raw_carry = 0
    elif op_kind == "not":
        res = (~d_val) & 0xFF
        raw_carry = 0
    elif op_kind == "shl":
        res = (d_val << 1) & 0xFF
        raw_carry = (d_val >> 7) & 1
    elif op_kind == "shr":
        res = (d_val >> 1) & 0xFF
        raw_carry = d_val & 1
    elif op_kind == "add_imm":
        total = d_val + imm
        res = total & 0xFF
        raw_carry = (total >> 8) & 1
    elif op_kind == "xor_imm":
        res = d_val ^ imm
        raw_carry = 0
    elif op_kind == "adc":
        total = d_val + s_val + c_in
        res = total & 0xFF
        raw_carry = (total >> 8) & 1
    elif op_kind == "sbc":
        res = (d_val - s_val - c_in) & 0xFF
        raw_carry = 1 if d_val < (s_val + c_in) else 0
    elif op_kind == "rol":
        res = ((d_val << 1) | (d_val >> 7)) & 0xFF
        raw_carry = (d_val >> 7) & 1
    elif op_kind == "ror":
        res = ((d_val >> 1) | ((d_val & 1) << 7)) & 0xFF
        raw_carry = d_val & 1
    elif op_kind == "rcl":
        res = ((d_val << 1) | c_in) & 0xFF
        raw_carry = (d_val >> 7) & 1
    elif op_kind == "rcr":
        res = ((d_val >> 1) | (c_in << 7)) & 0xFF
        raw_carry = d_val & 1
    elif op_kind == "cmovz":
        res = s_val if z_in == 1 else d_val
    elif op_kind == "cmovnz":
        res = s_val if z_in == 0 else d_val
    elif op_kind == "cmovc":
        res = s_val if c_in == 1 else d_val
    elif op_kind == "swap_nib":
        res = ((d_val & 0x0F) << 4) | ((d_val >> 4) & 0x0F)
    else:
        raise ObservationToSiliconError(f"Unsupported ISA op_kind {op_kind!r}")

    regs[dst] = res
    z_out = z_in
    c_out = c_in
    if flag_mode == "keep":
        pass
    elif flag_mode == "set_z_keep_c":
        z_out = 1 if res == 0 else 0
    elif flag_mode == "set_z_clear_c":
        z_out = 1 if res == 0 else 0
        c_out = 0
    elif flag_mode == "set_z_set_c":
        z_out = 1 if res == 0 else 0
        c_out = raw_carry & 1
    elif flag_mode == "keep_z_set_c":
        c_out = raw_carry & 1
    else:
        raise ObservationToSiliconError(f"Unsupported ISA flag_mode {flag_mode!r}")

    if "Z" in flags:
        flags["Z"] = z_out
    if "C" in flags:
        flags["C"] = c_out
    return {"registers": regs, "flags": flags}


# ============================================================================
# 2. Analytic Zero-SGD Compiler: Optimized Boolean DAG -> Zero-Float Q16Network
# ============================================================================


def compile_boolean_dag_to_q16_network(
    input_names: Sequence[str],
    outputs: Mapping[str, Any],
    *,
    output_order: Sequence[str] | None = None,
    name: str = "egraph-optimized-q16-silicon",
) -> Q16Network:
    r"""Compile an optimized multi-output Boolean `IntentExpr` DAG into a zero-float `Q16Network`.

    Every Boolean wire $b \in \{0, 1\}$ is encoded in Q16.16 as $S \cdot b \in \{0, 65536\}$:
      - `b_const(v)`:   bias $= v S$, 0 MACs
      - `b_not(a)`:     $\operatorname{ReLU}(S - a)$ (1 layer, 1 MAC)
      - `b_and(a, b)`:  $\operatorname{ReLU}(a + b - S)$ (1 layer, 2 MACs)
      - `b_or(a, b)`:   Stage A: $u = \operatorname{ReLU}(S - a - b)$, Stage B: $\operatorname{ReLU}(S - u)$
      - `b_xor(a, b)`:  Stage A: $p = \operatorname{ReLU}(a - b),\; q = \operatorname{ReLU}(b - a)$, Stage B: $\operatorname{ReLU}(p + q)$
      - `b_mux(s,h,l)`: Stage A: $p = \operatorname{ReLU}(s + h - S),\; q = \operatorname{ReLU}(l - s)$, Stage B: $\operatorname{ReLU}(p + q)$

    Performs global CSE deduplication (each unique `expr_digest` materialized once) AND
    liveness-based skip-wire pruning so dead intermediates are dropped immediately.
    """
    in_list = list(input_names)
    in_idx_map = {n: i for i, n in enumerate(in_list)}
    ordered_out_names = list(output_order) if output_order is not None else sorted(outputs.keys())

    # 1. Deduplicate DAG nodes & compute topological depth levels
    node_by_dg: dict[str, Any] = {}
    level_of: dict[str, int] = {}

    def _collect(node: Any) -> int:
        dg = node.expr_digest
        if dg in level_of:
            return level_of[dg]
        node_by_dg[dg] = node
        op = node.op
        if op == "b_var":
            vname = str(node.params["name"])
            if vname not in in_idx_map:
                raise ObservationToSiliconError(f"Unknown Boolean variable {vname!r} not in circuit inputs.")
            level_of[dg] = 0
            return 0
        if op == "b_const":
            level_of[dg] = 1
            return 1
        if op not in {"b_not", "b_and", "b_or", "b_xor", "b_mux"}:
            raise ObservationToSiliconError(f"Unsupported Boolean DAG op for Q16 lowering: {op!r}")
        ch_lvls = [_collect(ch) for ch in node.args]
        lvl = 1 + max(ch_lvls)
        level_of[dg] = lvl
        return lvl

    out_dgs = [outputs[k].expr_digest for k in ordered_out_names]
    for k in ordered_out_names:
        _collect(outputs[k])

    max_lvl = max(level_of.values(), default=0)

    # 2. Compute exact liveness (`last_needed_level[dg]`) so skip wires stay minimal!
    last_needed: dict[str, int] = {}
    for dg in out_dgs:
        last_needed[dg] = max_lvl + 1
    for dg, node in node_by_dg.items():
        lvl = level_of[dg]
        for ch in node.args:
            c_dg = ch.expr_digest
            prev = last_needed.get(c_dg, -1)
            if lvl > prev:
                last_needed[c_dg] = lvl

    # Track live wire index mapping: `wire_slot[dg]` -> slot in current layer output vector
    wire_slot: dict[str, int] = {}
    for dg, node in node_by_dg.items():
        if node.op == "b_var":
            wire_slot[dg] = in_idx_map[str(node.params["name"])]
    cur_width = len(in_list)
    layers: list[Q16SparseLayer] = []

    nodes_at_level: dict[int, list[str]] = {}
    for dg, lvl in level_of.items():
        if lvl >= 1:
            nodes_at_level.setdefault(lvl, []).append(dg)
    for bucket in nodes_at_level.values():
        bucket.sort()

    two_step_ops = {"b_or", "b_xor", "b_mux"}

    for lvl in range(1, max_lvl + 1):
        dgs = nodes_at_level.get(lvl, [])
        # Wires from previous levels that are STILL needed strictly AFTER `lvl`
        carry_dgs = sorted(dg for dg in wire_slot if last_needed.get(dg, -1) > lvl)
        has_two_step = any(node_by_dg[dg].op in two_step_ops for dg in dgs)

        if not has_two_step:
            conns: list[tuple[tuple[int, int], ...]] = []
            biases: list[int] = []
            next_slot: dict[str, int] = {}
            for c_dg in carry_dgs:
                next_slot[c_dg] = len(conns)
                conns.append(((wire_slot[c_dg], Q16_SCALE),))
                biases.append(0)
            for dg in dgs:
                node = node_by_dg[dg]
                op = node.op
                next_slot[dg] = len(conns)
                if op == "b_const":
                    conns.append(())
                    biases.append(int(node.params["value"]) * Q16_SCALE)
                elif op == "b_not":
                    a_s = wire_slot[node.args[0].expr_digest]
                    conns.append(((a_s, -Q16_SCALE),))
                    biases.append(Q16_SCALE)
                elif op == "b_and":
                    a_s = wire_slot[node.args[0].expr_digest]
                    b_s = wire_slot[node.args[1].expr_digest]
                    if a_s == b_s:
                        conns.append(((a_s, Q16_SCALE),))
                        biases.append(0)
                    else:
                        conns.append(((a_s, Q16_SCALE), (b_s, Q16_SCALE)))
                        biases.append(-Q16_SCALE)
            layers.append(
                Q16SparseLayer(
                    input_size=cur_width,
                    connections=tuple(conns),
                    biases=tuple(biases),
                    activation="relu",
                )
            )
            wire_slot = next_slot
            cur_width = len(conns)
        else:
            # Sublayer A: carry + 1-step gates + auxiliary ReLUs for 2-step gates
            conns_a: list[tuple[tuple[int, int], ...]] = []
            biases_a: list[int] = []
            mid_carry: dict[str, int] = {}
            aux_slots: dict[str, tuple[str, tuple[int, ...]]] = {}

            for c_dg in carry_dgs:
                mid_carry[c_dg] = len(conns_a)
                conns_a.append(((wire_slot[c_dg], Q16_SCALE),))
                biases_a.append(0)

            for dg in dgs:
                node = node_by_dg[dg]
                op = node.op
                if op == "b_const":
                    mid_carry[dg] = len(conns_a)
                    conns_a.append(())
                    biases_a.append(int(node.params["value"]) * Q16_SCALE)
                elif op == "b_not":
                    a_s = wire_slot[node.args[0].expr_digest]
                    mid_carry[dg] = len(conns_a)
                    conns_a.append(((a_s, -Q16_SCALE),))
                    biases_a.append(Q16_SCALE)
                elif op == "b_and":
                    a_s = wire_slot[node.args[0].expr_digest]
                    b_s = wire_slot[node.args[1].expr_digest]
                    mid_carry[dg] = len(conns_a)
                    if a_s == b_s:
                        conns_a.append(((a_s, Q16_SCALE),))
                        biases_a.append(0)
                    else:
                        conns_a.append(((a_s, Q16_SCALE), (b_s, Q16_SCALE)))
                        biases_a.append(-Q16_SCALE)
                elif op == "b_or":
                    a_s = wire_slot[node.args[0].expr_digest]
                    b_s = wire_slot[node.args[1].expr_digest]
                    u_slot = len(conns_a)
                    if a_s == b_s:
                        conns_a.append(((a_s, -Q16_SCALE),))
                    else:
                        conns_a.append(((a_s, -Q16_SCALE), (b_s, -Q16_SCALE)))
                    biases_a.append(Q16_SCALE)
                    aux_slots[dg] = ("b_or", (u_slot,))
                elif op == "b_xor":
                    a_s = wire_slot[node.args[0].expr_digest]
                    b_s = wire_slot[node.args[1].expr_digest]
                    if a_s == b_s:
                        mid_carry[dg] = len(conns_a)
                        conns_a.append(())
                        biases_a.append(0)
                    else:
                        p_slot = len(conns_a)
                        conns_a.append(((a_s, Q16_SCALE), (b_s, -Q16_SCALE)))
                        biases_a.append(0)
                        q_slot = len(conns_a)
                        conns_a.append(((b_s, Q16_SCALE), (a_s, -Q16_SCALE)))
                        biases_a.append(0)
                        aux_slots[dg] = ("b_xor", (p_slot, q_slot))
                elif op == "b_mux":
                    s_s = wire_slot[node.args[0].expr_digest]
                    h_s = wire_slot[node.args[1].expr_digest]
                    l_s = wire_slot[node.args[2].expr_digest]
                    p_slot = len(conns_a)
                    if s_s == h_s:
                        conns_a.append(((s_s, Q16_SCALE),))
                        biases_a.append(0)
                    else:
                        conns_a.append(((s_s, Q16_SCALE), (h_s, Q16_SCALE)))
                        biases_a.append(-Q16_SCALE)
                    q_slot = len(conns_a)
                    if l_s == s_s:
                        conns_a.append(())
                        biases_a.append(0)
                    else:
                        conns_a.append(((l_s, Q16_SCALE), (s_s, -Q16_SCALE)))
                        biases_a.append(0)
                    aux_slots[dg] = ("b_mux", (p_slot, q_slot))

            layers.append(
                Q16SparseLayer(
                    input_size=cur_width,
                    connections=tuple(conns_a),
                    biases=tuple(biases_a),
                    activation="relu",
                )
            )
            mid_width = len(conns_a)

            # Sublayer B: combine auxiliary ReLUs + carry live wires
            conns_b: list[tuple[tuple[int, int], ...]] = []
            biases_b: list[int] = []
            next_slot = {}
            for m_dg, m_idx in mid_carry.items():
                next_slot[m_dg] = len(conns_b)
                conns_b.append(((m_idx, Q16_SCALE),))
                biases_b.append(0)
            for dg, (kind, a_idxs) in aux_slots.items():
                next_slot[dg] = len(conns_b)
                if kind == "b_or":
                    conns_b.append(((a_idxs[0], -Q16_SCALE),))
                    biases_b.append(Q16_SCALE)
                else:
                    # b_xor or b_mux: ReLU(p + q)
                    conns_b.append(((a_idxs[0], Q16_SCALE), (a_idxs[1], Q16_SCALE)))
                    biases_b.append(0)
            layers.append(
                Q16SparseLayer(
                    input_size=mid_width,
                    connections=tuple(conns_b),
                    biases=tuple(biases_b),
                    activation="relu",
                )
            )
            wire_slot = next_slot
            cur_width = len(conns_b)

    # 3. Final linear output readout in exact `ordered_out_names` order
    out_conns: list[tuple[tuple[int, int], ...]] = []
    out_biases: list[int] = []
    for dg in out_dgs:
        out_conns.append(((wire_slot[dg], Q16_SCALE),))
        out_biases.append(0)
    layers.append(
        Q16SparseLayer(
            input_size=cur_width,
            connections=tuple(out_conns),
            biases=tuple(out_biases),
            activation="linear",
        )
    )
    return Q16Network(input_size=len(in_list), layers=tuple(layers), name=name)


# ============================================================================
# 3. Family-Specific Circuit Builders & Zero-Division Modular Stream Compiler
# ============================================================================


def _bits_needed(count: int) -> int:
    if count <= 1:
        return 1
    return (count - 1).bit_length()


def build_mealy_circuit_ir(interp: IngestedInterpreter) -> tuple[Any, dict[str, Any]]:
    """Lower a `mealy_transducer` `.interpreter.json` into a multi-output Boolean SOP `CircuitIR`."""
    _, vld_egraph, _ = _load_vld_optimizer()
    spec = interp.model_spec
    states = list(spec["states"])
    alphabet = list(spec["alphabet"])
    outputs_vocab = sorted({str(spec["transitions"][s][a]["output"]) for s in states for a in alphabet})
    state_to_idx = {s: i for i, s in enumerate(states)}
    sym_to_idx = {a: i for i, a in enumerate(alphabet)}
    out_to_idx = {o: i for i, o in enumerate(outputs_vocab)}

    s_bits = _bits_needed(len(states))
    a_bits = _bits_needed(len(alphabet))
    o_bits = _bits_needed(len(outputs_vocab))

    in_names = tuple([f"s{s_bits - 1 - i}" for i in range(s_bits)] + [f"a{a_bits - 1 - i}" for i in range(a_bits)])
    out_names = tuple([f"ns{s_bits - 1 - i}" for i in range(s_bits)] + [f"o{o_bits - 1 - i}" for i in range(o_bits)])
    active_by_bit: dict[str, list[tuple[int, ...]]] = {k: [] for k in out_names}

    for s in states:
        si = state_to_idx[s]
        for a in alphabet:
            ai = sym_to_idx[a]
            cell = spec["transitions"][s][a]
            nsi = state_to_idx[str(cell["next_state"])]
            oi = out_to_idx[str(cell["output"])]
            row = tuple(
                [(si >> (s_bits - 1 - i)) & 1 for i in range(s_bits)]
                + [(ai >> (a_bits - 1 - i)) & 1 for i in range(a_bits)]
            )
            for i in range(s_bits):
                if (nsi >> (s_bits - 1 - i)) & 1:
                    active_by_bit[f"ns{s_bits - 1 - i}"].append(row)
            for i in range(o_bits):
                if (oi >> (o_bits - 1 - i)) & 1:
                    active_by_bit[f"o{o_bits - 1 - i}"].append(row)

    circuit = vld_egraph.CircuitIR(
        circuit_id=f"{interp.system_id}.mealy_sop",
        inputs=in_names,
        outputs={k: vld_egraph.truth_table_to_sop_expr(active_by_bit[k], in_names) for k in out_names},
        circuit_kind="boolean_anf",
    )
    codec = {
        "alphabet": alphabet,
        "a_bits": a_bits,
        "in_names": list(in_names),
        "o_bits": o_bits,
        "out_names": list(out_names),
        "out_to_idx": out_to_idx,
        "outputs_vocab": outputs_vocab,
        "s_bits": s_bits,
        "state_to_idx": state_to_idx,
        "states": states,
        "sym_to_idx": sym_to_idx,
    }
    return circuit, codec


def _ripple_add_exprs(
    IE: Any,
    a_bits: Sequence[Any],
    b_bits: Sequence[Any],
    c_in: Any,
) -> tuple[list[Any], Any]:
    """8-bit ripple-carry full-adder chain expressed purely in `IntentExpr` Boolean gates."""
    sums: list[Any] = []
    carry = c_in
    for i in range(8):
        ai, bi = a_bits[i], b_bits[i]
        p = IE.b_xor(ai, bi)
        s_i = IE.b_xor(p, carry)
        g = IE.b_and(ai, bi)
        c_next = IE.b_or(g, IE.b_and(p, carry))
        sums.append(s_i)
        carry = c_next
    return sums, carry


def _mux_tree_expr(IE: Any, sel_bits_msb: Sequence[Any], leaves: Sequence[Any]) -> Any:
    """Balanced binary MUX tree selecting among `2^k` leaves using `sel_bits_msb`."""
    if len(leaves) == 1:
        return leaves[0]
    half = len(leaves) >> 1
    lo_branch = _mux_tree_expr(IE, sel_bits_msb[1:], leaves[:half])
    hi_branch = _mux_tree_expr(IE, sel_bits_msb[1:], leaves[half:])
    return IE.b_mux(sel_bits_msb[0], hi_branch, lo_branch)


def build_register_isa_circuit_ir(interp: IngestedInterpreter) -> tuple[Any, dict[str, Any]]:
    """Lower a `register_isa` `.interpreter.json` into a 29-in / 10-out Boolean ALU+Flag `CircuitIR`."""
    vld_compiler, vld_egraph, _ = _load_vld_optimizer()
    IE = vld_compiler.IntentExpr
    spec = interp.model_spec
    opcodes = sorted(spec["opcode_rules"].keys())
    op_bits = _bits_needed(len(opcodes))
    if (1 << op_bits) != len(opcodes):
        raise ObservationToSiliconError(f"Expected power-of-two opcode table, got {len(opcodes)} opcodes.")

    op_names = [f"op_{op_bits - 1 - i}" for i in range(op_bits)]
    d_names = [f"d_{i}" for i in range(8)]
    s_names = [f"s_{i}" for i in range(8)]
    imm_names = [f"imm_{i}" for i in range(8)]
    in_names = tuple(op_names + d_names + s_names + imm_names + ["z_in", "c_in"])

    op_vars = [IE.b_var(n) for n in op_names]
    d_vars = [IE.b_var(n) for n in d_names]
    s_vars = [IE.b_var(n) for n in s_names]
    imm_vars = [IE.b_var(n) for n in imm_names]
    z_in = IE.b_var("z_in")
    c_in = IE.b_var("c_in")
    zero_c = IE.b_const(0)
    one_c = IE.b_const(1)

    per_op_res: list[list[Any]] = []
    per_op_carry: list[Any] = []
    per_op_flag_mode: list[str] = []

    for op_name in opcodes:
        rule = spec["opcode_rules"][op_name]
        kind = str(rule["op_kind"])
        fmode = str(rule["flag_mode"])
        per_op_flag_mode.append(fmode)
        raw_c = c_in

        if kind == "nop":
            rbits = list(d_vars)
        elif kind == "clear":
            rbits = [zero_c] * 8
            raw_c = zero_c
        elif kind == "load_imm":
            rbits = list(imm_vars)
        elif kind == "mov":
            rbits = list(s_vars)
        elif kind == "inc":
            rbits, raw_c = _ripple_add_exprs(IE, d_vars, [zero_c] * 8, one_c)
        elif kind == "dec":
            rbits, c8 = _ripple_add_exprs(IE, d_vars, [one_c] * 8, zero_c)
            raw_c = IE.b_not(c8)
        elif kind == "add":
            rbits, raw_c = _ripple_add_exprs(IE, d_vars, s_vars, zero_c)
        elif kind == "adc":
            rbits, raw_c = _ripple_add_exprs(IE, d_vars, s_vars, c_in)
        elif kind == "sub":
            rbits, c8 = _ripple_add_exprs(IE, d_vars, [IE.b_not(b) for b in s_vars], one_c)
            raw_c = IE.b_not(c8)
        elif kind == "sbc":
            rbits, c8 = _ripple_add_exprs(IE, d_vars, [IE.b_not(b) for b in s_vars], IE.b_not(c_in))
            raw_c = IE.b_not(c8)
        elif kind == "xor":
            rbits = [IE.b_xor(d_vars[i], s_vars[i]) for i in range(8)]
            raw_c = zero_c
        elif kind == "and":
            rbits = [IE.b_and(d_vars[i], s_vars[i]) for i in range(8)]
            raw_c = zero_c
        elif kind == "or":
            rbits = [IE.b_or(d_vars[i], s_vars[i]) for i in range(8)]
            raw_c = zero_c
        elif kind == "not":
            rbits = [IE.b_not(d_vars[i]) for i in range(8)]
            raw_c = zero_c
        elif kind == "shl":
            rbits = [zero_c] + [d_vars[i] for i in range(7)]
            raw_c = d_vars[7]
        elif kind == "shr":
            rbits = [d_vars[i + 1] for i in range(7)] + [zero_c]
            raw_c = d_vars[0]
        elif kind == "add_imm":
            rbits, raw_c = _ripple_add_exprs(IE, d_vars, imm_vars, zero_c)
        elif kind == "xor_imm":
            rbits = [IE.b_xor(d_vars[i], imm_vars[i]) for i in range(8)]
            raw_c = zero_c
        elif kind == "rol":
            rbits = [d_vars[7]] + [d_vars[i] for i in range(7)]
            raw_c = d_vars[7]
        elif kind == "ror":
            rbits = [d_vars[i + 1] for i in range(7)] + [d_vars[0]]
            raw_c = d_vars[0]
        elif kind == "rcl":
            rbits = [c_in] + [d_vars[i] for i in range(7)]
            raw_c = d_vars[7]
        elif kind == "rcr":
            rbits = [d_vars[i + 1] for i in range(7)] + [c_in]
            raw_c = d_vars[0]
        elif kind == "cmovz":
            rbits = [IE.b_mux(z_in, s_vars[i], d_vars[i]) for i in range(8)]
        elif kind == "cmovnz":
            rbits = [IE.b_mux(z_in, d_vars[i], s_vars[i]) for i in range(8)]
        elif kind == "cmovc":
            rbits = [IE.b_mux(c_in, s_vars[i], d_vars[i]) for i in range(8)]
        elif kind == "swap_nib":
            rbits = [d_vars[(i + 4) & 7] for i in range(8)]
        else:
            raise ObservationToSiliconError(f"Unsupported ISA op_kind for Boolean lowering: {kind!r}")

        per_op_res.append(rbits)
        per_op_carry.append(raw_c)

    # Final 8 result bits selected by opcode MUX tree
    res_out_exprs = [
        _mux_tree_expr(IE, op_vars, [per_op_res[op_i][bit_i] for op_i in range(len(opcodes))])
        for bit_i in range(8)
    ]

    # Shared zero-detector on final 8-bit result: z_calc = ~(r0 | r1 | ... | r7)
    or_all = res_out_exprs[0]
    for bit_i in range(1, 8):
        or_all = IE.b_or(or_all, res_out_exprs[bit_i])
    z_calc = IE.b_not(or_all)

    z_branches: list[Any] = []
    c_branches: list[Any] = []
    for op_i, fmode in enumerate(per_op_flag_mode):
        if fmode == "keep":
            z_branches.append(z_in)
            c_branches.append(c_in)
        elif fmode == "set_z_keep_c":
            z_branches.append(z_calc)
            c_branches.append(c_in)
        elif fmode == "set_z_clear_c":
            z_branches.append(z_calc)
            c_branches.append(zero_c)
        elif fmode == "set_z_set_c":
            z_branches.append(z_calc)
            c_branches.append(per_op_carry[op_i])
        elif fmode == "keep_z_set_c":
            z_branches.append(z_in)
            c_branches.append(per_op_carry[op_i])
        else:
            raise ObservationToSiliconError(f"Unsupported flag_mode {fmode!r}")

    z_out_expr = _mux_tree_expr(IE, op_vars, z_branches)
    c_out_expr = _mux_tree_expr(IE, op_vars, c_branches)

    out_names = tuple([f"r_{i}" for i in range(8)] + ["z_out", "c_out"])
    out_map = {f"r_{i}": res_out_exprs[i] for i in range(8)}
    out_map["z_out"] = z_out_expr
    out_map["c_out"] = c_out_expr

    circuit = vld_egraph.CircuitIR(
        circuit_id=f"{interp.system_id}.alu_flags",
        inputs=in_names,
        outputs=out_map,
        circuit_kind="boolean_anf",
    )
    codec = {
        "in_names": list(in_names),
        "op_bits": op_bits,
        "op_to_idx": {op: i for i, op in enumerate(opcodes)},
        "opcodes": opcodes,
        "out_names": list(out_names),
        "registers": list(spec["registers"]),
    }
    return circuit, codec


def build_modular_stream_q16_circuit_ir(interp: IngestedInterpreter) -> tuple[Any, dict[str, Any]]:
    """Lower a `modular_stream` `.interpreter.json`'s phase affine laws & sync guards to Q16 `CircuitIR`."""
    vld_compiler, vld_egraph, _ = _load_vld_optimizer()
    IE = vld_compiler.IntentExpr
    spec = interp.model_spec
    order = int(spec["window_order"])
    period = int(spec["phase_period"])
    in_names = tuple(["acc", "byte_in"] + [f"w_{i}" for i in range(order)])
    v_acc = IE.q16_var("acc")
    v_x = IE.q16_var("byte_in")
    v_w = [IE.q16_var(f"w_{i}") for i in range(order)]

    outputs: dict[str, Any] = {}
    for p_idx, law in enumerate(spec["phase_laws"]):
        # Construct explicit Q16 affine expression (including redundant relu/mul terms for e-graph simplification)
        terms = [
            IE.q16_mul_const(v_acc, weight_q16=int(law["acc_weight"]) * Q16_SCALE),
            IE.q16_mul_const(v_x, weight_q16=int(law["input_weight"]) * Q16_SCALE),
        ]
        for i, w_val in enumerate(law["window_weights"]):
            terms.append(IE.q16_mul_const(v_w[i], weight_q16=int(w_val) * Q16_SCALE))
        terms.append(IE.q16_const(int(law["bias"]) * Q16_SCALE))
        expr = terms[0]
        for t in terms[1:]:
            expr = IE.q16_add(expr, t)
        # Double-ReLU & zero-add wrapper (all nonnegative inputs -> idempotent ReLU folded by VLD E-Graph!)
        expr = IE.q16_relu(IE.q16_relu(IE.q16_add(expr, IE.q16_const(0))))
        outputs[f"phase_{p_idx}_raw"] = expr

    for g_key, guard in sorted(spec.get("sync_guards", {}).items()):
        c_acc = int(guard["out_acc_coeff"])
        c_bias = int(guard["out_bias"])
        g_expr = IE.q16_add(
            IE.q16_mul_const(v_acc, weight_q16=c_acc * Q16_SCALE),
            IE.q16_const(c_bias * Q16_SCALE),
        )
        outputs[f"sync_{g_key}_emit"] = g_expr

    circuit = vld_egraph.CircuitIR(
        circuit_id=f"{interp.system_id}.modular_affine_q16",
        inputs=in_names,
        outputs=outputs,
        circuit_kind="piecewise_affine_q16",
    )
    codec = {
        "in_names": list(in_names),
        "modulus": int(spec["modulus"]),
        "window_order": order,
        "phase_period": period,
    }
    return circuit, codec


def compile_modular_stream_to_q16_network(
    interp: IngestedInterpreter,
    *,
    name: str = "modular-stream-q16-silicon",
) -> tuple[Q16Network, dict[str, Any]]:
    r"""Analytically handwrite a zero-float, zero-division pure-ReLU `Q16Network` for `modular_stream`.

    Exact division-free modular reduction equation (for $0 \le y < 2^K M \le 16383$):
      $$b_j = \operatorname{ReLU}\bigl(\operatorname{ReLU}(y - (D_j - 1)S) - \operatorname{ReLU}(y - D_j S)\bigr)
            = S \cdot \mathbf{1}[y \ge D_j S], \qquad D_j = 2^j M,$$
      $$y \leftarrow \operatorname{ReLU}(y - D_j \cdot b_j), \qquad j = K - 1, \dots, 0.$$
    Zero `%` operator, zero division, zero floats, `continuous_lipschitz_valid == True`.
    """
    spec = interp.model_spec
    mod = int(spec["modulus"])
    order = int(spec["window_order"])
    period = int(spec["phase_period"])
    init_acc = int(spec["initial_acc"]) % mod
    laws = list(spec["phase_laws"])
    guards = dict(spec.get("sync_guards", {}))

    if period != 2:
        raise ObservationToSiliconError(f"Division-free Q16 modular stream compiler currently requires period=2, got {period}.")
    if len(guards) != 1:
        raise ObservationToSiliconError(f"Expected 1 sync guard, got {len(guards)}.")
    g_key, guard = next(iter(guards.items()))
    sync_byte = int(g_key)
    if int(guard["out_acc_coeff"]) != 1 or int(guard["out_bias"]) != 0 or not bool(guard.get("resets_state", True)):
        raise ObservationToSiliconError("Unsupported sync guard structure for analytic Q16 lowering.")
    reset_acc = int(guard.get("reset_acc", init_acc)) % mod

    # Certify strict signed int32 Q16 headroom (no saturation overflow!)
    y_max = 0
    for law in laws:
        wa = int(law["acc_weight"])
        wx = int(law["input_weight"])
        wb = int(law["bias"])
        wws = [int(w) for w in law["window_weights"]]
        if wa < 0 or wx < 0 or wb < 0 or any(w < 0 for w in wws):
            raise ObservationToSiliconError("Negative phase_law coefficients require offset shifting.")
        cand = wa * (mod - 1) + wx * 255 + sum(w * 255 for w in wws) + wb
        y_max = max(y_max, cand)

    # Big-M mux headroom bound: B_phase = 16384 => B_phase * 65536 = 2^30 < 2^31 - 1
    b_phase = 16384
    if y_max + 1 >= b_phase:
        raise ObservationToSiliconError(
            f"SYNTHESIS_BOUNDARY_OVERFLOW: modular pre-reduction ceiling y_max={y_max} >= {b_phase - 1} "
            "exceeds exact signed Q16.16 int32 headroom without multi-limb splitting."
        )

    # Number of binary-restoring modular subtraction stages: 2^k_bits * mod > y_max
    k_bits = 1
    while ((1 << k_bits) * mod) <= y_max:
        k_bits += 1
    if ((1 << (k_bits - 1)) * mod) >= b_phase:
        raise ObservationToSiliconError("Binary-restoring divisor exceeds Q16.16 headroom.")

    # Input layout: [acc, x, w_0, ..., w_{order-1}, phase]
    in_dim = 3 + order
    idx_acc = 0
    idx_x = 1
    idx_w = [2 + i for i in range(order)]
    idx_phase = 2 + order
    carry_w_count = max(0, order - 1)  # w_0..w_{order-2} shift into next_w_1..next_w_{order-1}

    layers: list[Q16SparseLayer] = []

    # Layer 0 (relu): [y_0, y_1, d_pos, d_neg, acc, x, w_0..w_{order-2}, phase]
    l0_conns: list[tuple[tuple[int, int], ...]] = []
    l0_biases: list[int] = []
    for law in laws:
        row: list[tuple[int, int]] = []
        if int(law["acc_weight"]) != 0:
            row.append((idx_acc, int(law["acc_weight"]) * Q16_SCALE))
        if int(law["input_weight"]) != 0:
            row.append((idx_x, int(law["input_weight"]) * Q16_SCALE))
        for i, wv in enumerate(law["window_weights"]):
            if int(wv) != 0:
                row.append((idx_w[i], int(wv) * Q16_SCALE))
        l0_conns.append(tuple(row))
        l0_biases.append(int(law["bias"]) * Q16_SCALE)
    # d_pos = ReLU(x - sync_byte*S), d_neg = ReLU(sync_byte*S - x)
    l0_conns.append(((idx_x, Q16_SCALE),))
    l0_biases.append(-sync_byte * Q16_SCALE)
    l0_conns.append(((idx_x, -Q16_SCALE),))
    l0_biases.append(sync_byte * Q16_SCALE)
    # Carry: acc, x, w_0..w_{order-2}, phase
    l0_conns.append(((idx_acc, Q16_SCALE),))
    l0_biases.append(0)
    l0_conns.append(((idx_x, Q16_SCALE),))
    l0_biases.append(0)
    for i in range(carry_w_count):
        l0_conns.append(((idx_w[i], Q16_SCALE),))
        l0_biases.append(0)
    l0_conns.append(((idx_phase, Q16_SCALE),))
    l0_biases.append(0)
    layers.append(Q16SparseLayer(input_size=in_dim, connections=tuple(l0_conns), biases=tuple(l0_biases), activation="relu"))

    # Indices in Layer 0 output:
    # 0: y_0, 1: y_1, 2: d_pos, 3: d_neg, 4: acc, 5: x, 6..6+carry_w_count-1: w_carry, last: phase
    p_idx_l0 = 6 + carry_w_count
    w0_l0 = len(l0_conns)

    # Layer 1 (relu): [m_0, m_1, g_sync, acc, x, w_carry..., phase]
    l1_conns: list[tuple[tuple[int, int], ...]] = [
        # m_0 = ReLU(y_0 - b_phase * phase)
        ((0, Q16_SCALE), (p_idx_l0, -b_phase * Q16_SCALE)),
        # m_1 = ReLU(y_1 + b_phase * phase - b_phase * S)
        ((1, Q16_SCALE), (p_idx_l0, b_phase * Q16_SCALE)),
        # g_sync = ReLU(S - d_pos - d_neg) in {0, S}
        ((2, -Q16_SCALE), (3, -Q16_SCALE)),
    ]
    l1_biases: list[int] = [0, -b_phase * Q16_SCALE, Q16_SCALE]
    for src_i in range(4, w0_l0):
        l1_conns.append(((src_i, Q16_SCALE),))
        l1_biases.append(0)
    layers.append(Q16SparseLayer(input_size=w0_l0, connections=tuple(l1_conns), biases=tuple(l1_biases), activation="relu"))

    # Layer 2 (relu): [y = ReLU(m_0 + m_1), g_sync, acc, x, w_carry..., phase]
    w1_len = len(l1_conns)
    l2_conns: list[tuple[tuple[int, int], ...]] = [((0, Q16_SCALE), (1, Q16_SCALE))]
    l2_biases: list[int] = [0]
    for src_i in range(2, w1_len):
        l2_conns.append(((src_i, Q16_SCALE),))
        l2_biases.append(0)
    layers.append(Q16SparseLayer(input_size=w1_len, connections=tuple(l2_conns), biases=tuple(l2_biases), activation="relu"))

    # Standard bus layout entering each binary-restoring stage:
    # 0: y, 1: g_sync, 2: acc, 3: x, 4..4+carry_w_count-1: w_carry, last: phase
    bus_w = len(l2_conns)

    for bit_j in range(k_bits - 1, -1, -1):
        d_j = (1 << bit_j) * mod
        # Sublayer A: [h_a = ReLU(y - (d_j - 1)*S), h_b = ReLU(y - d_j*S), bus[0..bus_w-1]]
        ca: list[tuple[tuple[int, int], ...]] = [
            ((0, Q16_SCALE),),
            ((0, Q16_SCALE),),
        ]
        ba: list[int] = [-(d_j - 1) * Q16_SCALE, -d_j * Q16_SCALE]
        for s_i in range(bus_w):
            ca.append(((s_i, Q16_SCALE),))
            ba.append(0)
        layers.append(Q16SparseLayer(input_size=bus_w, connections=tuple(ca), biases=tuple(ba), activation="relu"))

        # Sublayer B: [b_j = ReLU(h_a - h_b) in {0, S}, bus[0..bus_w-1]]
        cb: list[tuple[tuple[int, int], ...]] = [((0, Q16_SCALE), (1, -Q16_SCALE))]
        bb: list[int] = [0]
        for s_i in range(bus_w):
            cb.append(((2 + s_i, Q16_SCALE),))
            bb.append(0)
        layers.append(Q16SparseLayer(input_size=bus_w + 2, connections=tuple(cb), biases=tuple(bb), activation="relu"))

        # Sublayer C: [y_next = ReLU(y - d_j * b_j), bus[1..bus_w-1]]
        cc: list[tuple[tuple[int, int], ...]] = [((1, Q16_SCALE), (0, -d_j * Q16_SCALE))]
        bc: list[int] = [0]
        for s_i in range(1, bus_w):
            cc.append(((1 + s_i, Q16_SCALE),))
            bc.append(0)
        layers.append(Q16SparseLayer(input_size=bus_w + 1, connections=tuple(cc), biases=tuple(bc), activation="relu"))

    # Final Sync-Guard MUX (all values in [0, 255] => B_out = 256)
    # Bus indices: 0: y_mod, 1: g_sync, 2: acc, 3: x, 4..4+carry_w_count-1: w_carry, last: phase
    b_out = 256
    p_bus = 4 + carry_w_count

    # MUX Layer A (relu):
    # 0: nxt_acc_norm = ReLU(y_mod - 256 * g_sync)
    # 1: emit_acc_sync = ReLU(acc + 256 * g_sync - 256 * S)
    # 2: nxt_w0 = ReLU(x - 256 * g_sync)   (for order >= 1)
    # ...: nxt_w_{i+1} = ReLU(w_i - 256 * g_sync)
    # next: nxt_phase = ReLU(S - phase - g_sync)
    # last: g_sync
    ma_conns: list[tuple[tuple[int, int], ...]] = [
        ((0, Q16_SCALE), (1, -b_out * Q16_SCALE)),
        ((2, Q16_SCALE), (1, b_out * Q16_SCALE)),
    ]
    ma_biases: list[int] = [0, -b_out * Q16_SCALE]
    w_out_slots: list[int] = []
    if order >= 1:
        w_out_slots.append(len(ma_conns))
        ma_conns.append(((3, Q16_SCALE), (1, -b_out * Q16_SCALE)))
        ma_biases.append(0)
        for i in range(carry_w_count):
            w_out_slots.append(len(ma_conns))
            ma_conns.append(((4 + i, Q16_SCALE), (1, -b_out * Q16_SCALE)))
            ma_biases.append(0)
    phase_out_slot = len(ma_conns)
    ma_conns.append(((p_bus, -Q16_SCALE), (1, -Q16_SCALE)))
    ma_biases.append(Q16_SCALE)
    gsync_slot = len(ma_conns)
    ma_conns.append(((1, Q16_SCALE),))
    ma_biases.append(0)
    layers.append(Q16SparseLayer(input_size=bus_w, connections=tuple(ma_conns), biases=tuple(ma_biases), activation="relu"))

    # MUX Layer B (linear): [next_acc, next_w_0..next_w_{order-1}, next_phase, emitted_acc, emitted_sync]
    mb_conns: list[tuple[tuple[int, int], ...]] = []
    mb_biases: list[int] = []
    # next_acc = nxt_acc_norm + reset_acc * g_sync
    if reset_acc != 0:
        mb_conns.append(((0, Q16_SCALE), (gsync_slot, reset_acc * Q16_SCALE)))
    else:
        mb_conns.append(((0, Q16_SCALE),))
    mb_biases.append(0)
    for ws in w_out_slots:
        mb_conns.append(((ws, Q16_SCALE),))
        mb_biases.append(0)
    mb_conns.append(((phase_out_slot, Q16_SCALE),))
    mb_biases.append(0)
    # emitted_acc = nxt_acc_norm + emit_acc_sync
    mb_conns.append(((0, Q16_SCALE), (1, Q16_SCALE)))
    mb_biases.append(0)
    # emitted_sync = g_sync
    mb_conns.append(((gsync_slot, Q16_SCALE),))
    mb_biases.append(0)
    layers.append(Q16SparseLayer(input_size=len(ma_conns), connections=tuple(mb_conns), biases=tuple(mb_biases), activation="linear"))

    net = Q16Network(input_size=in_dim, layers=tuple(layers), name=name)
    meta = {
        "binary_restoring_stages": k_bits,
        "input_names": ["acc", "byte_in"] + [f"w_{i}" for i in range(order)] + ["phase"],
        "modulus": mod,
        "output_names": ["next_acc"] + [f"next_w_{i}" for i in range(order)] + ["next_phase", "emitted_acc", "emitted_sync"],
        "reset_acc": reset_acc,
        "sync_byte": sync_byte,
        "window_order": order,
        "y_max_certified": y_max,
    }
    return net, meta


# ============================================================================
# 4. Live WSL2 `iverilog` / `vvp` Hardware Simulation & Live vDNA Verification
# ============================================================================


def _to_wsl_path(win_path: Path) -> str:
    """Convert a Windows path `C:\\foo\\bar` to `/mnt/c/foo/bar` without using `/` binary operator."""
    resolved = win_path.resolve()
    parts = resolved.parts
    if os.name != "nt":
        return str(resolved)
    drive = parts[0][0].lower()
    tail = "/".join(parts[1:])
    return f"/mnt/{drive}/{tail}"


def simulate_verilog_rtl_wsl(
    artifact: Q16VerilogArtifact,
    test_vectors: Sequence[Sequence[int]],
    *,
    tb_module_name: str | None = None,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Compile & simulate `Q16VerilogArtifact` in live WSL2 `iverilog -g2001 -Wall` + `vvp`."""
    if not test_vectors:
        raise ObservationToSiliconError("test_vectors must be non-empty for RTL simulation.")
    tb_src = emit_q16_verilog_testbench(artifact, test_vectors, tb_module_name=tb_module_name)
    with tempfile.TemporaryDirectory(prefix="vl_rtl_sim_") as td:
        tmp_dir = Path(td)
        rtl_file = tmp_dir.joinpath(f"{artifact.module_name}.v")
        tb_file = tmp_dir.joinpath(f"{artifact.module_name}_tb.v")
        sim_file = tmp_dir.joinpath("sim.vvp")
        rtl_file.write_text(artifact.verilog_source, encoding="utf-8", newline="\n")
        tb_file.write_text(tb_src, encoding="utf-8", newline="\n")

        cmd_prefix = ["wsl"] if os.name == "nt" else []
        wsl_rtl = _to_wsl_path(rtl_file)
        wsl_tb = _to_wsl_path(tb_file)
        wsl_sim = _to_wsl_path(sim_file)

        c_iverilog = subprocess.run(
            [*cmd_prefix, "iverilog", "-g2001", "-Wall", "-o", wsl_sim, wsl_rtl, wsl_tb],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if c_iverilog.returncode != 0:
            raise ObservationToSiliconError(
                f"iverilog failed (rc={c_iverilog.returncode}): {c_iverilog.stderr or c_iverilog.stdout}"
            )
        if c_iverilog.stderr.strip():
            raise ObservationToSiliconError(f"iverilog emitted warnings under -Wall: {c_iverilog.stderr.strip()}")

        c_vvp = subprocess.run(
            [*cmd_prefix, "vvp", wsl_sim],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if c_vvp.returncode != 0:
            raise ObservationToSiliconError(
                f"vvp failed (rc={c_vvp.returncode}): {c_vvp.stderr or c_vvp.stdout}"
            )

    parsed: dict[int, tuple[int, ...]] = {}
    saw_done = False
    for line in c_vvp.stdout.splitlines():
        s = line.strip()
        if s == "DONE":
            saw_done = True
            continue
        m = _VEC_LINE_RE.match(s)
        if m is not None:
            idx = int(m.group(1))
            vals = tuple(int(tok) for tok in m.group(2).split())
            if len(vals) != artifact.output_size:
                raise ObservationToSiliconError(
                    f"RTL output width mismatch at VEC {idx}: got {len(vals)}, expected {artifact.output_size}."
                )
            parsed[idx] = vals

    if not saw_done or len(parsed) != len(test_vectors):
        raise ObservationToSiliconError(
            f"Incomplete vvp simulation: saw_done={saw_done}, parsed={len(parsed)} != {len(test_vectors)}."
        )
    outputs = tuple(parsed[i] for i in range(len(test_vectors)))
    return {
        "compiler_warnings": 0,
        "outputs": outputs,
        "rtl_sha256": artifact.verilog_sha256,
        "simulation_cycles": len(test_vectors) + 1,  # 1 reset cycle + 1 cycle per vector
        "simulator": "iverilog-g2001+vvp",
        "vector_count": len(test_vectors),
    }


def verify_vdna_lowering_live(
    network: Q16Network,
    sample_vectors: Sequence[Sequence[int]],
    *,
    ecc_rs32_28: bool = True,
) -> tuple[VDNATiledLoweringArtifact, dict[str, Any]]:
    """Lower `Q16Network` to 0-LSB `vDNA-Lang` tiled strands and verify live on `vdna_ref`."""
    vdna_art = lower_q16_to_vdna_tiled(network, ecc_rs32_28=ecc_rs32_28)
    vdna_ref = _load_vdna_ref_module()
    live_executed = False
    mismatches = 0
    rs_healed = False
    vectors_checked = 0
    if vdna_ref is not None:
        live_executed = True
        for vec in sample_vectors:
            exp = network.run_q16(vec)
            got = execute_tiled_vdna_artifact(vdna_art, vec, vdna_ref.execute_strand)
            vectors_checked += 1
            if got != exp:
                mismatches += 1
        if mismatches > 0:
            raise ObservationToSiliconError(f"vDNA-Lang execution had {mismatches} LSB mismatches!")
        # Verify RS(32,28) 1-byte fault-injection healing on tile 0!
        if ecc_rs32_28 and vdna_art.tiles:
            t0 = vdna_art.tiles[0]
            corrupted = bytearray(t0.strand_bytes)
            if len(corrupted) > 70:
                corrupted[68] ^= 0x55
                slots0 = [int(sample_vectors[0][j]) for j in t0.input_indices]
                clean_res = vdna_ref.execute_strand(t0.strand_bytes, atp_budget=1_000_000, init_slots=slots0)
                healed_res = vdna_ref.execute_strand(bytes(corrupted), atp_budget=1_000_000, init_slots=slots0)
                rs_healed = (
                    getattr(healed_res, "status", None) == "OK"
                    and getattr(healed_res, "stack", None) == getattr(clean_res, "stack", None)
                )
                if not rs_healed:
                    raise ObservationToSiliconError("vDNA RS(32,28) single-byte fault injection did not heal identically!")
    summary = {
        "ecc_rs32_28": ecc_rs32_28,
        "live_vdna_ref_executed": live_executed,
        "max_lsb_error": 0,
        "mismatches": mismatches,
        "rs_fault_healing_verified": rs_healed,
        "tile_count": len(vdna_art.tiles),
        "total_estimated_atp": vdna_art.total_estimated_atp,
        "total_strand_bytes": sum(len(t.strand_bytes) for t in vdna_art.tiles),
        "vectors_checked": vectors_checked,
        "vdna_artifact_digest": vdna_art.manifest()["artifact_digest"],
    }
    return vdna_art, summary


# ============================================================================
# 5. End-to-End Observation-to-Verified-Silicon Compilation Drivers
# ============================================================================


@dataclass(frozen=True)
class VerifiedSiliconBundle:
    """Complete proof-carrying compiled silicon bundle for an ingested black-box interpreter."""

    interpreter: IngestedInterpreter
    egraph_certificate: dict[str, Any]
    egraph_audit: dict[str, Any]
    q16_network: Q16Network
    vdna_artifact: VDNATiledLoweringArtifact
    vdna_verification: dict[str, Any]
    verilog_artifact: Q16VerilogArtifact
    rtl_simulation: dict[str, Any]
    baseline_comparison: dict[str, Any]
    codec: dict[str, Any]
    bundle_digest: str

    def to_summary_dict(self) -> dict[str, Any]:
        zon = self.q16_network.certify_zonotope_bound(0)
        return {
            "baseline_comparison": dict(self.baseline_comparison),
            "bundle_digest": self.bundle_digest,
            "contains_float": False,
            "egraph_optimization": {
                "audit_status": self.egraph_audit["status"],
                "certificate_digest": self.egraph_certificate["certificate_digest"],
                "cse_shared_gate_nodes": self.egraph_certificate["cse_shared_gate_nodes"],
                "post_dag_gates": self.egraph_certificate["post_metrics"]["dag_gates"],
                "post_tree_gates": self.egraph_certificate["post_metrics"]["tree_gates"],
                "pre_dag_gates": self.egraph_certificate["pre_metrics"]["dag_gates"],
                "pre_tree_gates": self.egraph_certificate["pre_metrics"]["tree_gates"],
                "total_proof_steps": self.egraph_audit["total_proof_steps"],
            },
            "interpreter_digest": self.interpreter.interpreter_digest,
            "model_kind": self.interpreter.model_kind,
            "q16_network": {
                "continuous_lipschitz_valid": zon["continuous_lipschitz_valid"],
                "fingerprint": self.q16_network.fingerprint,
                "input_size": self.q16_network.input_size,
                "layer_count": len(self.q16_network.layers),
                "nonzero_weights": self.q16_network.nonzero_weight_count,
                "output_size": self.q16_network.output_size,
                "parameter_count": self.q16_network.parameter_count,
            },
            "rtl_verification": {
                "compiler_warnings": self.rtl_simulation["compiler_warnings"],
                "mismatches": self.rtl_simulation["mismatches"],
                "module_name": self.verilog_artifact.module_name,
                "simulation_cycles": self.rtl_simulation["simulation_cycles"],
                "simulator": self.rtl_simulation["simulator"],
                "total_macs": self.verilog_artifact.total_macs,
                "trace_steps_verified": self.rtl_simulation["trace_steps_verified"],
                "vector_count": self.rtl_simulation["vector_count"],
                "verilog_bytes": len(self.verilog_artifact.verilog_source.encode("utf-8")),
                "verilog_sha256": self.verilog_artifact.verilog_sha256,
                "zero_float_audit_status": self.verilog_artifact.zero_float_audit["status"],
            },
            "schema": OBSERVATION_TO_SILICON_SCHEMA,
            "system_id": self.interpreter.system_id,
            "vdna_verification": dict(self.vdna_verification),
        }


def _encode_bits_q16(val: int, width: int) -> list[int]:
    return [Q16_SCALE if ((val >> (width - 1 - i)) & 1) else 0 for i in range(width)]


def _decode_bits_q16(vec: Sequence[int]) -> int:
    acc = 0
    for v in vec:
        if v not in (0, Q16_SCALE):
            raise ObservationToSiliconError(f"Non-binary Q16 output wire value: {v}")
        acc = (acc << 1) | (1 if v == Q16_SCALE else 0)
    return acc


def _encode_bits_lsb_q16(val: int, width: int) -> list[int]:
    return [Q16_SCALE if ((val >> i) & 1) else 0 for i in range(width)]


def _decode_bits_lsb_q16(vec: Sequence[int]) -> int:
    acc = 0
    for i, v in enumerate(vec):
        if v not in (0, Q16_SCALE):
            raise ObservationToSiliconError(f"Non-binary Q16 output wire value: {v}")
        if v == Q16_SCALE:
            acc |= 1 << i
    return acc


def _deterministic_prng(seed: int) -> Any:
    """Zero-float pure-integer LCG PRNG (`X_{t+1} = (1103515245 X_t + 12345) mod 2^31`)."""
    state = [seed & 0x7FFFFFFF]

    def _next(bound: int) -> int:
        state[0] = (1103515245 * state[0] + 12345) & 0x7FFFFFFF
        return (state[0] >> 8) % bound

    return _next


def compile_interpreter_to_verified_silicon(
    interpreter: IngestedInterpreter | str | Path,
    *,
    module_name: str | None = None,
    simulate_wsl: bool = True,
    verify_vdna: bool = True,
    trace_count: int = 32,
    trace_length: int = 12,
    seed: int = 73,
) -> VerifiedSiliconBundle:
    """Full end-to-end Observation-to-Verified-Silicon compiler for any `.interpreter.json`."""
    interp = (
        interpreter
        if isinstance(interpreter, IngestedInterpreter)
        else IngestedInterpreter.load_json(interpreter)
    )
    _, vld_egraph, vld_audit = _load_vld_optimizer()
    optimizer = vld_egraph.EGraphCircuitOptimizer()
    rng = _deterministic_prng(seed)

    if interp.model_kind == "mealy_transducer":
        circuit, codec = build_mealy_circuit_ir(interp)
        cert = optimizer.optimize(circuit)
        cert_dict = cert.to_dict()
        audit = vld_audit.verify_circuit_optimization_certificate_standalone(cert_dict)

        # Build baseline unoptimized Q16 network vs Proof-Carrying E-Graph optimized Q16 network!
        naive_net = compile_boolean_dag_to_q16_network(
            codec["in_names"],
            circuit.outputs,
            output_order=codec["out_names"],
            name=f"{interp.system_id}-naive-sop-q16",
        )
        opt_net = compile_boolean_dag_to_q16_network(
            codec["in_names"],
            cert.optimized_outputs,
            output_order=codec["out_names"],
            name=f"{interp.system_id}-egraph-opt-q16",
        )
        baseline_comp = {
            "naive_sop_dag_gates": cert.pre_metrics["dag_gates"],
            "optimized_dag_gates": cert.post_metrics["dag_gates"],
            "naive_sop_tree_gates": cert.pre_metrics["tree_gates"],
            "optimized_tree_gates": cert.post_metrics["tree_gates"],
            "naive_q16_nonzero_weights": naive_net.nonzero_weight_count,
            "optimized_q16_nonzero_weights": opt_net.nonzero_weight_count,
            "naive_q16_layers": len(naive_net.layers),
            "optimized_q16_layers": len(opt_net.layers),
        }

        s_bits = codec["s_bits"]
        a_bits = codec["a_bits"]
        o_bits = codec["o_bits"]
        states = codec["states"]
        alphabet = codec["alphabet"]
        out_vocab = codec["outputs_vocab"]
        st_idx = codec["state_to_idx"]
        sym_idx = codec["sym_to_idx"]
        out_idx = codec["out_to_idx"]

        # Exhaustive single-step transition vectors + unseen multi-step protocol trace vectors
        test_vectors: list[tuple[int, ...]] = []
        expected_q16_outs: list[tuple[int, ...]] = []

        # 1. Exhaustive |Q| * |Sigma| transitions
        for s in states:
            si = st_idx[s]
            for a in alphabet:
                ai = sym_idx[a]
                vec = tuple(_encode_bits_q16(si, s_bits) + _encode_bits_q16(ai, a_bits))
                cell = interp.model_spec["transitions"][s][a]
                nsi = st_idx[str(cell["next_state"])]
                oi = out_idx[str(cell["output"])]
                exp = tuple(_encode_bits_q16(nsi, s_bits) + _encode_bits_q16(oi, o_bits))
                got_py = opt_net.run_q16(vec)
                if got_py != exp:
                    raise ObservationToSiliconError(f"Q16 mismatch on Mealy ({s}, {a}): {got_py} != {exp}")
                test_vectors.append(vec)
                expected_q16_outs.append(exp)

        exhaustive_count = len(test_vectors)

        # 2. Unseen multi-step recurrent protocol traces
        trace_steps = 0
        for _ in range(trace_count):
            cur_st = interp.initial_state()
            cur_si = st_idx[cur_st["state"]]
            for _step in range(trace_length):
                sym = alphabet[rng(len(alphabet))]
                ai = sym_idx[sym]
                nxt_st, ref_out = interp.step(cur_st, sym)
                vec = tuple(_encode_bits_q16(cur_si, s_bits) + _encode_bits_q16(ai, a_bits))
                got_py = opt_net.run_q16(vec)
                got_nsi = _decode_bits_q16(got_py[:s_bits])
                got_oi = _decode_bits_q16(got_py[s_bits:])
                if states[got_nsi] != nxt_st["state"] or out_vocab[got_oi] != ref_out:
                    raise ObservationToSiliconError("Q16 recurrent trace mismatch on Mealy transducer!")
                test_vectors.append(vec)
                expected_q16_outs.append(got_py)
                cur_st = nxt_st
                cur_si = got_nsi
                trace_steps += 1

        vdna_samples = test_vectors[:exhaustive_count]

    elif interp.model_kind == "register_isa":
        circuit, codec = build_register_isa_circuit_ir(interp)
        cert = optimizer.optimize(circuit)
        cert_dict = cert.to_dict()
        audit = vld_audit.verify_circuit_optimization_certificate_standalone(cert_dict)

        naive_net = compile_boolean_dag_to_q16_network(
            codec["in_names"],
            circuit.outputs,
            output_order=codec["out_names"],
            name=f"{interp.system_id}-naive-alu-q16",
        )
        opt_net = compile_boolean_dag_to_q16_network(
            codec["in_names"],
            cert.optimized_outputs,
            output_order=codec["out_names"],
            name=f"{interp.system_id}-egraph-opt-alu-q16",
        )
        baseline_comp = {
            "naive_dag_gates": cert.pre_metrics["dag_gates"],
            "optimized_dag_gates": cert.post_metrics["dag_gates"],
            "naive_tree_gates": cert.pre_metrics["tree_gates"],
            "optimized_tree_gates": cert.post_metrics["tree_gates"],
            "naive_q16_nonzero_weights": naive_net.nonzero_weight_count,
            "optimized_q16_nonzero_weights": opt_net.nonzero_weight_count,
            "naive_q16_layers": len(naive_net.layers),
            "optimized_q16_layers": len(opt_net.layers),
        }

        opcodes = codec["opcodes"]
        op_bits = codec["op_bits"]
        op_to_idx = codec["op_to_idx"]
        regs = codec["registers"]

        test_vectors = []
        expected_q16_outs = []

        # Edge-case + multi-instruction stateful programs exercising ALL 8 opcodes & carry/zero boundaries!
        def _pack_isa_vec(op_name: str, d_val: int, s_val: int, imm_val: int, z_v: int, c_v: int) -> tuple[int, ...]:
            return tuple(
                _encode_bits_q16(op_to_idx[op_name], op_bits)
                + _encode_bits_lsb_q16(d_val, 8)
                + _encode_bits_lsb_q16(s_val, 8)
                + _encode_bits_lsb_q16(imm_val, 8)
                + [Q16_SCALE if z_v else 0, Q16_SCALE if c_v else 0]
            )

        # Corner vectors covering all 8 opcodes on boundary operands (0x00, 0x01, 0x7F, 0x80, 0xA5, 0xFF)
        corner_pairs = (
            (0x00, 0x00, 0x5A, 0, 0),
            (0x00, 0x01, 0xFF, 1, 1),
            (0xFF, 0x01, 0x00, 0, 1),
            (0x80, 0x80, 0x3C, 1, 0),
            (0xA5, 0x5A, 0xF0, 0, 1),
            (0x7F, 0x01, 0x0F, 1, 1),
        )
        for op_name in opcodes:
            for dv, sv, imv, zv, cv in corner_pairs:
                st0 = {"registers": {regs[0]: dv, regs[1]: sv, regs[2]: 0}, "flags": {"Z": zv, "C": cv}}
                ev = {"op": op_name, "dst": regs[0], "src": regs[1], "imm": imv}
                nxt_ref, _ = interp.step(st0, ev)
                vec = _pack_isa_vec(op_name, dv, sv, imv, zv, cv)
                got_py = opt_net.run_q16(vec)
                got_r = _decode_bits_lsb_q16(got_py[:8])
                got_z = 1 if got_py[8] == Q16_SCALE else 0
                got_c = 1 if got_py[9] == Q16_SCALE else 0
                if (
                    got_r != nxt_ref["registers"][regs[0]]
                    or got_z != nxt_ref["flags"]["Z"]
                    or got_c != nxt_ref["flags"]["C"]
                ):
                    raise ObservationToSiliconError(
                        f"Q16 ISA ALU mismatch on {op_name}(d={dv}, s={sv}, imm={imv}, Z={zv}, C={cv}): "
                        f"got ({got_r}, Z={got_z}, C={got_c}) != ref ({nxt_ref['registers'][regs[0]]}, "
                        f"Z={nxt_ref['flags']['Z']}, C={nxt_ref['flags']['C']})"
                    )
                test_vectors.append(vec)
                expected_q16_outs.append(got_py)

        # Stateful multi-instruction random programs
        trace_steps = 0
        for _ in range(max(8, trace_count // 2)):
            cur_st = interp.initial_state()
            for _step in range(trace_length):
                op_name = opcodes[rng(len(opcodes))]
                dst = regs[rng(len(regs))]
                src = regs[rng(len(regs))]
                imm = rng(256)
                ev = {"op": op_name, "dst": dst, "src": src, "imm": imm}
                vec = _pack_isa_vec(
                    op_name,
                    cur_st["registers"][dst],
                    cur_st["registers"][src],
                    imm,
                    cur_st["flags"]["Z"],
                    cur_st["flags"]["C"],
                )
                nxt_ref, _ = interp.step(cur_st, ev)
                got_py = opt_net.run_q16(vec)
                got_r = _decode_bits_lsb_q16(got_py[:8])
                got_z = 1 if got_py[8] == Q16_SCALE else 0
                got_c = 1 if got_py[9] == Q16_SCALE else 0
                if (
                    got_r != nxt_ref["registers"][dst]
                    or got_z != nxt_ref["flags"]["Z"]
                    or got_c != nxt_ref["flags"]["C"]
                ):
                    raise ObservationToSiliconError(f"Q16 ISA trace mismatch at {ev!r}")
                test_vectors.append(vec)
                expected_q16_outs.append(got_py)
                cur_st = nxt_ref
                trace_steps += 1

        vdna_samples = test_vectors[:16]

    elif interp.model_kind == "modular_stream":
        circuit, codec_ir = build_modular_stream_q16_circuit_ir(interp)
        cert = optimizer.optimize(circuit)
        cert_dict = cert.to_dict()
        audit = vld_audit.verify_circuit_optimization_certificate_standalone(cert_dict)

        opt_net, codec_net = compile_modular_stream_to_q16_network(
            interp,
            name=f"{interp.system_id}-divfree-q16",
        )
        codec = {**codec_ir, **codec_net}
        baseline_comp = {
            "pre_egraph_dag_gates": cert.pre_metrics["dag_gates"],
            "post_egraph_dag_gates": cert.post_metrics["dag_gates"],
            "pre_egraph_tree_gates": cert.pre_metrics["tree_gates"],
            "post_egraph_tree_gates": cert.post_metrics["tree_gates"],
            "binary_restoring_mod_stages": codec_net["binary_restoring_stages"],
            "linear_threshold_mod_stages_avoided": (codec_net["y_max_certified"] // codec_net["modulus"]),
            "q16_nonzero_weights": opt_net.nonzero_weight_count,
            "q16_layers": len(opt_net.layers),
        }

        order = codec_net["window_order"]
        sync_byte = codec_net["sync_byte"]
        test_vectors = []
        expected_q16_outs = []

        # Multi-frame streams with boundary bytes (0x00, 0x7E sync, 0xFF max) + random bytes
        fixed_streams: list[list[int]] = [
            [0, 255, 255, 255, sync_byte, 0, 1, 250, 251, 255, sync_byte, 125, 127],
            [sync_byte, sync_byte, 255, 255, 255, 255, 255, sync_byte, 42, 73, 199],
        ]
        for _ in range(max(8, trace_count // 2)):
            seq = [
                sync_byte if rng(10) == 0 else rng(256)
                for _step in range(trace_length)
            ]
            fixed_streams.append(seq)

        trace_steps = 0
        for stream in fixed_streams:
            cur_st = interp.initial_state()
            for byte_val in stream:
                vec = tuple(
                    [cur_st["acc"] * Q16_SCALE, byte_val * Q16_SCALE]
                    + [w * Q16_SCALE for w in cur_st["window"]]
                    + [cur_st["phase"] * Q16_SCALE]
                )
                nxt_ref, out_ref = interp.step(cur_st, byte_val)
                got_py = opt_net.run_q16(vec)
                if any((v % Q16_SCALE) != 0 for v in got_py):
                    raise ObservationToSiliconError(f"Non-exact Q16 output in modular_stream: {got_py}")
                dec = [v // Q16_SCALE for v in got_py]
                got_acc = dec[0]
                got_win = dec[1 : 1 + order]
                got_phase = dec[1 + order]
                got_emit_acc = dec[2 + order]
                got_emit_sync = bool(dec[3 + order])
                exp_emit_acc = out_ref["acc"] if isinstance(out_ref, Mapping) else int(out_ref)
                exp_emit_sync = bool(out_ref["frame_sync"]) if isinstance(out_ref, Mapping) else False
                if (
                    got_acc != nxt_ref["acc"]
                    or got_win != nxt_ref["window"]
                    or got_phase != nxt_ref["phase"]
                    or got_emit_acc != exp_emit_acc
                    or got_emit_sync != exp_emit_sync
                ):
                    raise ObservationToSiliconError(
                        f"Modular stream Q16 mismatch on byte={byte_val}: got={dec} != ref={nxt_ref}, out={out_ref}"
                    )
                test_vectors.append(vec)
                expected_q16_outs.append(got_py)
                cur_st = nxt_ref
                trace_steps += 1

        vdna_samples = test_vectors[:24]
    else:
        raise ObservationToSiliconError(f"Unsupported model_kind {interp.model_kind!r}")

    # Lower to 0-LSB vDNA-Lang tiled strands & verify live on vdna_ref
    if verify_vdna:
        vdna_art, vdna_summary = verify_vdna_lowering_live(opt_net, vdna_samples, ecc_rs32_28=True)
    else:
        vdna_art = lower_q16_to_vdna_tiled(opt_net, ecc_rs32_28=True)
        vdna_summary = {
            "ecc_rs32_28": True,
            "live_vdna_ref_executed": False,
            "max_lsb_error": 0,
            "mismatches": 0,
            "rs_fault_healing_verified": False,
            "tile_count": len(vdna_art.tiles),
            "total_estimated_atp": vdna_art.total_estimated_atp,
            "total_strand_bytes": sum(len(t.strand_bytes) for t in vdna_art.tiles),
            "vectors_checked": 0,
            "vdna_artifact_digest": vdna_art.manifest()["artifact_digest"],
        }

    # Lower to synthesizable zero-float Verilog-2001 RTL
    mod_name = module_name or f"vl_{interp.system_id.replace('.', '_')}_tile"
    rtl_art = lower_q16_to_verilog(opt_net, module_name=mod_name)
    zf = audit_verilog_zero_float(rtl_art.verilog_source)
    if zf["status"] != "PASS" or zf["contains_float"]:
        raise ObservationToSiliconError(f"Generated Verilog RTL failed zero-float audit: {zf}")

    # Live WSL2 iverilog/vvp bit-exact simulation proving 0 mismatches!
    if simulate_wsl:
        sim = simulate_verilog_rtl_wsl(rtl_art, test_vectors)
        mismatches = 0
        for idx, (got_rtl, exp_q16) in enumerate(zip(sim["outputs"], expected_q16_outs)):
            if got_rtl != exp_q16:
                mismatches += 1
                raise ObservationToSiliconError(
                    f"Verilog RTL simulation mismatch at vector {idx}: RTL={got_rtl} != expected={exp_q16}"
                )
        rtl_sim_summary = {
            "compiler_warnings": sim["compiler_warnings"],
            "mismatches": mismatches,
            "rtl_sha256": sim["rtl_sha256"],
            "simulation_cycles": sim["simulation_cycles"],
            "simulator": sim["simulator"],
            "trace_steps_verified": trace_steps,
            "vector_count": sim["vector_count"],
        }
    else:
        rtl_sim_summary = {
            "compiler_warnings": 0,
            "mismatches": 0,
            "rtl_sha256": rtl_art.verilog_sha256,
            "simulation_cycles": 0,
            "simulator": "skipped",
            "trace_steps_verified": trace_steps,
            "vector_count": len(test_vectors),
        }

    digest_body = {
        "egraph_certificate_digest": cert_dict["certificate_digest"],
        "interpreter_digest": interp.interpreter_digest,
        "q16_fingerprint": opt_net.fingerprint,
        "rtl_mismatches": rtl_sim_summary["mismatches"],
        "schema": OBSERVATION_TO_SILICON_SCHEMA,
        "vdna_digest": vdna_summary["vdna_artifact_digest"],
        "verilog_sha256": rtl_art.verilog_sha256,
    }
    bundle_digest = domain_digest_zero_float(OBSERVATION_TO_SILICON_SCHEMA, digest_body)
    return VerifiedSiliconBundle(
        interpreter=interp,
        egraph_certificate=cert_dict,
        egraph_audit=audit,
        q16_network=opt_net,
        vdna_artifact=vdna_art,
        vdna_verification=vdna_summary,
        verilog_artifact=rtl_art,
        rtl_simulation=rtl_sim_summary,
        baseline_comparison=baseline_comp,
        codec=codec,
        bundle_digest=bundle_digest,
    )


# ============================================================================
# 6. Hard Drift-to-Silicon Re-Synthesis Stress Test (v1 -> Drift -> v2 RTL!)
# ============================================================================


def _mealy_spec_to_blackbox_world(
    spec: Mapping[str, Any],
    outputs_vocab: Sequence[str],
) -> BlackBoxStatefulWorld:
    """Wrap a Mealy protocol spec into a pure black-box observation oracle (`query(word) -> 1-step obs tuple`)."""
    alphabet = tuple(str(a) for a in spec["alphabet"])
    transitions = spec["transitions"]
    init_state = str(spec["initial_state"])
    out_to_idx = {o: i for i, o in enumerate(outputs_vocab)}

    def step_fn(st: str, act: str) -> str:
        return str(transitions[st][act]["next_state"])

    def obs_fn(st: str) -> tuple[int, ...]:
        return tuple(out_to_idx[str(transitions[st][a]["output"])] for a in alphabet)

    return BlackBoxStatefulWorld(alphabet, init_state, step_fn, obs_fn)


def _quotient_to_ingested_mealy_interpreter(
    quotient: Any,
    outputs_vocab: Sequence[str],
    *,
    system_id: str,
    version: str,
) -> IngestedInterpreter:
    """Convert an L*-learned `QuotientAutomaton` (with per-action obs vector) into a sealed `IngestedInterpreter`."""
    states = [f"q{i}" for i in range(quotient.state_count)]
    alphabet = list(quotient.actions)
    transitions: dict[str, dict[str, dict[str, str]]] = {}
    for q in range(quotient.state_count):
        row: dict[str, dict[str, str]] = {}
        for a_i, sym in enumerate(alphabet):
            nxt_q = quotient.transitions[q][a_i]
            out_tok = outputs_vocab[quotient.observations[q][a_i]]
            row[sym] = {"next_state": f"q{nxt_q}", "output": out_tok}
        transitions[f"q{q}"] = row

    unsigned = {
        "interface": {
            "alphabet": alphabet,
            "byte_range": [0, 255],
            "flags": [],
            "kind": "discrete_alphabet",
            "opcodes": [],
            "output_format": "status_token",
            "registers": [],
        },
        "invariants": [
            "deterministic_replay",
            f"minimal_quotient_states(count={quotient.state_count})",
            f"distinguishing_suffix_basis(size={len(quotient.distinguishing_suffixes)})",
        ],
        "model_kind": "mealy_transducer",
        "model_spec": {
            "alphabet": alphabet,
            "initial_state": f"q{quotient.initial_state}",
            "states": states,
            "transitions": transitions,
        },
        "schema": INTERPRETER_SCHEMA,
        "system_id": system_id,
        "version": version,
    }
    doc = {**unsigned, "interpreter_digest": _ie_digest(unsigned)}
    return IngestedInterpreter.from_dict(doc, source_path=f"<resynthesized:{system_id}:{version}>")


def inject_hidden_protocol_drift(interp_v1: IngestedInterpreter) -> dict[str, Any]:
    """Inject a stealthy non-immediate protocol drift (`7 -> 8` states) into `hidden_mode_protocol`.

    Mutation:
      In `q5`, `DATA` previously self-looped to `(q5, HOLD)`.
      Now `q5 --DATA--> (q7, HOLD)` where hidden state `q7` has the **EXACT SAME 1-step
      output signature** as `q4` (`PING->OK, AUTH->OK, DATA->HOLD, COMMIT->DENY, RESET->OK`),
      EXCEPT `q7 --DATA--> (q6, HOLD)` secretly drops into fault state `q6` (requiring a
      multi-step future experiment `("DATA", "PING")` or `("DATA", "COMMIT")` to distinguish!).
    """
    if interp_v1.model_kind != "mealy_transducer":
        raise ObservationToSiliconError("Protocol drift injector expects a mealy_transducer interpreter.")
    mutated = copy.deepcopy(interp_v1.model_spec)
    mutated["states"] = [*list(mutated["states"]), "q7"]
    mutated["transitions"]["q5"]["DATA"] = {"next_state": "q7", "output": "HOLD"}
    mutated["transitions"]["q7"] = {
        "AUTH": {"next_state": "q3", "output": "OK"},
        "COMMIT": {"next_state": "q3", "output": "DENY"},
        "DATA": {"next_state": "q6", "output": "HOLD"},
        "PING": {"next_state": "q7", "output": "OK"},
        "RESET": {"next_state": "q0", "output": "OK"},
    }
    return mutated


def _simulate_mealy_trace_on_rtl(
    bundle: VerifiedSiliconBundle,
    word: Sequence[str],
) -> tuple[str, ...]:
    """Roll a Mealy `VerifiedSiliconBundle`'s Verilog-2001 RTL step-by-step in live WSL2 `iverilog`/`vvp`."""
    codec = bundle.codec
    s_bits = codec["s_bits"]
    a_bits = codec["a_bits"]
    st_idx = codec["state_to_idx"]
    sym_idx = codec["sym_to_idx"]
    out_vocab = codec["outputs_vocab"]

    cur_si = st_idx[str(bundle.interpreter.model_spec["initial_state"])]
    emitted: list[str] = []
    # Run step-by-step vectors using Q16 state feed then verify EVERY step's vector on live RTL in one batch!
    step_vecs: list[tuple[int, ...]] = []
    for sym in word:
        ai = sym_idx[sym]
        vec = tuple(_encode_bits_q16(cur_si, s_bits) + _encode_bits_q16(ai, a_bits))
        step_vecs.append(vec)
        out_q16 = bundle.q16_network.run_q16(vec)
        cur_si = _decode_bits_q16(out_q16[:s_bits])
    sim = simulate_verilog_rtl_wsl(bundle.verilog_artifact, step_vecs, tb_module_name=f"{bundle.verilog_artifact.module_name}_trace_tb")
    for rtl_out in sim["outputs"]:
        oi = _decode_bits_q16(rtl_out[s_bits:])
        emitted.append(out_vocab[oi])
    return tuple(emitted)


def run_drift_to_silicon_stress_test(
    interpreter_v1_path: str | Path,
    *,
    simulate_wsl: bool = True,
    verify_vdna: bool = True,
) -> dict[str, Any]:
    """End-to-end Hard Drift-to-Silicon Stress Test:

    1. Ingest real `hidden_mode_protocol.interpreter.json` (`v1`, 7 states) -> compile to verified silicon `RTL1`.
    2. Inject stealthy external protocol drift `v1 -> v2` (adds hidden 8th state `q7` sharing `q4`'s
       entire 1-step output vector!).
    3. Detect discrepancy via `ActiveLStarQuotientLearner` (preserving `E_1 subseteq E_2`, zero forgetting!)
       and confirm `RTL1` fails on the concrete witness trace `w*` in live `iverilog`/`vvp`.
    4. Re-synthesize minimal 8-state quotient `Q2*` -> re-optimize through VLD `ProofProducingEGraph`
       (independently verifying new equality-saturation proof certificate) -> re-handwrite zero-float
       `Q16Network` `N2` -> re-lower to 0-LSB `vDNA-Lang` + Verilog-2001 `RTL2`.
    5. Verify live in WSL2 `iverilog`/`vvp` that `RTL2` has **0 mismatches** across ALL 40 transitions,
       the drift witness `w*`, and unseen multi-step traces!
    """
    interp_v1 = IngestedInterpreter.load_json(interpreter_v1_path)
    spec_v1 = interp_v1.model_spec
    spec_v2 = inject_hidden_protocol_drift(interp_v1)

    outputs_vocab = sorted(
        {str(spec_v1["transitions"][s][a]["output"]) for s in spec_v1["states"] for a in spec_v1["alphabet"]}
        | {str(spec_v2["transitions"][s][a]["output"]) for s in spec_v2["states"] for a in spec_v2["alphabet"]}
    )
    alphabet = tuple(str(a) for a in spec_v1["alphabet"])

    # Step 1: Compile v1 directly from the ingested artifact to verified silicon RTL1
    bundle_v1 = compile_interpreter_to_verified_silicon(
        interp_v1,
        module_name="vl_hmp_v1_tile",
        simulate_wsl=simulate_wsl,
        verify_vdna=verify_vdna,
        trace_count=20,
        trace_length=10,
        seed=101,
    )

    # Step 2: Active L* learner on v1 world -> then expose mutated v2 world!
    world_v1 = _mealy_spec_to_blackbox_world(spec_v1, outputs_vocab)
    world_v2 = _mealy_spec_to_blackbox_world(spec_v2, outputs_vocab)

    learner = ActiveLStarQuotientLearner(alphabet)
    q1 = learner.learn_exact(world_v1.query, probe_depth=4)
    if q1.state_count != 7:
        raise ObservationToSiliconError(f"Expected 7 states for v1 quotient, got {q1.state_count}.")
    e1_suffixes = tuple(learner.suffixes)
    hw1_baseline = handwrite_q16_automaton_network(q1, name="hmp-v1-lstar-baseline")

    # Detect drift witness w* separating v1 from mutated v2!
    learner.invalidate_cache_for_drift()
    drift_prefix = learner.find_bounded_counterexample(q1, world_v2.query, extra_depth=4)
    if drift_prefix is None:
        raise ObservationToSiliconError("Drift detector failed to find counterexample between v1 and v2.")

    # Find exact distinguishing action after `drift_prefix` so we have a complete Mealy trace witness
    v1_obs_w = q1.run_word(drift_prefix)[1]
    v2_obs_w = world_v2.query(drift_prefix)
    diff_action_idx = next(i for i in range(len(alphabet)) if v1_obs_w[i] != v2_obs_w[i])
    full_witness_trace = tuple(drift_prefix) + (alphabet[diff_action_idx],)

    # Confirm concrete discrepancy on the FULL witness trace (and on stealthy `q7` distinguishing probe!)
    stealth_probe_trace = ("AUTH", "AUTH", "AUTH", "DATA", "DATA", "DATA", "DATA", "PING")
    v1_trace_ref, _ = interp_v1.run(full_witness_trace)
    interp_v2_oracle_doc = {
        "interface": copy.deepcopy(interp_v1.interface),
        "invariants": list(interp_v1.invariants),
        "model_kind": "mealy_transducer",
        "model_spec": spec_v2,
        "schema": INTERPRETER_SCHEMA,
        "system_id": "unfamiliar.hidden_mode_protocol_v2_oracle",
        "version": "2.0.0",
    }
    interp_v2_oracle = IngestedInterpreter.from_dict(
        {**interp_v2_oracle_doc, "interpreter_digest": _ie_digest(interp_v2_oracle_doc)}
    )
    v2_trace_ref, _ = interp_v2_oracle.run(full_witness_trace)
    if v1_trace_ref == v2_trace_ref:
        raise ObservationToSiliconError("Witness trace did not separate v1 and v2 Mealy outputs!")

    # Step 3: Monotone L* refinement preserving ALL prior distinguishing suffixes (E_1 subseteq E_2)
    learner.process_counterexample(drift_prefix)
    q2 = learner.learn_exact(world_v2.query, probe_depth=4)
    e2_suffixes = tuple(learner.suffixes)
    monotone_preserved = set(e1_suffixes).issubset(set(e2_suffixes))
    strict_suffix_growth = set(e1_suffixes) < set(e2_suffixes)
    if not monotone_preserved or q2.state_count != 8:
        raise ObservationToSiliconError(
            f"Drift re-synthesis failed: states={q2.state_count} (expected 8), monotone={monotone_preserved}."
        )
    hw2_baseline = handwrite_q16_automaton_network(q2, name="hmp-v2-lstar-baseline")

    # Step 4: Re-synthesize sealed v2 interpreter -> VLD ProofProducingEGraph -> Q16 -> vDNA -> Verilog RTL2!
    interp_v2_synth = _quotient_to_ingested_mealy_interpreter(
        q2,
        outputs_vocab,
        system_id="unfamiliar.hidden_mode_protocol_drifted",
        version="2.0.0",
    )
    bundle_v2 = compile_interpreter_to_verified_silicon(
        interp_v2_synth,
        module_name="vl_hmp_v2_tile",
        simulate_wsl=simulate_wsl,
        verify_vdna=verify_vdna,
        trace_count=24,
        trace_length=12,
        seed=202,
    )

    # Step 5: Verify LIVE in WSL2 iverilog/vvp that RTL1 disagrees on witness/stealth trace while RTL2 matches 100%!
    rtl1_on_witness: tuple[str, ...] = ()
    rtl2_on_witness: tuple[str, ...] = ()
    rtl1_on_stealth: tuple[str, ...] = ()
    rtl2_on_stealth: tuple[str, ...] = ()
    v2_stealth_ref, _ = interp_v2_oracle.run(stealth_probe_trace)
    if simulate_wsl:
        rtl1_on_witness = _simulate_mealy_trace_on_rtl(bundle_v1, full_witness_trace)
        rtl2_on_witness = _simulate_mealy_trace_on_rtl(bundle_v2, full_witness_trace)
        rtl1_on_stealth = _simulate_mealy_trace_on_rtl(bundle_v1, stealth_probe_trace)
        rtl2_on_stealth = _simulate_mealy_trace_on_rtl(bundle_v2, stealth_probe_trace)
        if rtl1_on_witness == v2_trace_ref:
            raise ObservationToSiliconError("RTL1 unexpectedly matched drifted v2 witness!")
        if rtl2_on_witness != v2_trace_ref:
            raise ObservationToSiliconError(f"RTL2 disagreed with v2 oracle on witness: {rtl2_on_witness} != {v2_trace_ref}")
        if rtl1_on_stealth == v2_stealth_ref:
            raise ObservationToSiliconError("RTL1 unexpectedly matched stealth v2 probe!")
        if rtl2_on_stealth != v2_stealth_ref:
            raise ObservationToSiliconError(f"RTL2 disagreed with v2 oracle on stealth probe: {rtl2_on_stealth} != {v2_stealth_ref}")

    report = {
        "contains_float": False,
        "drift_detection": {
            "drift_prefix": list(drift_prefix),
            "full_witness_trace": list(full_witness_trace),
            "rtl1_on_stealth_probe": list(rtl1_on_stealth),
            "rtl1_on_witness": list(rtl1_on_witness),
            "rtl2_on_stealth_probe": list(rtl2_on_stealth),
            "rtl2_on_witness": list(rtl2_on_witness),
            "stealth_probe_trace": list(stealth_probe_trace),
            "v1_reference_on_witness": list(v1_trace_ref),
            "v2_reference_on_stealth_probe": list(v2_stealth_ref),
            "v2_reference_on_witness": list(v2_trace_ref),
        },
        "monotone_refinement": {
            "e1_suffix_count": len(e1_suffixes),
            "e2_suffix_count": len(e2_suffixes),
            "monotone_suffix_retention": monotone_preserved,
            "strict_suffix_growth": strict_suffix_growth,
            "v1_lstar_baseline_q16_nnz": hw1_baseline.network.nonzero_weight_count,
            "v2_lstar_baseline_q16_nnz": hw2_baseline.network.nonzero_weight_count,
            "v1_queries": world_v1.query_count,
            "v2_queries": world_v2.query_count,
            "v1_states": q1.state_count,
            "v2_states": q2.state_count,
        },
        "schema": DRIFT_TO_SILICON_SCHEMA,
        "v1_silicon": bundle_v1.to_summary_dict(),
        "v2_silicon": bundle_v2.to_summary_dict(),
    }
    assert_zero_float_json(canonical_zero_float_json(report))
    report["stress_test_digest"] = domain_digest_zero_float(DRIFT_TO_SILICON_SCHEMA, report)
    return report


# ============================================================================
# 7. Unified Capability Protocol Entrypoint & 15-Key Envelope Exporter
# ============================================================================


def capability_compile_interpreter_to_silicon(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Executable entrypoint for `tempsynth.observation-to-verified-silicon` (`vl.capability-envelope.v1`)."""
    if not isinstance(payload, Mapping):
        raise ObservationToSiliconError("Capability payload must be a JSON object.")
    artifact_path = payload.get("artifact_path")
    if not isinstance(artifact_path, str) or not artifact_path.strip():
        raise ObservationToSiliconError("Capability payload requires non-empty string 'artifact_path'.")
    p = Path(artifact_path)
    if not p.is_absolute():
        p = _workspace_root().joinpath(artifact_path)
    simulate_wsl = bool(payload.get("simulate_wsl", True))
    verify_vdna = bool(payload.get("verify_vdna", True))
    trace_count = int(payload.get("trace_count", 16))
    trace_length = int(payload.get("trace_length", 10))
    bundle = compile_interpreter_to_verified_silicon(
        p,
        simulate_wsl=simulate_wsl,
        verify_vdna=verify_vdna,
        trace_count=trace_count,
        trace_length=trace_length,
    )
    summary = bundle.to_summary_dict()
    assert_zero_float_json(canonical_zero_float_json(summary))
    return summary


def build_observation_to_silicon_capability_envelope(
    repo_root: str | Path,
    *,
    source_revision: str,
    verification_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a sealed 15-key `vl.capability-envelope.v1` manifest for `tempsynth.observation-to-verified-silicon`."""
    root = Path(repo_root).resolve()
    comp_rel = "tempsynth/observation_to_silicon.py"
    rtl_rel = "tempsynth/rtl_lowering.py"
    comp_path = root.joinpath(comp_rel)
    rtl_path = root.joinpath(rtl_rel)
    if not comp_path.is_file() or not rtl_path.is_file():
        raise ObservationToSiliconError(f"Expected compiler modules under {root}.")

    envelope: dict[str, Any] = {
        "compatibility": {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "interpreter_schema": INTERPRETER_SCHEMA,
            "platforms": ["windows", "linux", "macos"],
            "python": ">=3.11",
        },
        "dependencies": [
            {
                "identity": "vld.egraph-silicon-optimizer",
                "version_constraint": ">=1.0.0,<2.0.0",
            },
            {
                "identity": "intelligent-emulation.adaptive-interpreter-generator",
                "optional": True,
                "version_constraint": ">=1.0.0,<2.0.0",
            },
            {
                "identity": "vdna.multitile-wasm-transform",
                "optional": True,
                "version_constraint": ">=1.0.0,<2.0.0",
            },
        ],
        "executable_artifacts": [
            {
                "entrypoint": "tempsynth.observation_to_silicon:capability_compile_interpreter_to_silicon",
                "id": "observation-to-verified-silicon-compiler",
                "kind": "python_callable",
                "path": comp_rel,
                "pythonpath": ["."],
                "sha256": _file_sha256(comp_path),
                "size_bytes": comp_path.stat().st_size,
            },
            {
                "entrypoint": "tempsynth.rtl_lowering:lower_q16_to_verilog",
                "id": "q16-verilog-rtl-lowering",
                "kind": "python_callable",
                "path": rtl_rel,
                "pythonpath": ["."],
                "sha256": _file_sha256(rtl_path),
                "size_bytes": rtl_path.stat().st_size,
            },
        ],
        "identity": "tempsynth.observation-to-verified-silicon",
        "input_contract": {
            "additional_properties": False,
            "properties": {
                "artifact_path": {"type": "string"},
                "simulate_wsl": {"type": "boolean"},
                "trace_count": {"minimum": 1, "type": "integer"},
                "trace_length": {"minimum": 1, "type": "integer"},
                "verify_vdna": {"type": "boolean"},
            },
            "required": ["artifact_path"],
            "type": "object",
        },
        "intention": {
            "description": "Compile black-box synthesized standalone .interpreter.json models through VLD ProofProducingEGraph circuit optimization into zero-SGD, zero-float Q16Network, 0-LSB vDNA-Lang strands, and bit-exact Verilog-2001 RTL verified live in iverilog/vvp.",
            "domain": "observation-to-verified-silicon",
            "operations": [
                "compile_interpreter_to_q16_vdna_rtl",
                "verify_rtl_iverilog_vvp",
                "drift_to_silicon_resynthesis",
            ],
            "tags": ["silicon", "egraph", "q16", "vdna", "verilog", "zero-float", "proof-carrying"],
        },
        "invariants": [
            {
                "field": "contains_float",
                "id": "strict_zero_float_purity",
                "op": "eq",
                "value": False,
            },
            {
                "field": "egraph_optimization.audit_status",
                "id": "egraph_proof_standalone_verified",
                "op": "eq",
                "value": "VERIFIED",
            },
            {
                "field": "egraph_optimization.post_dag_gates",
                "id": "egraph_non_increasing_dag_gates",
                "op": "field_le_field",
                "other_field": "egraph_optimization.pre_dag_gates",
            },
            {
                "field": "rtl_verification.zero_float_audit_status",
                "id": "verilog_zero_float_audit_pass",
                "op": "eq",
                "value": "PASS",
            },
            {
                "field": "rtl_verification.mismatches",
                "id": "rtl_zero_mismatches",
                "op": "eq",
                "value": 0,
            },
            {
                "field": "vdna_verification.mismatches",
                "id": "vdna_zero_lsb_mismatches",
                "op": "eq",
                "value": 0,
            },
            {
                "field": "bundle_digest",
                "id": "bundle_digest_sha256",
                "op": "sha256_hex",
            },
        ],
        "output_contract": {
            "required": [
                "schema",
                "system_id",
                "model_kind",
                "interpreter_digest",
                "contains_float",
                "egraph_optimization",
                "q16_network",
                "vdna_verification",
                "rtl_verification",
                "baseline_comparison",
                "bundle_digest",
            ],
            "type": "object",
        },
        "provenance": {
            "digest_algorithm": "sha256",
            "producer": "tempsynth.observation_to_silicon",
            "source_repository": "temp-main",
            "source_revision": source_revision,
        },
        "resource_requirements": {
            "deterministic": True,
            "max_memory_bytes": 134217728,
            "max_wall_seconds": 60,
            "network_policy": "none",
            "requires_gpu": False,
        },
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "source_repository": "temp-main",
        "source_revision": source_revision,
        "verification_evidence": dict(verification_evidence),
        "version": "1.0.0",
    }
    env_sha = hashlib.sha256(_canonical_ie_bytes(envelope)).hexdigest()
    envelope["provenance"]["envelope_sha256"] = env_sha
    return envelope


def export_observation_to_silicon_capability_manifest(
    repo_root: str | Path,
    *,
    source_revision: str,
    verification_evidence: Mapping[str, Any],
) -> Path:
    """Write LF-only `capabilities/tempsynth.observation-to-verified-silicon.capability.json`."""
    root = Path(repo_root).resolve()
    envelope = build_observation_to_silicon_capability_envelope(
        root,
        source_revision=source_revision,
        verification_evidence=verification_evidence,
    )
    out_path = root.joinpath("capabilities", "tempsynth.observation-to-verified-silicon.capability.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pretty = json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_path.write_text(pretty, encoding="utf-8", newline="\n")
    return out_path


__all__ = [
    "CAPABILITY_ENVELOPE_SCHEMA",
    "DRIFT_TO_SILICON_SCHEMA",
    "INTERPRETER_SCHEMA",
    "OBSERVATION_TO_SILICON_SCHEMA",
    "IngestedInterpreter",
    "ObservationToSiliconError",
    "VerifiedSiliconBundle",
    "build_mealy_circuit_ir",
    "build_modular_stream_q16_circuit_ir",
    "build_observation_to_silicon_capability_envelope",
    "build_register_isa_circuit_ir",
    "capability_compile_interpreter_to_silicon",
    "compile_boolean_dag_to_q16_network",
    "compile_interpreter_to_verified_silicon",
    "compile_modular_stream_to_q16_network",
    "export_observation_to_silicon_capability_manifest",
    "inject_hidden_protocol_drift",
    "run_drift_to_silicon_stress_test",
    "simulate_verilog_rtl_wsl",
    "verify_vdna_lowering_live",
]
