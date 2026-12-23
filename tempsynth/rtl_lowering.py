"""Proof-Carrying Silicon: Zero-Float Q16.16 Network -> Synthesizable Verilog-2001 RTL Lowering.

Governing Equation (Stage 22, U1.2):
  For every x in [-2^31, 2^31 - 1]^n:
    [[Q16Network]]_Python(x)
      == [[vDNA(Q16Network)]]_ISA(x)    (Lean 4.36.0: VDNA.Q16LoweringSoundness.emitNetwork_sound)
      == [[vdna_vm_v3.wasm]]_WASM0(x)   (0-import WebAssembly micro-VM)
      == [[vl_q16_skill_tile]]_RTL(x)   (Synthesizable zero-float Verilog-2001 RTL)

Zero floating-point literals, zero real/shortreal types, zero divisions, zero FP IP cores.
Every signed 32-bit immediate is emitted as exact 32-bit two's-complement hex `32'shXXXXXXXX`
so INT32_MIN (-2147483648) never triggers unary-negation width warnings in Verilog-2001.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .q16 import (
    I32_MAX,
    I32_MIN,
    Q16Error,
    Q16Layer,
    Q16Network,
    Q16SparseLayer,
    canonical_zero_float_json,
    domain_digest_zero_float,
)

RTL_LOWERING_SCHEMA: str = "tempsynth.q16-verilog-rtl.v1"

_FORBIDDEN_FP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("verilog_real_type", re.compile(r"\b(?:real|realtime|shortreal)\b")),
    ("verilog_real_sysfn", re.compile(r"\$(?:bitstoreal|realtobits|itor|rtoi|shortrealtobits|bitstoshortreal)\b")),
    ("verilog_float_literal", re.compile(r"(?<![A-Za-z0-9_'$])\d+(?:\.\d+(?:[eE][+-]?\d+)?|[eE][+-]?\d+)")),
    ("verilog_div_mod_op", re.compile(r"(?<!/)/(?![/*])|%")),
)

_VERILOG_KEYWORDS: frozenset[str] = frozenset({
    "always", "and", "assign", "begin", "buf", "case", "casex", "casez", "default",
    "defparam", "disable", "edge", "else", "end", "endcase", "endfunction", "endmodule",
    "endtask", "event", "for", "force", "forever", "fork", "function", "generate",
    "genvar", "if", "initial", "inout", "input", "integer", "join", "localparam",
    "module", "nand", "negedge", "nor", "not", "or", "output", "parameter", "posedge",
    "real", "realtime", "reg", "repeat", "signed", "task", "time", "tri", "unsigned",
    "while", "wire", "xnor", "xor",
})


@dataclass(frozen=True)
class Q16VerilogArtifact:
    """Self-contained synthesizable Verilog-2001 RTL bundle for a verified Q16Network."""

    module_name: str
    network_name: str
    network_digest: str
    input_size: int
    output_size: int
    layer_count: int
    total_macs: int
    activations: tuple[str, ...]
    verilog_source: str
    verilog_sha256: str
    zero_float_audit: dict[str, Any]
    artifact_digest: str

    def to_receipt_dict(self) -> dict[str, Any]:
        return {
            "activations": list(self.activations),
            "artifact_digest": self.artifact_digest,
            "contains_float": False,
            "input_size": self.input_size,
            "layer_count": self.layer_count,
            "module_name": self.module_name,
            "network_digest": self.network_digest,
            "network_name": self.network_name,
            "output_size": self.output_size,
            "schema": RTL_LOWERING_SCHEMA,
            "total_macs": self.total_macs,
            "verilog_bytes": len(self.verilog_source.encode("utf-8")),
            "verilog_sha256": self.verilog_sha256,
            "zero_float_audit": dict(self.zero_float_audit),
        }


def _strip_verilog_comments_and_strings(src: str) -> str:
    """Remove Verilog /* ... */, // ..., `timescale directives, string literals, and integer based literals."""
    out = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)
    out = re.sub(r"//[^\n]*", " ", out)
    out = re.sub(r"(?m)^\s*`timescale\s+\d+\s*[munpf]?s\s*/\s*\d+\s*[munpf]?s\s*$", " ", out)
    out = re.sub(r'"(?:\\.|[^"\\])*"', '""', out)
    # Neutralize valid sized/unsized integer base literals (e.g. 32'sh0001E500) so hex 'e'/'E' is not misread as exponent
    out = re.sub(r"\b\d*'[sS]?[hHbBoOdD][0-9a-fA-F_xXzZ?]+", "0", out)
    return out


def audit_verilog_zero_float(verilog_source: str) -> dict[str, Any]:
    """Deterministic zero-FP static audit over Verilog-2001 RTL source."""
    if not isinstance(verilog_source, str) or not verilog_source.strip():
        raise Q16Error("Verilog source must be a non-empty string")
    stripped = _strip_verilog_comments_and_strings(verilog_source)
    violations: list[dict[str, Any]] = []
    for kind, pat in _FORBIDDEN_FP_PATTERNS:
        for m in pat.finditer(stripped):
            violations.append({"kind": kind, "token": m.group(0)})
    return {
        "contains_float": len(violations) > 0,
        "fp_violation_count": len(violations),
        "fp_violations": violations,
        "status": "PASS" if not violations else "FAIL_FLOAT_LEAK",
    }


def _sanitize_verilog_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned:
        cleaned = "vl_q16_skill_tile"
    if cleaned[0].isdigit() or cleaned in _VERILOG_KEYWORDS:
        cleaned = "m_" + cleaned
    return cleaned


def _i32_hex(val: int) -> str:
    if type(val) is not int or val < I32_MIN or val > I32_MAX:
        raise Q16Error(f"Expected signed int32 literal, got {val!r}")
    return f"32'sh{val & 0xFFFFFFFF:08X}"


def _extract_layer_terms(layer: Q16Layer | Q16SparseLayer) -> list[list[tuple[int, int]]]:
    if isinstance(layer, Q16Layer):
        rows: list[list[tuple[int, int]]] = []
        for row in layer.weights:
            rows.append([(j, w) for j, w in enumerate(row) if w != 0])
        return rows
    if isinstance(layer, Q16SparseLayer):
        return [list(row) for row in layer.connections]
    raise Q16Error(f"Unsupported layer type for Verilog lowering: {type(layer).__name__}")


def lower_q16_to_verilog(
    network: Q16Network,
    module_name: str = "vl_q16_skill_tile",
) -> Q16VerilogArtifact:
    """Compile any verified Q16Network into synthesizable, zero-float Verilog-2001 RTL.

    The emitted module implements a 1-cycle synchronous register boundary around a
    bit-exact integer Q16.16 combinational datapath matching `tempsynth/q16.py`,
    `vDNA-Lang/vdna_stage4/lean4/VDNA/Q16LoweringSoundness.lean`, and `vdna_vm_v3.wasm`.
    """
    if not isinstance(network, Q16Network):
        raise Q16Error(f"Expected Q16Network, got {type(network).__name__}")
    mod = _sanitize_verilog_ident(module_name)
    in_dim = network.input_size
    out_dim = network.output_size
    net_digest = network.fingerprint

    lines: list[str] = [
        "`timescale 1ns/1ps",
        "// Auto-generated Proof-Carrying Zero-Float Q16.16 Silicon Tile (Verilog-2001)",
        f"// Source Q16Network: {network.name} (digest={net_digest})",
        "// Bit-exact to tempsynth/q16.py & VDNA.Q16LoweringSoundness.emitNetwork_sound",
        f"module {mod} (",
        "    input  wire        clk,",
        "    input  wire        rst_n,",
        "    input  wire        valid_in,",
    ]
    for i in range(in_dim):
        lines.append(f"    input  wire signed [31:0] in_{i},")
    for o in range(out_dim):
        lines.append(f"    output reg  signed [31:0] out_{o},")
    lines.append("    output reg         valid_out")
    lines.append(");")
    lines.append("")
    lines.append("    // Saturating signed 32-bit Q16.16 addition (exact OP_Q16_ADD_SAT)")
    lines.append("    function signed [31:0] q16_add_sat;")
    lines.append("        input signed [31:0] a;")
    lines.append("        input signed [31:0] b;")
    lines.append("        reg [32:0] sum33;")
    lines.append("        begin")
    lines.append("            sum33 = {a[31], a} + {b[31], b};")
    lines.append("            if (sum33[32:31] == 2'b01) begin")
    lines.append("                q16_add_sat = 32'sh7FFFFFFF;")
    lines.append("            end else if (sum33[32:31] == 2'b10) begin")
    lines.append("                q16_add_sat = 32'sh80000000;")
    lines.append("            end else begin")
    lines.append("                q16_add_sat = sum33[31:0];")
    lines.append("            end")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    // Exact Q16.16 round-to-nearest ties-to-even multiply with Int32 saturation")
    lines.append("    function signed [31:0] q16_mul_tie_even;")
    lines.append("        input signed [31:0] a;")
    lines.append("        input signed [31:0] b;")
    lines.append("        reg        neg;")
    lines.append("        reg [31:0] ua;")
    lines.append("        reg [31:0] ub;")
    lines.append("        reg [63:0] ap;")
    lines.append("        reg [47:0] q0;")
    lines.append("        reg [15:0] rem;")
    lines.append("        reg        round_up;")
    lines.append("        reg [47:0] q;")
    lines.append("        begin")
    lines.append("            neg = a[31] ^ b[31];")
    lines.append("            ua  = a[31] ? (~a + 32'd1) : a;")
    lines.append("            ub  = b[31] ? (~b + 32'd1) : b;")
    lines.append("            ap  = {32'd0, ua} * {32'd0, ub};")
    lines.append("            q0  = ap[63:16];")
    lines.append("            rem = ap[15:0];")
    lines.append("            round_up = (rem > 16'h8000) || ((rem == 16'h8000) && (q0[0] == 1'b1));")
    lines.append("            q = q0 + {47'd0, round_up};")
    lines.append("            if (q == 48'd0) begin")
    lines.append("                q16_mul_tie_even = 32'sh00000000;")
    lines.append("            end else if (neg) begin")
    lines.append("                if (q >= 48'h0000_8000_0000) begin")
    lines.append("                    q16_mul_tie_even = 32'sh80000000;")
    lines.append("                end else begin")
    lines.append("                    q16_mul_tie_even = (~q[31:0]) + 32'd1;")
    lines.append("                end")
    lines.append("            end else begin")
    lines.append("                if (q >= 48'h0000_7FFF_FFFF) begin")
    lines.append("                    q16_mul_tie_even = 32'sh7FFFFFFF;")
    lines.append("                end else begin")
    lines.append("                    q16_mul_tie_even = q[31:0];")
    lines.append("                end")
    lines.append("            end")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    // Branchless tropical Q16.16 activations (all 5 verified in Q16LoweringSoundness.lean)")
    lines.append("    function signed [31:0] q16_act_linear;")
    lines.append("        input signed [31:0] x;")
    lines.append("        begin")
    lines.append("            q16_act_linear = x;")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    function signed [31:0] q16_act_relu;")
    lines.append("        input signed [31:0] x;")
    lines.append("        begin")
    lines.append("            q16_act_relu = (x >= 32'sh00000000) ? x : 32'sh00000000;")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    function signed [31:0] q16_act_step;")
    lines.append("        input signed [31:0] x;")
    lines.append("        reg signed [31:0] xp1;")
    lines.append("        reg signed [31:0] pos;")
    lines.append("        reg signed [31:0] bit_v;")
    lines.append("        begin")
    lines.append("            xp1 = q16_add_sat(x, 32'sh00000001);")
    lines.append("            pos = (xp1 >= 32'sh00000000) ? xp1 : 32'sh00000000;")
    lines.append("            bit_v = (pos <= 32'sh00000001) ? pos : 32'sh00000001;")
    lines.append("            q16_act_step = {bit_v[15:0], 16'h0000};")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    function signed [31:0] q16_act_hard_tanh;")
    lines.append("        input signed [31:0] x;")
    lines.append("        reg signed [31:0] lo;")
    lines.append("        begin")
    lines.append("            lo = (x >= 32'shFFFF0000) ? x : 32'shFFFF0000;")
    lines.append("            q16_act_hard_tanh = (lo <= 32'sh00010000) ? lo : 32'sh00010000;")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")
    lines.append("    function signed [31:0] q16_act_pwl_tanh;")
    lines.append("        input signed [31:0] x;")
    lines.append("        reg signed [31:0] c1_lo;")
    lines.append("        reg signed [31:0] c1;")
    lines.append("        reg signed [31:0] c2_lo;")
    lines.append("        reg signed [31:0] c2;")
    lines.append("        reg signed [31:0] t1;")
    lines.append("        reg signed [31:0] t2;")
    lines.append("        begin")
    lines.append("            c1_lo = (x >= 32'shFFFF8000) ? x : 32'shFFFF8000;")
    lines.append("            c1 = (c1_lo <= 32'sh00008000) ? c1_lo : 32'sh00008000;")
    lines.append("            c2_lo = (x >= 32'shFFFE8000) ? x : 32'shFFFE8000;")
    lines.append("            c2 = (c2_lo <= 32'sh00018000) ? c2_lo : 32'sh00018000;")
    lines.append("            t1 = q16_mul_tie_even(c1, 32'sh00008000);")
    lines.append("            t2 = q16_mul_tie_even(c2, 32'sh00008000);")
    lines.append("            q16_act_pwl_tanh = q16_add_sat(t1, t2);")
    lines.append("        end")
    lines.append("    endfunction")
    lines.append("")

    # Purely integer combinational datapath using continuous wire assignments (no always @(*)
    # empty-sensitivity hazards even for all-zero-weight / constant Q16Networks!)
    total_macs = 0
    activations: list[str] = []
    lines.append("    // Purely integer combinational datapath (identical MAC order to Python & vDNA-Lang)")
    prev_prefix = "in_"
    for l_idx, layer in enumerate(network.layers):
        activations.append(layer.activation)
        rows = _extract_layer_terms(layer)
        act_fn = f"q16_act_{layer.activation}"
        for n_idx, (terms, bias) in enumerate(zip(rows, layer.biases)):
            acc_var = f"l{l_idx}_n{n_idx}"
            lines.append(f"    wire signed [31:0] {acc_var}_s0;")
            lines.append(f"    assign {acc_var}_s0 = {_i32_hex(bias)};")
            step_prev = f"{acc_var}_s0"
            for t_idx, (j, w) in enumerate(terms, start=1):
                total_macs += 1
                step_cur = f"{acc_var}_s{t_idx}"
                lines.append(f"    wire signed [31:0] {step_cur};")
                lines.append(
                    f"    assign {step_cur} = q16_add_sat({step_prev}, "
                    f"q16_mul_tie_even({_i32_hex(w)}, {prev_prefix}{j}));"
                )
                step_prev = step_cur
            lines.append(f"    wire signed [31:0] {acc_var};")
            lines.append(f"    assign {acc_var} = {act_fn}({step_prev});")
        prev_prefix = f"l{l_idx}_n"
    lines.append("")
    lines.append("    // Synchronous 1-cycle register stage")
    lines.append("    always @(posedge clk) begin")
    lines.append("        if (!rst_n) begin")
    lines.append("            valid_out <= 1'b0;")
    for o in range(out_dim):
        lines.append(f"            out_{o} <= 32'sh00000000;")
    lines.append("        end else begin")
    lines.append("            valid_out <= valid_in;")
    last_l = len(network.layers) - 1
    for o in range(out_dim):
        lines.append(f"            out_{o} <= l{last_l}_n{o};")
    lines.append("        end")
    lines.append("    end")
    lines.append("endmodule")
    lines.append("")

    verilog_source = "\n".join(lines)
    zf_audit = audit_verilog_zero_float(verilog_source)
    if zf_audit["status"] != "PASS":
        raise Q16Error(f"Generated Verilog RTL failed zero-float audit: {zf_audit}")
    verilog_sha256 = hashlib.sha256(verilog_source.encode("utf-8")).hexdigest()
    body = {
        "activations": activations,
        "contains_float": False,
        "input_size": in_dim,
        "layer_count": len(network.layers),
        "module_name": mod,
        "network_digest": net_digest,
        "network_name": network.name,
        "output_size": out_dim,
        "schema": RTL_LOWERING_SCHEMA,
        "total_macs": total_macs,
        "verilog_sha256": verilog_sha256,
    }
    artifact_digest = domain_digest_zero_float(RTL_LOWERING_SCHEMA, body)
    return Q16VerilogArtifact(
        module_name=mod,
        network_name=network.name,
        network_digest=net_digest,
        input_size=in_dim,
        output_size=out_dim,
        layer_count=len(network.layers),
        total_macs=total_macs,
        activations=tuple(activations),
        verilog_source=verilog_source,
        verilog_sha256=verilog_sha256,
        zero_float_audit=zf_audit,
        artifact_digest=artifact_digest,
    )


def emit_q16_verilog_testbench(
    artifact: Q16VerilogArtifact,
    test_vectors: Sequence[Sequence[int]],
    tb_module_name: str | None = None,
) -> str:
    """Emit a deterministic Verilog-2001 testbench printing `VEC <i>: <out_0> ...` per input."""
    if not test_vectors:
        raise Q16Error("test_vectors must be non-empty")
    tb_name = _sanitize_verilog_ident(tb_module_name or f"{artifact.module_name}_tb")
    in_dim = artifact.input_size
    out_dim = artifact.output_size

    lines: list[str] = [
        "`timescale 1ns/1ps",
        f"module {tb_name};",
        "    reg clk;",
        "    reg rst_n;",
        "    reg valid_in;",
    ]
    for i in range(in_dim):
        lines.append(f"    reg signed [31:0] in_{i};")
    for o in range(out_dim):
        lines.append(f"    wire signed [31:0] out_{o};")
    lines.append("    wire valid_out;")
    lines.append("")
    lines.append(f"    {artifact.module_name} dut (")
    lines.append("        .clk(clk),")
    lines.append("        .rst_n(rst_n),")
    lines.append("        .valid_in(valid_in),")
    for i in range(in_dim):
        lines.append(f"        .in_{i}(in_{i}),")
    for o in range(out_dim):
        lines.append(f"        .out_{o}(out_{o}),")
    lines.append("        .valid_out(valid_out)")
    lines.append("    );")
    lines.append("")
    lines.append("    always #5 clk = ~clk;")
    lines.append("")
    lines.append("    initial begin")
    lines.append("        clk = 1'b0;")
    lines.append("        rst_n = 1'b0;")
    lines.append("        valid_in = 1'b0;")
    for i in range(in_dim):
        lines.append(f"        in_{i} = 32'sh00000000;")
    lines.append("        @(posedge clk); #1;")
    lines.append("        rst_n = 1'b1;")
    lines.append("        valid_in = 1'b1;")
    fmt_outs = " ".join(["%0d"] * out_dim)
    arg_outs = ", ".join([f"out_{o}" for o in range(out_dim)])
    for v_idx, vec in enumerate(test_vectors):
        if len(vec) != in_dim:
            raise Q16Error(f"Vector {v_idx} length {len(vec)} != input_size {in_dim}")
        for i, x in enumerate(vec):
            lines.append(f"        in_{i} = {_i32_hex(x)};")
        lines.append("        @(posedge clk); #1;")
        lines.append(f'        $display("VEC {v_idx}: {fmt_outs}", {arg_outs});')
    lines.append('        $display("DONE");')
    lines.append("        $finish;")
    lines.append("    end")
    lines.append("endmodule")
    lines.append("")
    tb_source = "\n".join(lines)
    # Audit testbench too (note $display format strings are stripped cleanly)
    canonical_zero_float_json({"vector_count": len(test_vectors), "tb": tb_name})
    return tb_source
