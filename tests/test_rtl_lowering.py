"""Unit tests for Stage 22 zero-float Q16.16 -> Verilog-2001 RTL lowering (`tempsynth.rtl_lowering`)."""
from __future__ import annotations

import unittest

from tempsynth.q16 import (
    I32_MAX,
    I32_MIN,
    Q16_HALF,
    Q16_SCALE,
    Q16Layer,
    Q16Network,
    Q16SparseLayer,
)
from tempsynth.rtl_lowering import (
    RTL_LOWERING_SCHEMA,
    audit_verilog_zero_float,
    emit_q16_verilog_testbench,
    lower_q16_to_verilog,
)


class TestQ16VerilogRTLLowering(unittest.TestCase):
    def test_lower_five_activation_dense_and_sparse_network(self) -> None:
        net = Q16Network(
            input_size=3,
            layers=(
                Q16Layer(
                    weights=((Q16_SCALE, -Q16_HALF, 3), (32768, I32_MIN, I32_MAX)),
                    biases=(I32_MIN, I32_MAX),
                    activation="pwl_tanh",
                ),
                Q16SparseLayer(
                    input_size=2,
                    connections=(((0, Q16_SCALE), (1, -Q16_HALF)), ((1, 32768),)),
                    biases=(1, -1),
                    activation="hard_tanh",
                ),
                Q16Layer(weights=((65536, 65536),), biases=(0,), activation="relu"),
                Q16Layer(weights=((65536,),), biases=(-1,), activation="step"),
                Q16Layer(weights=((Q16_SCALE,),), biases=(7,), activation="linear"),
            ),
            name="all5_rtl_unit",
        )
        art = lower_q16_to_verilog(net, module_name="vl_q16_all5_unit")
        self.assertEqual(art.module_name, "vl_q16_all5_unit")
        self.assertEqual(art.layer_count, 5)
        self.assertEqual(art.zero_float_audit["status"], "PASS")
        self.assertEqual(art.zero_float_audit["fp_violation_count"], 0)
        self.assertIn("32'sh80000000", art.verilog_source)
        self.assertIn("32'sh7FFFFFFF", art.verilog_source)
        receipt = art.to_receipt_dict()
        self.assertEqual(receipt["schema"], RTL_LOWERING_SCHEMA)
        self.assertIs(receipt["contains_float"], False)

        tb = emit_q16_verilog_testbench(art, [[0, 0, 0], [I32_MIN, I32_MAX, 32768]])
        self.assertIn("module vl_q16_all5_unit_tb;", tb)
        self.assertIn("VEC 0:", tb)
        self.assertIn("VEC 1:", tb)

    def test_zero_float_verilog_audit_rejects_fp_constructs(self) -> None:
        for bad_src in (
            "module m; real x; endmodule",
            "module m; wire [31:0] a = $rtoi(1.5); endmodule",
            "module m; wire [31:0] a = b / c; endmodule",
            "module m; wire [31:0] a = b % 3; endmodule",
            "module m; localparam X = 3.14; endmodule",
            "module m; localparam X = 1e5; endmodule",
            "module m; localparam X = 2E-3; endmodule",
        ):
            res = audit_verilog_zero_float(bad_src)
            self.assertEqual(res["status"], "FAIL_FLOAT_LEAK", msg=f"Failed to reject: {bad_src}")
            self.assertTrue(res["contains_float"])
            self.assertGreaterEqual(res["fp_violation_count"], 1)

    def test_constant_all_zero_weight_network_and_keyword_module_name(self) -> None:
        net = Q16Network(
            input_size=1,
            layers=(Q16Layer(weights=((0,),), biases=(Q16_SCALE,), activation="linear"),),
            name="const_zero_w",
        )
        art = lower_q16_to_verilog(net, module_name="module")
        self.assertEqual(art.module_name, "m_module")
        self.assertEqual(art.total_macs, 0)
        self.assertEqual(art.zero_float_audit["status"], "PASS")
        self.assertIn("assign l0_n0_s0 = 32'sh00010000;", art.verilog_source)
        self.assertNotIn("always @(*)", art.verilog_source)


if __name__ == "__main__":
    unittest.main()
