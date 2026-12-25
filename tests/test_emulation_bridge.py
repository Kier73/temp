import unittest
from dataclasses import replace

from tempsynth import (
    EmulationGenomeBridgeError,
    EvaluatorRegistry,
    ModelGraph,
    emulation_genome_component,
    register_emulation_genome_evaluator,
)

try:
    from intelligent_emulation.genome import EmulationGenome, compile_genome
    from intelligent_emulation.kernel import EmulationFault, run_program
except ImportError:
    EmulationFault = EmulationGenome = compile_genome = run_program = None


def counter_genome():
    return {
        "schema": "intelligent_emulation.genome.v1",
        "system_id": "temp.integration.counter",
        "version": "1.0",
        "initial_state": {"value": 0},
        "operations": [{
            "id": "add",
            "description": "Add an integer amount to the counter.",
            "steps": [{
                "op": "add",
                "target": ["value"],
                "left": ["value"],
                "right": {"input": "amount"},
            }],
        }],
        "invariants": [{
            "id": "counter_range",
            "kind": "int_range",
            "path": ["value"],
            "minimum": 0,
            "maximum": 100,
        }],
    }


def make_registry(runner=run_program):
    registry = EvaluatorRegistry()
    register_emulation_genome_evaluator(
        registry,
        genome_from_dict=EmulationGenome.from_dict,
        compile_genome=compile_genome,
        run_program=runner,
    )
    return registry


@unittest.skipIf(run_program is None, "Intelligent Emulation checkout is not on PYTHONPATH")
class IntelligentEmulationGenomeBridgeTests(unittest.TestCase):
    def build_graph(self, *, max_steps=8, genome=None):
        component = emulation_genome_component(
            genome or counter_genome(),
            component_id="emulator",
            max_steps=max_steps,
        )
        return ModelGraph((component,), name="intelligent-emulation-genome-bridge")

    def test_executes_real_data_only_genome_inside_temp_graph(self):
        graph = self.build_graph()
        program = [
            {"operation_id": "add", "inputs": {"amount": 3}},
            {"operation_id": "add", "inputs": {"amount": 4}},
        ]
        execution = graph.execute(
            {"emulator": {"program": program}},
            make_registry(),
        )
        result = execution.outputs["emulator"]
        # Independent, direct arithmetic reference for this deliberately tiny Ground.
        expected = 0
        for step in program:
            expected += step["inputs"]["amount"]
        self.assertEqual(result["state"], {"value": expected})
        self.assertEqual(result["state_revision"], 2)
        self.assertEqual(result["receipt_count"] if "receipt_count" in result else len(result["receipts"]), 2)
        self.assertTrue(all(item["committed"] for item in result["receipts"]))
        self.assertEqual(result["schema"], "tempsynth.emulation-genome-result.v1")

    def test_preserves_and_verifies_chained_ie_receipts(self):
        graph = self.build_graph()
        execution = graph.execute(
            {"emulator": {"program": [
                {"operation_id": "add", "inputs": {"amount": 2}},
                {"operation_id": "add", "inputs": {"amount": 5}},
            ]}},
            make_registry(),
        )
        result = execution.outputs["emulator"]
        receipts = result["receipts"]
        self.assertEqual(receipts[0]["previous_receipt_digest"], "")
        self.assertEqual(receipts[1]["previous_receipt_digest"], receipts[0]["receipt_digest"])
        self.assertEqual(
            result["receipt_chain_digest"],
            __import__("hashlib").sha256(
                __import__("json").dumps(
                    [item["receipt_digest"] for item in receipts],
                    sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        )
        self.assertEqual(result["state_digest"], receipts[-1]["after_digest"])

    def test_invariant_rejection_is_preserved_as_uncommitted_evidence(self):
        graph = self.build_graph()
        execution = graph.execute(
            {"emulator": {"program": [
                {"operation_id": "add", "inputs": {"amount": -1}},
            ]}},
            make_registry(),
        )
        result = execution.outputs["emulator"]
        self.assertEqual(result["state"], {"value": 0})
        self.assertEqual(result["state_revision"], 0)
        self.assertFalse(result["receipts"][0]["committed"])
        self.assertEqual(result["receipts"][0]["revision_after"], 0)

    def test_rejects_program_larger_than_component_budget(self):
        graph = self.build_graph(max_steps=1)
        with self.assertRaises(EmulationGenomeBridgeError):
            graph.execute(
                {"emulator": {"program": [
                    {"operation_id": "add", "inputs": {"amount": 1}},
                    {"operation_id": "add", "inputs": {"amount": 1}},
                ]}},
                make_registry(),
            )

    def test_rejects_malformed_program_step(self):
        graph = self.build_graph()
        with self.assertRaises(EmulationGenomeBridgeError):
            graph.execute(
                {"emulator": {"program": [{"operation_id": "add"}]}},
                make_registry(),
            )

    def test_rejects_unknown_genome_primitive_through_trusted_loader(self):
        document = counter_genome()
        document["operations"][0]["steps"][0]["op"] = "execute_python"
        graph = self.build_graph(genome=document)
        with self.assertRaises(EmulationFault):
            graph.execute(
                {"emulator": {"program": []}},
                make_registry(),
            )

    def test_rejects_tampered_ie_receipt(self):
        def tampered_runner(system, program, *, max_steps=256):
            state, receipts = run_program(system, program, max_steps=max_steps)
            return state, (replace(receipts[0], receipt_digest="0" * 64),)

        graph = self.build_graph()
        with self.assertRaises(EmulationGenomeBridgeError):
            graph.execute(
                {"emulator": {"program": [
                    {"operation_id": "add", "inputs": {"amount": 1}},
                ]}},
                make_registry(tampered_runner),
            )

    def test_tbool2_10bit_anf_envelope_compiles_into_ie_genome_end_to_end(self):
        import hashlib
        from dataclasses import dataclass

        from intelligent_emulation.boolean_model_adapter import (
            boolean_evidence_to_genome,
            validate_boolean_evidence,
        )

        from tempsynth.anf_synthesis import (
            encode_tbool2,
            synthesize_boolean_anf_source_adaptive,
        )

        def _nl10(s):
            fb = s[9] ^ s[6] ^ (s[0] & s[3]) ^ (s[2] & s[7]) ^ 1
            return (fb,) + s[:9]

        payload = encode_tbool2(10, _nl10)
        rev = "sha256:" + hashlib.sha256(payload).hexdigest()

        @dataclass(frozen=True)
        class _Desc:
            locator: str
            revision_id: str
            revision_strength: str
            size: int
            media_type: str = "application/octet-stream"

        @dataclass(frozen=True)
        class _Obs:
            start: int
            end: int
            total_length: int
            data: bytes
            revision_id: str
            content_digest: str

        class _MemSource:
            def describe(self):
                return _Desc("https://example.invalid/nl10.tbool2", rev, "strong", len(payload))

            def read_range(self, start, length):
                chunk = payload[start:start + length]
                return _Obs(start, start + length - 1, len(payload), chunk, rev, hashlib.sha256(chunk).hexdigest())

        envelope = synthesize_boolean_anf_source_adaptive(
            _MemSource(),
            "https://example.invalid/nl10.tbool2",
            degree_ladder=(1, 2),
            heldout_challenges=16,
        )
        verified = validate_boolean_evidence(envelope)
        self.assertEqual(verified["dimension"], 10)
        genome = boolean_evidence_to_genome(envelope)
        system = compile_genome(genome)
        for sample in ((0,) * 10, (1,) * 10, (1, 0, 1, 1, 0, 1, 0, 1, 0, 1)):
            state, receipts = run_program(
                system,
                [("evaluate", {f"x{i}": sample[i] for i in range(10)})],
            )
            self.assertTrue(receipts[0].committed)
            self.assertEqual(tuple(state.data["outputs"]), _nl10(sample))


if __name__ == "__main__":
    unittest.main()
