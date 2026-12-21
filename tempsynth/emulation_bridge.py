"""Safe adapter for Intelligent Emulation's data-only EmulationGenome.

TEMP does not import or execute code from a genome artifact. A caller supplies
trusted, versioned Intelligent Emulation interpreter functions, which are
invoked through TEMP's explicit EvaluatorRegistry allow-list.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Mapping

from .composition import (
    ComponentSpec,
    CompositionError,
    EvaluatorRegistry,
    Port,
    canonical_bytes,
    digest,
)


GENOME_SCHEMA = "intelligent_emulation.genome.v1"
EVALUATOR_ID = "intelligent_emulation_genome"
RESULT_SCHEMA = "tempsynth.emulation-genome-result.v1"


class EmulationGenomeBridgeError(ValueError):
    """Invalid genome artifact, trusted adapter, or execution receipt."""


def _normalize_genome(document: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(document, Mapping):
        raise EmulationGenomeBridgeError("genome document must be an object")
    required = {
        "schema", "system_id", "version", "initial_state", "operations", "invariants",
    }
    if set(document) != required or document.get("schema") != GENOME_SCHEMA:
        raise EmulationGenomeBridgeError("genome schema or fields do not match Intelligent Emulation v1")
    if not isinstance(document.get("system_id"), str) or not document["system_id"].strip():
        raise EmulationGenomeBridgeError("genome system_id must be non-empty text")
    if not isinstance(document.get("version"), str) or not document["version"].strip():
        raise EmulationGenomeBridgeError("genome version must be non-empty text")
    if not isinstance(document.get("initial_state"), Mapping):
        raise EmulationGenomeBridgeError("genome initial_state must be an object")
    if not isinstance(document.get("operations"), list) or not isinstance(document.get("invariants"), list):
        raise EmulationGenomeBridgeError("genome operations and invariants must be arrays")
    try:
        normalized = json.loads(canonical_bytes(dict(document)))
    except CompositionError as exc:
        raise EmulationGenomeBridgeError(f"genome is not canonical JSON: {exc}") from exc
    return normalized


def emulation_genome_component(
    genome_document: Mapping[str, Any],
    *,
    component_id: str = "emulator",
    max_steps: int = 256,
    evaluator_version: str = "1",
) -> ComponentSpec:
    """Wrap one data-only IE Genome as a typed TEMP graph component."""
    genome = _normalize_genome(genome_document)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or not 1 <= max_steps <= 4096:
        raise EmulationGenomeBridgeError("max_steps must be between 1 and 4096")
    try:
        return ComponentSpec(
            component_id=component_id,
            evaluator_id=EVALUATOR_ID,
            evaluator_version=evaluator_version,
            inputs=(Port("program", "json"),),
            output=Port("result", "json"),
            config={"genome": genome, "max_steps": max_steps},
        )
    except CompositionError as exc:
        raise EmulationGenomeBridgeError(str(exc)) from exc


def _receipt_payload(receipt: Any) -> dict[str, Any]:
    try:
        invariant_results = [
            [str(name), bool(passed)]
            for name, passed in receipt.invariant_results
        ]
        return {
            "schema": receipt.schema,
            "system_id": receipt.system_id,
            "contract_digest": receipt.contract_digest,
            "operation_id": receipt.operation_id,
            "inputs_digest": receipt.inputs_digest,
            "revision_before": receipt.revision_before,
            "revision_after": receipt.revision_after,
            "before_digest": receipt.before_digest,
            "candidate_digest": receipt.candidate_digest,
            "after_digest": receipt.after_digest,
            "invariant_results": invariant_results,
            "committed": receipt.committed,
            "previous_receipt_digest": receipt.previous_receipt_digest,
        }
    except (AttributeError, TypeError, ValueError) as exc:
        raise EmulationGenomeBridgeError("interpreter returned a malformed execution receipt") from exc


def register_emulation_genome_evaluator(
    registry: EvaluatorRegistry,
    *,
    genome_from_dict: Callable[[Mapping[str, Any]], Any],
    compile_genome: Callable[[Any], Any],
    run_program: Callable[..., Any],
    version: str = "1",
) -> None:
    """Register a trusted IE interpreter adapter; artifacts supply data only.

    The callbacks must come from a trusted Intelligent Emulation installation.
    No module path, callable name or executable source is read from the genome.
    """
    if not isinstance(registry, EvaluatorRegistry):
        raise EmulationGenomeBridgeError("registry must be an EvaluatorRegistry")
    if not all(callable(item) for item in (genome_from_dict, compile_genome, run_program)):
        raise EmulationGenomeBridgeError("trusted genome loader, compiler and runner callbacks are required")

    def evaluate(config: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
        if set(config) != {"genome", "max_steps"}:
            raise EmulationGenomeBridgeError("genome component config fields mismatch")
        if set(inputs) != {"program"}:
            raise EmulationGenomeBridgeError("genome component requires exactly one program input")
        max_steps = config["max_steps"]
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or not 1 <= max_steps <= 4096:
            raise EmulationGenomeBridgeError("genome execution step budget is invalid")

        genome_document = _normalize_genome(config["genome"])
        genome = genome_from_dict(genome_document)
        normalized_genome = genome.to_dict()
        if canonical_bytes(normalized_genome) != canonical_bytes(genome_document):
            raise EmulationGenomeBridgeError("trusted genome loader changed canonical genome data")
        genome_digest = digest(normalized_genome)

        system = compile_genome(genome)
        if (
            getattr(system, "implementation_digest", None) != genome_digest
            or not isinstance(getattr(system, "contract_digest", None), str)
        ):
            raise EmulationGenomeBridgeError("compiled system identity does not match genome identity")

        raw_program = inputs["program"]
        if not isinstance(raw_program, list) or len(raw_program) > max_steps:
            raise EmulationGenomeBridgeError("program must be an array within the declared step budget")
        program = []
        for item in raw_program:
            if not isinstance(item, Mapping) or set(item) != {"operation_id", "inputs"}:
                raise EmulationGenomeBridgeError("program steps require operation_id and inputs")
            operation_id = item["operation_id"]
            arguments = item["inputs"]
            if not isinstance(operation_id, str) or not operation_id:
                raise EmulationGenomeBridgeError("program operation_id must be non-empty text")
            if not isinstance(arguments, Mapping):
                raise EmulationGenomeBridgeError("program operation inputs must be an object")
            program.append((operation_id, dict(arguments)))

        try:
            final_state, receipts = run_program(system, tuple(program), max_steps=max_steps)
        except Exception as exc:
            raise EmulationGenomeBridgeError(
                f"trusted Intelligent Emulation runner failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(final_state.revision, int) or not isinstance(final_state.data, Mapping):
            raise EmulationGenomeBridgeError("runner returned an invalid final state")
        state_data = dict(final_state.data)
        state_digest = digest({"revision": final_state.revision, "data": state_data})
        if getattr(final_state, "state_digest", None) != state_digest:
            raise EmulationGenomeBridgeError("final state digest mismatch")

        serialized_receipts = []
        previous_receipt_digest = ""
        previous_after_digest = digest({
            "revision": 0,
            "data": dict(system.initial_state),
        })
        expected_revision = 0
        for receipt in receipts:
            payload = _receipt_payload(receipt)
            receipt_digest = digest(payload)
            if receipt.receipt_digest != receipt_digest:
                raise EmulationGenomeBridgeError("execution receipt digest mismatch")
            if receipt.previous_receipt_digest != previous_receipt_digest:
                raise EmulationGenomeBridgeError("execution receipt chain is discontinuous")
            if receipt.system_id != system.system_id or receipt.contract_digest != system.contract_digest:
                raise EmulationGenomeBridgeError("execution receipt system identity mismatch")
            if receipt.revision_before != expected_revision or receipt.before_digest != previous_after_digest:
                raise EmulationGenomeBridgeError("execution receipt state lineage mismatch")
            if receipt.committed:
                if (
                    receipt.revision_after != expected_revision + 1
                    or not isinstance(receipt.candidate_digest, str)
                    or len(receipt.candidate_digest) != 64
                    or any(char not in "0123456789abcdef" for char in receipt.candidate_digest)
                ):
                    raise EmulationGenomeBridgeError("committed receipt transition is inconsistent")
            elif receipt.revision_after != expected_revision or receipt.after_digest != receipt.before_digest:
                raise EmulationGenomeBridgeError("rejected receipt must preserve the prior state")
            expected_revision = receipt.revision_after
            previous_receipt_digest = receipt_digest
            previous_after_digest = receipt.after_digest
            serialized_receipts.append({**payload, "receipt_digest": receipt_digest})

        if final_state.revision != expected_revision or state_digest != previous_after_digest:
            if receipts:
                raise EmulationGenomeBridgeError("final state does not match the verified receipt chain")
            if final_state.revision != 0:
                raise EmulationGenomeBridgeError("empty execution must retain the initial revision")

        return {
            "schema": RESULT_SCHEMA,
            "system_id": system.system_id,
            "system_version": system.version,
            "genome_digest": genome_digest,
            "contract_digest": system.contract_digest,
            "state_revision": final_state.revision,
            "state_digest": state_digest,
            "state": state_data,
            "receipts": serialized_receipts,
            "receipt_chain_digest": digest([item["receipt_digest"] for item in serialized_receipts]),
        }

    try:
        registry.register(EVALUATOR_ID, version, evaluate)
    except CompositionError as exc:
        raise EmulationGenomeBridgeError(str(exc)) from exc


__all__ = [
    "GENOME_SCHEMA", "EVALUATOR_ID", "RESULT_SCHEMA",
    "EmulationGenomeBridgeError", "emulation_genome_component",
    "register_emulation_genome_evaluator",
]
