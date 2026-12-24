"""Demonstrate external source bytes interpreted without a retained corpus."""
import hashlib

from tempsynth.external import (
    InterpreterRegistry, SourceRef, SourceSnapshot, interpret,
    register_core_interpreters,
)
from tempsynth.planning import execute_interpreter_plan, search_interpreter_plans



def main():
    # This is an ephemeral fixture standing in for a remote address space.
    payload = b'{"objects":[{"id":"a","kind":"signal"},{"id":"b","kind":"response"}]}'
    source = SourceSnapshot(SourceRef(
        locator="fixture://laboratory/observation/17",
        revision="fixture-revision-17",
        sha256=hashlib.sha256(payload).hexdigest(),
        byte_length=len(payload),
        media_type="application/json",
    ), payload)
    registry = InterpreterRegistry()
    register_core_interpreters(registry)
    search = search_interpreter_plans(
        registry, "bytes", "json", max_depth=4,
        max_plans=8, max_expansions=128,
    )
    plan = search.plans[0]
    result = execute_interpreter_plan(source, plan, registry)
    print({
        "source_fingerprint": result.source.fingerprint,
        "interpreter_steps": len(result.receipts),
        "candidate_plans": len(search.plans),
        "selected_plan_fingerprint": plan.fingerprint,
        "registry_fingerprint": search.registry_fingerprint,
        "interpreted_keys": sorted(result.value),
        "interpretation_fingerprint": result.fingerprint,
        "retained_source_bytes": 0,
    })


if __name__ == "__main__":
    main()
