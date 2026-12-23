"""Demonstrate external source bytes interpreted without a retained corpus."""
import hashlib

from tempsynth.external import (
    InterpreterRegistry, SourceRef, SourceSnapshot, interpret,
    register_core_interpreters,
)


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
    result = interpret(source, (
        ("utf8.decode.strict", {}),
        ("json.parse.strict", {}),
    ), registry)
    print({
        "source_fingerprint": result.source.fingerprint,
        "interpreter_steps": len(result.receipts),
        "interpreted_keys": sorted(result.value),
        "interpretation_fingerprint": result.fingerprint,
        "retained_source_bytes": 0,
    })


if __name__ == "__main__":
    main()
