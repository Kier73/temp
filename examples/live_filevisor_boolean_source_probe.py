"""Live read-only FileVisor → TEMP source-grounding probe.

The URL is pinned to an immutable Git commit. This intentionally exercises the
real DNS, TLS, HTTP HEAD, byte-range, and revision-observation path.
"""
from __future__ import annotations

import json

from filevisor.http_range import RemoteHTTPSource
from filevisor.contracts import ResourceBudget
from tempsynth.boolean_source import synthesize_boolean_source_adaptive

URL = (
    "https://raw.githubusercontent.com/Kier73/temp/"
    "20edcdae16a25dfb5ace92d2f14c008d2009616f/"
    "fixtures/nonlinear-three-bit.tbool"
)

source = RemoteHTTPSource(
    URL,
    allowed_hosts={"raw.githubusercontent.com"},
    budget=ResourceBudget(max_requests=16, max_total_bytes=4096),
)
envelope = synthesize_boolean_source_adaptive(
    source,
    URL,
    grammar_ladder=(
        {"max_nodes": 3, "max_expressions": 128},
        {"max_nodes": 5, "max_expressions": 512},
    ),
)
assert envelope["verification"]["all_domain_states_observed"]
assert envelope["verification"]["heldout_passed"]
assert len(envelope["training_receipts"]) + len(envelope["heldout_receipts"]) == 8
assert len(envelope["heldout_receipts"]) > 0
assert envelope["source"]["revision_strength"] in ("strong", "weak")
assert envelope["search"]["grammar_ladder"][0]["outcome"] == "refuted_by_observation"
assert envelope["search"]["grammar_ladder"][-1]["outcome"] == "identified_and_heldout_passed"

print(json.dumps({
    "result": "PASS",
    "source_revision": envelope["source"]["revision"],
    "revision_strength": envelope["source"]["revision_strength"],
    "source_address_fingerprint": envelope["source"]["address_fingerprint"],
    "envelope_fingerprint": envelope["envelope_fingerprint"],
    "grammar_ladder": envelope["search"]["grammar_ladder"],
    "training_observations": len(envelope["training_receipts"]),
    "heldout_observations": len(envelope["heldout_receipts"]),
    "range_requests": source.range_read_count,
    "http_requests": source.request_count,
    "bytes_transferred": source.bytes_transferred,
}, sort_keys=True))

# Trigger the pinned live-source probe after the import-path correction.
