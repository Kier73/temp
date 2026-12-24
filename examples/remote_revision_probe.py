"""Probe revision semantics and byte-range support on an immutable raw GitHub URL."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource
from tempsynth.external import source_address_from_descriptor, snapshot_from_range_observation


COMMIT = "b093e71ac0a4e8c9cac99f94380d385819c4fe87"
URL = (
    "https://raw.githubusercontent.com/Kier73/temp/"
    + COMMIT
    + "/fixtures/polynomial_transitions.jsonl"
)
RANGE_LENGTH = 55


def main():
    source = RemoteHTTPSource(
        URL,
        allowed_hosts={"raw.githubusercontent.com"},
        budget=ResourceBudget(
            max_bytes=RANGE_LENGTH,
            max_total_bytes=RANGE_LENGTH * 2,
            max_requests=3,
            max_memory_bytes=RANGE_LENGTH,
            timeout_seconds=60,
        ),
    )
    descriptor = source.describe()
    if not isinstance(descriptor.size, int) or descriptor.size < RANGE_LENGTH:
        raise RuntimeError("remote source did not expose a usable object size")
    address = source_address_from_descriptor(URL, descriptor)

    observations = [
        source.read_range(0, RANGE_LENGTH),
    ]
    second_read_policy = "single_read_unknown_revision"
    if descriptor.revision_strength in ("strong", "weak") and descriptor.size >= RANGE_LENGTH * 2:
        observations.append(source.read_range(descriptor.size - RANGE_LENGTH, RANGE_LENGTH))
        second_read_policy = "second_range_allowed_by_revision_validator"

    ranges = []
    for observation in observations:
        if observation.revision_id != descriptor.revision_id:
            raise RuntimeError("range response revision differs from source descriptor")
        snapshot = snapshot_from_range_observation(
            URL, descriptor.revision_id,
            descriptor.media_type or "application/octet-stream",
            observation,
            revision_strength=descriptor.revision_strength,
        )
        if snapshot.reference.address_fingerprint != address.fingerprint:
            raise RuntimeError("range content is not bound to described source address")
        ranges.append({
            "start": observation.start,
            "end": observation.end,
            "byte_length": len(observation.data),
            "sha256": hashlib.sha256(observation.data).hexdigest(),
            "source_content_fingerprint": snapshot.reference.content_fingerprint,
            "source_ref_fingerprint": snapshot.reference.fingerprint,
        })

    receipt = {
        "schema": "tempsynth.remote-revision-probe.v1",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "immutable_url_commit": COMMIT,
        "source_address": {
            "locator": URL,
            "revision_id": descriptor.revision_id,
            "revision_strength": descriptor.revision_strength,
            "object_size": descriptor.size,
            "media_type": descriptor.media_type,
            "fingerprint": address.fingerprint,
        },
        "second_read_policy": second_read_policy,
        "ranges": ranges,
        "transport": {
            "requests": source.request_count,
            "range_reads": source.range_read_count,
            "bytes_transferred": source.bytes_transferred,
            "max_bytes_per_read": RANGE_LENGTH,
        },
        "raw_source_body_retained": False,
        "conclusion": (
            "validator-backed-multiple-ranges"
            if len(observations) > 1
            else "range-supported-but-revision-validator-unknown"
        ),
    }
    Path("remote-revision-probe-receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# Remote revision-addressability probe\n\n")
            stream.write(f"- Revision strength: `{descriptor.revision_strength}`\n")
            stream.write(f"- Range reads: {len(observations)}\n")
            stream.write(f"- Bytes transferred: {source.bytes_transferred}\n")
            stream.write(f"- Result: `{receipt['conclusion']}`\n")
    print(json.dumps({
        "revision_strength": descriptor.revision_strength,
        "range_reads": len(observations),
        "bytes_transferred": source.bytes_transferred,
        "conclusion": receipt["conclusion"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
