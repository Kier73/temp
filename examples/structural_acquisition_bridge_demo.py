"""Compose Structural Vision's exact polynomial acquisition with FileVisor.

The manifest in this demonstration is synthetic: it maps each logical
action/state query to a distinct byte interval in a fixture address space.
The example validates the cross-repository contracts, not a real-world
semantic mapping from polynomial states to bytes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "Structural-Vision" / "src"))
sys.path.insert(0, str(ROOT / "FileVisor" / "src"))

from filevisor.contracts import ResourceBudget
from filevisor.runtime import LocalFileRangeSource
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_acquisition import minimum_cost_polynomial_acquisitions
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)
from tempsynth.external import source_address_from_descriptor
from tempsynth.structural_acquisition_bridge import (
    build_structural_range_plan, execute_structural_range_plan,
)


def main():
    trace = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "temp-structural-acquisition-bridge",
        "revision": "fixture-1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": [],
    }
    raw = json.dumps(trace, separators=(",", ":")).encode("utf-8")
    ground = DataGround.from_bytes(
        raw, source_id="structural-acquisition-fixture", revision="fixture-1",
    )
    document = PolynomialTraceGroundDocument.from_data_ground(ground)
    identified = document.identify()
    selection = minimum_cost_polynomial_acquisitions(identified.identification)
    if selection is None or not selection.verify() or not selection.recovery_complete:
        raise RuntimeError("fixture polynomial acquisition did not verify rank completion")

    options = selection.selected_options
    manifest = {
        option.name: {
            "byte_start": index * 16,
            "byte_length": 8,
        }
        for index, option in enumerate(options)
    }
    fixture_bytes = bytes(range(256))
    with tempfile.TemporaryDirectory() as directory:
        source_path = Path(directory) / "transition-ranges.bin"
        source_path.write_bytes(fixture_bytes)
        source = LocalFileRangeSource(
            source_path,
            budget=ResourceBudget(
                max_bytes=8,
                max_total_bytes=max(8, len(options) * 8),
                max_requests=max(1, len(options)),
                max_memory_bytes=8,
                timeout_seconds=10,
            ),
        )
        descriptor = source.describe()
        address = source_address_from_descriptor(descriptor.locator, descriptor)
        plan = build_structural_range_plan(
            selection, address, manifest,
            max_bytes=max(8, len(options) * 8),
            max_reads=max(1, len(options)),
        )
        execution = execute_structural_range_plan(
            plan, address, descriptor, source,
        )
        result = {
            "selection_complete": selection.recovery_complete,
            "selection_verified": selection.verify(),
            "selection_optimality_scope": selection.to_dict()["optimality_scope"],
            "selected_logical_queries": list(selection.selected_names),
            "selected_range_count": len(plan.entries),
            "total_bytes": plan.total_bytes,
            "revision_strength": address.revision_strength,
            "execution": execution.to_dict(),
            "manifest_status": "synthetic-fixture-mapping-not-semantic-source-index",
        }
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as stream:
                stream.write("# Structural acquisition bridge\n\n")
                stream.write(f"- Verified rank-complete queries: {len(options)}\n")
                stream.write(f"- FileVisor range reads: {len(execution.receipts)}\n")
                stream.write(f"- Total fixture bytes: {execution.bytes_transferred}\n")
                stream.write("- Mapping: synthetic fixture, not semantic source indexing.\n")
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
