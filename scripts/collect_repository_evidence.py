"""Collect a read-only cross-repository GitHub Actions evidence snapshot."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tempsynth.github_actions_coordinator import (
    CoordinatorError, collect_repository_evidence, snapshot_json,
)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        type=Path,
        default=root / "config" / "repository-coordination-targets.json",
        help="JSON file containing a repositories array",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("repository-evidence-snapshot.json"),
        help="snapshot output path (default: repository-evidence-snapshot.json)",
    )
    parser.add_argument("--per-page", type=int, default=100)
    args = parser.parse_args(argv)

    try:
        target_data = json.loads(args.targets.read_text(encoding="utf-8"))
        repositories = target_data["repositories"]
        snapshot = collect_repository_evidence(
            repositories,
            token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
            per_page=args.per_page,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(snapshot_json(snapshot), encoding="utf-8")
    except (OSError, KeyError, TypeError, json.JSONDecodeError, CoordinatorError) as exc:
        print(f"evidence collection failed: {exc}", file=sys.stderr)
        return 2

    print(
        "Evidence snapshot: "
        f"{snapshot['receipt_count']} receipts, "
        f"{snapshot['anomaly_count']} anomalies, "
        f"fingerprint={snapshot['fingerprint']}"
    )
    # A fully written snapshot with zero receipts is still a valid collection
    # result: anomalies must be uploaded and inspected, not hidden by failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
