from __future__ import annotations

"""Experimental byte n-gram over typed source-artifact metadata.

This deliberately excludes source file bodies. It trains on the exchange's
structured operation, interface, invariant, test-evidence and workflow-pin
summaries, with the same repository-disjoint train/validation/challenge split.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.train_exchange_byte_lm import (
    EXTERNAL_REPOSITORY_ROLES,
    SPLITS,
    _deduplicate_documents,
    _fit_and_select,
    _split_for_repository,
    _write_json,
    load_exchange_corpus,
)
from tempsynth.byte_ngram import ByteNGramModel


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _bounded_text(value: Any, limit: int = 384) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def source_artifact_text(observation: dict[str, Any], artifact: dict[str, Any]) -> bytes:
    """Render only typed structural metadata; never read or embed source file bodies."""
    repository = observation["repository"]
    role = observation.get("repository_role", "unknown")
    upstream = observation.get("upstream_repository", "unknown")
    lines = [
        "SOURCE_ARTIFACT_STRUCTURE",
        "INTERPRETATION=STATIC_METADATA_ONLY",
        f"REPOSITORY={repository}",
        f"REPOSITORY_ROLE={role}",
        f"UPSTREAM_REPOSITORY={upstream}",
        f"ARTIFACT_PATH={artifact.get('path', '')}",
        f"ARTIFACT_KIND={artifact.get('artifact_kind', 'unknown')}",
    ]

    for schema_id in sorted(set(artifact.get("schema_ids", []))):
        lines.append(f"SCHEMA_ID={schema_id}")

    for operation in sorted(artifact.get("operations", []), key=lambda item: (item.get("name", ""), item.get("line", 0))):
        parameters = ",".join(
            f"{item.get('name', '?')}:{item.get('annotation', 'unknown')}"
            for item in operation.get("parameters", [])
        )
        lines.append(
            f"OPERATION={operation.get('name', '?')}({parameters})"
            f"->{operation.get('return_annotation', 'unknown')}"
            f";ASYNC={str(bool(operation.get('async', False))).lower()}"
            f";STATUS={operation.get('source_status', 'unknown')}"
        )
        doc = _bounded_text(operation.get("docstring_excerpt"))
        if doc:
            lines.append(f"OPERATION_DOC={doc}")

    for invariant in sorted(artifact.get("invariants", []), key=lambda item: (item.get("line", 0), item.get("kind", ""))):
        lines.append(
            f"INVARIANT={invariant.get('kind', 'unknown')}:"
            f"{_bounded_text(invariant.get('expression'), 512)}"
            f";STATUS={invariant.get('source_status', 'unknown')}"
        )

    for interface in sorted(artifact.get("interfaces", []), key=lambda item: (item.get("name", ""), item.get("line", 0))):
        fields = ",".join(
            f"{item.get('name', '?')}:{item.get('annotation', 'unknown')}"
            for item in interface.get("field_types", [])
        )
        lines.append(
            f"INTERFACE={interface.get('name', '?')}"
            f";KINDS={','.join(interface.get('interface_kind', []))}"
            f";FIELDS={fields}"
            f";REQUIRED={','.join(interface.get('required', []))}"
            f";STATUS={interface.get('source_status', 'unknown')}"
        )

    for test in sorted(artifact.get("test_evidence", []), key=lambda item: (item.get("line", 0), item.get("test_name", ""))):
        lines.append(
            f"TEST_EVIDENCE={test.get('test_name', 'unknown')}"
            f";ASSERTIONS={test.get('assertion_count', 0)}"
            f";STATUS={test.get('source_status', 'unknown')}"
        )

    for pin in sorted(artifact.get("workflow_pins", []), key=lambda item: item.get("workflow_path", "")):
        lines.append(
            f"WORKFLOW_PIN={pin.get('workflow_path', '')}"
            f";REF={pin.get('pinned_ref', '')}"
            f";STATUS={pin.get('source_status', 'unknown')}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_source_artifact_corpus(
    observations: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    partitions: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    manifest_records = []
    raw_counts = {name: 0 for name in SPLITS}
    operation_counts = {name: 0 for name in SPLITS}
    invariant_counts = {name: 0 for name in SPLITS}
    test_counts = {name: 0 for name in SPLITS}

    for observation in sorted(observations, key=lambda item: item["repository"]):
        repository = observation["repository"]
        split = _split_for_repository(repository)
        if observation.get("status") != "observed" or observation.get("visibility") != "public":
            raise ValueError(f"source-artifact observation is not public and observed: {repository}")
        source_artifacts = observation.get("source_artifacts") or {}
        for artifact in sorted(source_artifacts.get("files", []), key=lambda item: item.get("path", "")):
            path = artifact.get("path")
            artifact_digest = artifact.get("artifact_digest")
            if not isinstance(path, str) or not path or not isinstance(artifact_digest, str):
                raise ValueError(f"source-artifact identity is incomplete: {repository}")
            content = source_artifact_text(observation, artifact)
            content_digest = hashlib.sha256(content).hexdigest()
            partitions[split].append({
                "document_id": f"source-artifact:{repository}:{path}:{content_digest[:16]}",
                "repository": repository,
                "repository_role": observation.get("repository_role"),
                "upstream_repository": observation.get("upstream_repository"),
                "split": split,
                "path": path,
                "artifact_kind": artifact.get("artifact_kind"),
                "artifact_digest": artifact_digest,
                "content_sha256": content_digest,
                "content": content,
            })
            raw_counts[split] += 1
            operation_counts[split] += len(artifact.get("operations", []))
            invariant_counts[split] += len(artifact.get("invariants", []))
            test_counts[split] += len(artifact.get("test_evidence", []))
            manifest_records.append({
                "repository": repository,
                "repository_role": observation.get("repository_role"),
                "split": split,
                "path": path,
                "artifact_kind": artifact.get("artifact_kind"),
                "artifact_digest": artifact_digest,
                "content_sha256": content_digest,
                "operations": len(artifact.get("operations", [])),
                "invariants": len(artifact.get("invariants", [])),
                "interfaces": len(artifact.get("interfaces", [])),
                "test_evidence": len(artifact.get("test_evidence", [])),
            })

    for split in partitions:
        partitions[split] = _deduplicate_documents(partitions[split])
        if not partitions[split]:
            raise ValueError(f"source-artifact corpus partition is empty: {split}")

    for split in ("train", "validation"):
        if any(item["repository"] in EXTERNAL_REPOSITORY_ROLES for item in partitions[split]):
            raise ValueError("external research/capability repositories must remain challenge-only")

    manifest = {
        "schema": "tempsynth.source-artifact-corpus-manifest.v1",
        "source_artifact_summaries_only": True,
        "source_file_bodies_included": False,
        "external_repository_roles": dict(EXTERNAL_REPOSITORY_ROLES),
        "split_repositories": {name: list(repositories) for name, repositories in SPLITS.items()},
        "counts": {
            "raw_documents": raw_counts,
            "deduplicated_documents": {name: len(items) for name, items in partitions.items()},
            "operations": operation_counts,
            "invariants": invariant_counts,
            "test_evidence": test_counts,
            "bytes": {name: sum(len(item["content"]) for item in items) for name, items in partitions.items()},
        },
        "documents": sorted(manifest_records, key=lambda item: (item["repository"], item["path"])),
    }
    manifest["manifest_sha256"] = hashlib.sha256(_canonical(manifest)).hexdigest()
    return manifest, partitions


def _heldout_summary(model: ByteNGramModel, documents: dict[str, bytes]) -> dict[str, Any]:
    baseline = math.log2(258)
    rows = {
        name: {
            "byte_count": len(content),
            "bits_per_token": model.bits_per_token(content),
            "perplexity": 2.0 ** model.bits_per_token(content),
        }
        for name, content in documents.items()
    }
    token_count = sum(row["byte_count"] + 1 for row in rows.values())
    weighted = sum(row["bits_per_token"] * (row["byte_count"] + 1) for row in rows.values()) / token_count
    return {
        "documents": rows,
        "weighted_bits_per_token": weighted,
        "uniform_bits_per_token": baseline,
        "delta_bits_per_token_vs_uniform": weighted - baseline,
        "aggregate_better_than_uniform": weighted < baseline,
        "interpretation_status": "challenge_diagnostic_only",
    }


def compare_generalization(evaluation: dict[str, dict[str, dict]]) -> dict[str, Any]:
    """Compare higher-order candidate/promoted models with their own unigram baselines."""
    comparisons = {}
    for corpus_name, variants in evaluation.items():
        candidate = variants["candidate"]["weighted_bits_per_token"]
        promoted = variants["promoted"]["weighted_bits_per_token"]
        unigram = variants["unigram"]["weighted_bits_per_token"]
        candidate_delta = candidate - unigram
        promoted_delta = promoted - unigram
        comparisons[corpus_name] = {
            "candidate_minus_unigram_bits_per_token": candidate_delta,
            "promoted_minus_unigram_bits_per_token": promoted_delta,
            "candidate_beats_unigram": candidate_delta < 0,
            "promoted_beats_unigram": promoted_delta < 0,
            "interpretation_status": (
                "higher_order_model_underperforms_unigram_on_external_holdout"
                if promoted_delta > 0
                else "higher_order_model_beats_unigram_on_external_holdout"
            ),
        }
    return comparisons


def run_experiment(exchange_dir: Path, intelligent_emulation_dir: Path, output_dir: Path) -> dict[str, Any]:
    exchange_manifest, corpora = load_exchange_corpus(exchange_dir)
    observations = json.loads((exchange_dir / "observations.json").read_text(encoding="utf-8"))
    source_manifest, source_partitions = build_source_artifact_corpus(observations)
    corpora["source_artifact"] = source_partitions

    heldout_documents = {
        "repository_readme": (intelligent_emulation_dir / "README.md").read_bytes(),
        "byte_language_implementation": (
            intelligent_emulation_dir / "intelligent_emulation" / "byte_language.py"
        ).read_bytes(),
        "emulation_tests": (
            intelligent_emulation_dir / "tests" / "test_emulation_v2.py"
        ).read_bytes(),
        "boolean_adapter_tests": (
            intelligent_emulation_dir / "tests" / "test_boolean_model_adapter.py"
        ).read_bytes(),
        "temp_live_bridge_tests": (
            intelligent_emulation_dir / "tests" / "test_temp_live_bridge.py"
        ).read_bytes(),
    }
    if not all(heldout_documents.values()):
        raise ValueError("an Intelligent Emulation held-out document is empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "source-artifact-corpus-manifest.json", source_manifest)
    results: dict[str, Any] = {}
    models: dict[str, dict[str, ByteNGramModel]] = {}

    for corpus_name, partitions in corpora.items():
        result, candidate, promoted = _fit_and_select(corpus_name, partitions)
        results[corpus_name] = result
        models[corpus_name] = {"candidate": candidate, "promoted": promoted}
        _write_json(output_dir / f"{corpus_name}-candidate.json", candidate.manifest())
        _write_json(output_dir / f"{corpus_name}-model.json", promoted.manifest())
        unigram = ByteNGramModel.train(
            [item["content"] for item in partitions["train"]],
            order=0,
        )
        models[corpus_name]["unigram"] = unigram

    evaluation = {}
    for corpus_name, variants in models.items():
        evaluation[corpus_name] = {
            variant: _heldout_summary(model, heldout_documents)
            for variant, model in variants.items()
        }

    generalization = compare_generalization(evaluation)
    receipt = {
        "schema": "tempsynth.source-artifact-byte-lm-experiment.v1",
        "status": "completed",
        "source_exchange_run": exchange_manifest["source_run"],
        "input_artifact_digest": exchange_manifest["input_artifact_digest"],
        "peer_count": exchange_manifest["counts"]["observations"],
        "directed_exchange_count": exchange_manifest["counts"]["directed_exchanges"],
        "source_artifact_corpus": source_manifest,
        "corpora": results,
        "intelligent_emulation_heldout": evaluation,
        "cross_repository_generalization": generalization,
        "heldout_file_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in heldout_documents.items()
        },
        "claim_boundary": (
            "Source-artifact model training uses typed structural metadata summaries only, "
            "not source file bodies. Held-out I.E. scores are challenge diagnostics, not "
            "semantic correctness or proof of generalization."
        ),
    }
    receipt["receipt_sha256"] = hashlib.sha256(_canonical(receipt)).hexdigest()
    _write_json(output_dir / "source-artifact-byte-lm-experiment.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange-dir", type=Path, required=True)
    parser.add_argument("--intelligent-emulation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_experiment(args.exchange_dir, args.intelligent_emulation_dir, args.output_dir)
    print(json.dumps({
        "status": receipt["status"],
        "source_documents": receipt["source_artifact_corpus"]["counts"],
        "promotions": {
            name: {
                "promotion": result["promotion"],
                "selected_order": result["selected_order_by_validation_only"],
                "promoted_order": result["promoted_order"],
                "validation_gain": result["validation_gain_fraction_vs_unigram"],
                "challenge_guard_ratio": result["challenge_guard_ratio_vs_unigram"],
            }
            for name, result in receipt["corpora"].items()
        },
        "heldout_weighted_bits_per_token": {
            name: {
                variant: metrics["weighted_bits_per_token"]
                for variant, metrics in variants.items()
            }
            for name, variants in receipt["intelligent_emulation_heldout"].items()
        },
        "candidate_vs_unigram": receipt["cross_repository_generalization"],
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
