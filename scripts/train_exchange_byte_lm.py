#!/usr/bin/env python3
"""Train CPU byte-level language baselines from one repository-exchange epoch.

The README corpus and the generated peer-exchange corpus are kept separate.
Exchange messages are explicitly tagged as lexical candidates, never as verified
semantic labels. The role-aware 28-peer schema keeps external research/capability
repositories in the challenge partition only. Full paper abstracts, formal proof
source files, and REA analysis records are deliberately excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from tempsynth.byte_ngram import ByteNGramModel, train_byte_ngram

SCHEMA = "tempsynth.exchange-byte-lm-training.v2"
SPLITS = {
    "train": (
        "Kier73/The-Virtual-Layer",
        "Kier73/E-CPU",
        "Kier73/R-CPU",
        "Kier73/VL-K",
        "Kier73/VL-I",
        "Kier73/VL-64",
        "Kier73/Virtual-Ground-Interpreter",
        "Kier73/vDNA-Lang",
        "Kier73/VLD-Genomic-Algebra",
        "Kier73/FileVisor",
        "Kier73/Structural-Vision",
        "Kier73/Algosolve",
        "Kier73/I_Star",
        "Kier73/S.A.V.C.E",
        "Kier73/In-Formation-Space",
    ),
    "validation": (
        "Kier73/Navigable-Compute",
        "Kier73/Virtual-Layer-Dynamics",
        "Kier73/P-NP",
        "Kier73/VL-Math",
    ),
    "challenge": (
        "Kier73/Virtual-Layer-Observer",
        "Kier73/V.I.P",
        "Kier73/temp",
        "Kier73/Intelligent-Emulation",
        "Kier73/Agent-Improv",
        "Kier73/formal-papers",
        "Kier73/math",
        "Kier73/formal-math",
        "Kier73/rea",
    ),
}
EXPECTED_REPOSITORY_COUNT = 28
EXTERNAL_REPOSITORY_ROLES = {
    "Kier73/math": "mathematical_research_corpus",
    "Kier73/formal-math": "formalized_mathematics",
    "Kier73/formal-papers": "formalized_papers_and_shared_library",
    "Kier73/rea": "software_reverse_engineering_capability",
}
EXTERNAL_REPOSITORY_UPSTREAMS = {
    "Kier73/math": "openai/math",
    "Kier73/formal-math": "anthropics/formal-math",
    "Kier73/formal-papers": "google-deepmind/formal-papers",
    "Kier73/rea": "morluto/rea",
}
ORDERS = (0, 1, 2, 3, 4)


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _artifact_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for name in ("summary.json", "observations.json", "exchanges.json"):
        raw = (directory / name).read_bytes()
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(2, "big"))
        digest.update(encoded_name)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _split_for_repository(repository: str) -> str:
    for split, repositories in SPLITS.items():
        if repository in repositories:
            return split
    raise ValueError(f"repository is not assigned to a split: {repository}")


def _deduplicate_documents(documents: list[dict]) -> list[dict]:
    seen: set[str] = set()
    result = []
    for document in documents:
        digest = hashlib.sha256(document["content"]).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        result.append({**document, "content_sha256": digest})
    return result


def load_exchange_corpus(exchange_dir: Path) -> tuple[dict, dict]:
    summary = json.loads((exchange_dir / "summary.json").read_text(encoding="utf-8"))
    observations = json.loads((exchange_dir / "observations.json").read_text(encoding="utf-8"))
    exchanges = json.loads((exchange_dir / "exchanges.json").read_text(encoding="utf-8"))

    if summary.get("schema") != "kier73.repository-exchange/0.3":
        raise ValueError("unsupported repository-exchange schema; role-aware 0.3 required")
    expected_repositories = {repo for repositories in SPLITS.values() for repo in repositories}
    expected_peer_count = len(expected_repositories)
    if expected_peer_count != EXPECTED_REPOSITORY_COUNT:
        raise ValueError("training split definition has an unexpected repository count")
    if (
        summary.get("observed_public_peers") != expected_peer_count
        or summary.get("peer_count") != expected_peer_count
        or len(observations) != expected_peer_count
    ):
        raise ValueError(f"incomplete {expected_peer_count}-repository observation set")
    if summary.get("directed_exchange_count") != len(exchanges):
        raise ValueError("exchange count does not match summary")
    if summary.get("unavailable_peers") != 0 or summary.get("withheld_private_or_unknown_peers") != 0:
        raise ValueError("repository exchange is incomplete")
    boundary = summary.get("claim_boundary", "")
    if "unverified" not in boundary.lower() or "lexical candidates" not in boundary.lower():
        raise ValueError("exchange claim boundary is missing or weakened")

    observed_repositories = {item.get("repository") for item in observations}
    if observed_repositories != expected_repositories:
        raise ValueError("observed repositories do not match the declared split")

    readme_documents: dict[str, list[dict]] = {name: [] for name in SPLITS}
    observation_manifest = []
    role_by_repository: dict[str, str] = {}
    for observation in sorted(observations, key=lambda item: item["repository"]):
        repository = observation["repository"]
        split = _split_for_repository(repository)
        if observation.get("status") != "observed" or observation.get("visibility") != "public":
            raise ValueError(f"repository observation is not public and observed: {repository}")
        role = observation.get("repository_role")
        expected_role = EXTERNAL_REPOSITORY_ROLES.get(repository, "virtual_layer_project")
        if role != expected_role:
            raise ValueError(f"repository role mismatch for {repository}: expected {expected_role}")
        upstream = observation.get("upstream_repository")
        if not isinstance(upstream, str) or not upstream:
            raise ValueError(f"upstream repository identity missing: {repository}")
        is_fork = observation.get("is_fork")
        if type(is_fork) is not bool:
            raise ValueError(f"fork status missing or invalid: {repository}")
        license_spdx_id = observation.get("license_spdx_id")
        if license_spdx_id is not None and not isinstance(license_spdx_id, str):
            raise ValueError(f"license identifier is invalid: {repository}")
        expected_upstream = EXTERNAL_REPOSITORY_UPSTREAMS.get(repository)
        if expected_upstream is not None:
            if upstream != expected_upstream:
                raise ValueError(f"external upstream identity mismatch: {repository}")
            if not is_fork or not license_spdx_id:
                raise ValueError(f"external peer lacks fork or license provenance: {repository}")
        role_by_repository[repository] = role
        excerpt = observation.get("readme_excerpt")
        if not isinstance(excerpt, str) or not excerpt:
            raise ValueError(f"README excerpt missing: {repository}")
        prefix = (
            f"REPOSITORY={repository}\n"
            f"REPOSITORY_ROLE={role}\n"
            f"UPSTREAM_REPOSITORY={upstream}\n"
            f"IS_FORK={str(is_fork).lower()}\n"
            f"LICENSE_SPDX_ID={license_spdx_id or 'unknown'}\n"
            "TYPE=README_EXCERPT\n"
        ).encode("utf-8")
        content = prefix + excerpt.encode("utf-8") + b"\n"
        readme_documents[split].append({
            "document_id": f"readme:{repository}",
            "repository": repository,
            "repository_role": role,
            "upstream_repository": upstream,
            "is_fork": is_fork,
            "license_spdx_id": license_spdx_id,
            "split": split,
            "content": content,
            "observation_digest": observation["observation_digest"],
            "readme_sha256": observation["readme_sha256"],
            "excerpt_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            "observed_at": observation["observed_at"],
        })
        recent = observation.get("recent_commits", [])
        observation_manifest.append({
            "repository": repository,
            "repository_role": role,
            "upstream_repository": upstream,
            "is_fork": is_fork,
            "license_spdx_id": license_spdx_id,
            "split": split,
            "observation_digest": observation["observation_digest"],
            "readme_sha256": observation["readme_sha256"],
            "excerpt_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            "observed_head_commit": recent[0].get("sha") if recent else None,
        })

    exchange_documents: dict[str, list[dict]] = {name: [] for name in SPLITS}
    exchange_manifest = []
    seen_pairs = set()
    for exchange in sorted(exchanges, key=lambda item: (item["source"], item["recipient"])):
        source = exchange["source"]
        recipient = exchange["recipient"]
        pair = (source, recipient)
        if pair in seen_pairs or source == recipient:
            raise ValueError("duplicate or self-directed peer exchange")
        seen_pairs.add(pair)
        source_split = _split_for_repository(source)
        recipient_split = _split_for_repository(recipient)
        source_role = exchange.get("source_role")
        recipient_role = exchange.get("recipient_role")
        if source_role != role_by_repository[source] or recipient_role != role_by_repository[recipient]:
            raise ValueError("exchange role metadata does not match repository observations")
        if source_split != recipient_split:
            continue
        if exchange.get("interpretation_status") != "lexical_candidate_only":
            raise ValueError("exchange message is not explicitly marked candidate-only")
        shared = " ".join(exchange.get("shared_terms", []))
        source_terms = " ".join(exchange.get("source_distinct_terms", []))
        recipient_terms = " ".join(exchange.get("recipient_distinct_terms", []))
        similarity = float(exchange.get("jaccard_similarity", 0.0))
        message = (
            "EXCHANGE_MESSAGE\n"
            "INTERPRETATION=LEXICAL_CANDIDATE_ONLY\n"
            f"FROM={source}\n"
            f"FROM_ROLE={source_role}\n"
            f"TO={recipient}\n"
            f"TO_ROLE={recipient_role}\n"
            f"SHARED_TERMS={shared}\n"
            f"SOURCE_DISTINCT_TERMS={source_terms}\n"
            f"RECIPIENT_DISTINCT_TERMS={recipient_terms}\n"
            f"JACCARD_SIMILARITY={similarity:.6f}\n"
            f"SIGNAL={exchange.get('signal', '')}\n"
        ).encode("utf-8")
        exchange_documents[source_split].append({
            "document_id": f"exchange:{exchange['exchange_digest']}",
            "source": source,
            "source_role": source_role,
            "recipient": recipient,
            "recipient_role": recipient_role,
            "split": source_split,
            "content": message,
            "exchange_digest": exchange["exchange_digest"],
            "interpretation_status": "lexical_candidate_only",
        })
        exchange_manifest.append({
            "exchange_digest": exchange["exchange_digest"],
            "source": source,
            "source_role": source_role,
            "recipient": recipient,
            "recipient_role": recipient_role,
            "split": source_split,
            "interpretation_status": "lexical_candidate_only",
        })

    expected_pairs = expected_peer_count * (expected_peer_count - 1)
    if len(seen_pairs) != expected_pairs:
        raise ValueError(f"expected {expected_pairs} directed peer pairs, observed {len(seen_pairs)}")

    for split in SPLITS:
        readme_documents[split] = _deduplicate_documents(readme_documents[split])
        exchange_documents[split] = _deduplicate_documents(exchange_documents[split])
        if not readme_documents[split] or not exchange_documents[split]:
            raise ValueError(f"empty corpus partition: {split}")

    source_manifest = {
        "schema": "tempsynth.exchange-corpus-manifest.v2",
        "source_exchange_schema": summary["schema"],
        "source_run": summary["execution"],
        "summary_digest": summary["summary_digest"],
        "claim_boundary": boundary,
        "external_repository_metadata_included": True,
        "external_repository_metadata_split": "challenge",
        "external_repository_roles": dict(EXTERNAL_REPOSITORY_ROLES),
        "external_repository_upstreams": dict(EXTERNAL_REPOSITORY_UPSTREAMS),
        "external_paper_abstracts_included": False,
        "external_formalization_source_files_included": False,
        "rea_analysis_evidence_included": False,
        "external_content_policy": (
            "External peers contribute repository metadata, README excerpts and lexical candidate messages "
            "to challenge only; full papers, formal proof sources and REA analysis records are excluded."
        ),
        "split_repositories": {name: list(repositories) for name, repositories in SPLITS.items()},
        "observations": observation_manifest,
        "exchange_messages": exchange_manifest,
        "counts": {
            "observations": len(observations),
            "directed_exchanges": len(exchanges),
            "readme_documents": {name: len(docs) for name, docs in readme_documents.items()},
            "exchange_documents": {name: len(docs) for name, docs in exchange_documents.items()},
            "readme_bytes": {name: sum(len(doc["content"]) for doc in docs)
                             for name, docs in readme_documents.items()},
            "exchange_bytes": {name: sum(len(doc["content"]) for doc in docs)
                               for name, docs in exchange_documents.items()},
        },
    }
    source_manifest["input_artifact_digest"] = _artifact_digest(exchange_dir)
    source_manifest["corpus_manifest_digest"] = hashlib.sha256(_json_bytes(source_manifest)).hexdigest()

    corpora = {
        "readme": readme_documents,
        "exchange": exchange_documents,
    }
    return source_manifest, corpora


def _fit_and_select(corpus_name: str, partitions: dict[str, list[dict]]) -> tuple[dict, ByteNGramModel]:
    train_documents = [item["content"] for item in partitions["train"]]
    validation_documents = [item["content"] for item in partitions["validation"]]
    challenge_documents = [item["content"] for item in partitions["challenge"]]

    candidates = {}
    for order in ORDERS:
        model = train_byte_ngram(train_documents, order=order)
        candidates[order] = {
            "model": model,
            "validation": model.evaluate(validation_documents),
        }
    selected_order = min(
        ORDERS,
        key=lambda order: (candidates[order]["validation"]["bits_per_token"], order),
    )
    baseline = candidates[0]["model"]
    selected = candidates[selected_order]["model"]
    baseline_challenge = baseline.evaluate(challenge_documents)
    selected_challenge = selected.evaluate(challenge_documents)
    baseline_validation = candidates[0]["validation"]["bits_per_token"]
    selected_validation = candidates[selected_order]["validation"]["bits_per_token"]
    validation_gain = (
        (baseline_validation - selected_validation) / baseline_validation
        if baseline_validation > 0 else 0.0
    )
    challenge_ratio = (
        selected_challenge["bits_per_token"] / baseline_challenge["bits_per_token"]
        if baseline_challenge["bits_per_token"] > 0 else 1.0
    )
    accepted = (
        selected_order > 0 and
        validation_gain >= 0.005 and
        challenge_ratio <= 1.05
    )
    promoted = selected if accepted else baseline

    result = {
        "corpus": corpus_name,
        "algorithm": "integer-count variable-order byte n-gram with rational additive smoothing",
        "candidate_orders": list(ORDERS),
        "candidate_validation": {
            str(order): candidates[order]["validation"] for order in ORDERS
        },
        "selected_order_by_validation_only": selected_order,
        "validation_gain_fraction_vs_unigram": validation_gain,
        "challenge_guard_ratio_vs_unigram": challenge_ratio,
        "selected_challenge": selected_challenge,
        "unigram_challenge": baseline_challenge,
        "promotion": "ACCEPTED" if accepted else "REJECTED",
        "promotion_policy": {
            "minimum_validation_gain_fraction": 0.005,
            "maximum_challenge_bits_ratio_vs_unigram": 1.05,
            "challenge_used_for_model_selection": False,
        },
        "candidate_fingerprint": selected.fingerprint,
        "promoted_order": promoted.order,
        "promoted_fingerprint": promoted.fingerprint,
    }
    return result, selected, promoted


def train_exchange_models(exchange_dir: Path, output_dir: Path) -> dict:
    manifest, corpora = load_exchange_corpus(exchange_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_results = {}
    for corpus_name, partitions in corpora.items():
        result, candidate_model, promoted_model = _fit_and_select(corpus_name, partitions)
        model_results[corpus_name] = result
        _write_json(output_dir / f"{corpus_name}-byte-ngram-candidate.json", candidate_model.manifest())
        _write_json(output_dir / f"{corpus_name}-byte-ngram-model.json", promoted_model.manifest())

    _write_json(output_dir / "corpus-manifest.json", manifest)
    receipt = {
        "schema": SCHEMA,
        "status": "completed",
        "training_backend": "cpu",
        "gpu_required": False,
        "training_state": "integer_counts_only",
        "evaluation_uses_floating_point_logarithms": True,
        "external_paper_abstracts_used": False,
        "external_repository_metadata_included_in_corpus": True,
        "external_repository_metadata_in_training": False,
        "external_repository_metadata_in_validation": False,
        "external_repository_metadata_in_challenge": True,
        "external_formalization_source_files_used": False,
        "rea_analysis_evidence_used": False,
        "candidate_relations_used_as_verified_labels": False,
        "input_artifact_digest": manifest["input_artifact_digest"],
        "source_exchange_run": manifest["source_run"],
        "corpora": model_results,
    }
    receipt["receipt_digest"] = hashlib.sha256(_json_bytes(receipt)).hexdigest()
    _write_json(output_dir / "training-receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    receipt = train_exchange_models(args.exchange_dir, args.output_dir)
    print(json.dumps({
        "status": receipt["status"],
        "input_artifact_digest": receipt["input_artifact_digest"],
        "corpora": {
            name: {
                "promotion": result["promotion"],
                "selected_order": result["selected_order_by_validation_only"],
                "promoted_order": result["promoted_order"],
                "promoted_fingerprint": result["promoted_fingerprint"],
            }
            for name, result in receipt["corpora"].items()
        },
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
