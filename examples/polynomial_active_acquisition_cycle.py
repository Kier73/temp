"""Identify a polynomial transition model from selected external ranges.

A small sidecar index maps logical action/state records to byte ranges. The
source data itself is read only through FileVisor. Structural Vision selects a
minimum-cost rank-completing set; TEMP maps that set to ranges; a withheld
transition is then predicted and acquired as an independent challenge.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path.cwd()
SOURCE_COMMIT = "b093e71ac0a4e8c9cac99f94380d385819c4fe87"
SOURCE_URL = (
    "https://raw.githubusercontent.com/Kier73/temp/"
    + SOURCE_COMMIT
    + "/fixtures/polynomial_transitions.jsonl"
)
INDEX_URL = (
    "https://raw.githubusercontent.com/Kier73/temp/"
    + SOURCE_COMMIT
    + "/fixtures/polynomial_transition_index.json"
)
sys.path.insert(0, str(ROOT / "Structural-Vision" / "src"))
sys.path.insert(0, str(ROOT / "FileVisor" / "src"))

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_acquisition import minimum_cost_polynomial_acquisitions
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)
from tempsynth.epistemics import (
    EvidenceLink, StructuralClaim, VerificationReceipt, adjudicate_claim,
)
from tempsynth.external import (
    source_address_from_descriptor, snapshot_from_range_observation, value_digest,
)
from tempsynth.structural_acquisition_bridge import (
    build_structural_range_plan, execute_structural_range_plan,
)


def make_document(samples, address):
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "temp-filevisor-polynomial-range-experiment",
        "revision": "fixture-1",
        "prime": 2,
        "state_dimension": 3,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": list(samples),
    }
    ground = DataGround.from_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        source_id=address.locator,
        revision=address.revision,
    )
    return PolynomialTraceGroundDocument.from_data_ground(ground)


def main():
    index_source = RemoteHTTPSource(
        INDEX_URL,
        allowed_hosts={"raw.githubusercontent.com"},
        budget=ResourceBudget(
            max_bytes=4096,
            max_total_bytes=4096,
            max_requests=2,
            max_memory_bytes=4096,
            timeout_seconds=60,
        ),
    )
    index_descriptor = index_source.describe()
    if not isinstance(index_descriptor.size, int) or index_descriptor.size > 4096:
        raise RuntimeError("remote range index size is missing or exceeds budget")
    index_observation = index_source.read_range(0, index_descriptor.size)
    if index_observation.revision_id != index_descriptor.revision_id:
        raise RuntimeError("range index revision mismatch")
    index_snapshot = snapshot_from_range_observation(
        INDEX_URL, index_descriptor.revision_id,
        index_descriptor.media_type or "application/json",
        index_observation,
        revision_strength=index_descriptor.revision_strength,
    )
    index = json.loads(index_observation.data.decode("utf-8"))
    if index.get("schema") != "temp.transition-range-index.v1":
        raise RuntimeError("unsupported remote transition range index")
    if index.get("source") != "fixtures/polynomial_transitions.jsonl":
        raise RuntimeError("range index points to an unexpected source")

    source = RemoteHTTPSource(
        SOURCE_URL,
        allowed_hosts={"raw.githubusercontent.com"},
        budget=ResourceBudget(
            max_bytes=55,
            max_total_bytes=440,
            max_requests=8,
            max_memory_bytes=55,
            timeout_seconds=60,
        ),
    )
    descriptor = source.describe()
    address = source_address_from_descriptor(SOURCE_URL, descriptor)
    records = index["records"]

    # Read one seed transition; all remaining raw records stay in the source.
    initial_entry = records["step|0,0,0"]
    initial_observation = source.read_range(
        initial_entry["byte_start"], initial_entry["byte_length"],
    )
    if initial_observation.revision_id != address.revision:
        raise RuntimeError("seed observation revision mismatch")
    initial_sample = json.loads(initial_observation.data.decode("utf-8"))

    initial_document = make_document((initial_sample,), address)
    initial_result = initial_document.identify()
    selection = minimum_cost_polynomial_acquisitions(initial_result.identification)
    if selection is None or not selection.verify() or not selection.recovery_complete:
        raise RuntimeError("Structural Vision did not produce a verified rank-complete selection")

    options = selection.selected_options
    training_states = {tuple(initial_sample["state"])}
    range_manifest = {}
    for option in options:
        state = tuple(int(value) for value in option.state)
        key = f"{option.action}|{','.join(map(str, state))}"
        if key not in records:
            raise RuntimeError(f"range index missing selected state {key}")
        if state in training_states:
            raise RuntimeError("exact acquisition selected an already observed state")
        training_states.add(state)
        range_manifest[option.name] = records[key]

    plan = build_structural_range_plan(
        selection, address, range_manifest,
        max_bytes=55 * max(1, len(options)),
        max_reads=max(1, len(options)),
    )
    execution = execute_structural_range_plan(
        plan, address, descriptor, source,
    )
    acquired_samples = [
        json.loads(observation.data.decode("utf-8"))
        for observation in execution.observations
    ]
    training_samples = (initial_sample, *acquired_samples)
    trained_document = make_document(training_samples, address)
    trained_result = trained_document.identify()
    if not trained_result.unique or not trained_result.verify(trained_document):
        raise RuntimeError("acquired ranges did not produce a replay-verified unique model")

    # Choose a state that was not used in identification; predict before reading it.
    holdout_key = None
    holdout_state = None
    for key in sorted(records):
        _, encoded_state = key.split("|", 1)
        state = tuple(int(value) for value in encoded_state.split(","))
        if state not in training_states:
            holdout_key, holdout_state = key, state
            break
    if holdout_key is None:
        raise RuntimeError("fixture contains no withheld challenge state")

    action = trained_result.identification.candidate_actions[0]
    predicted_next_state = tuple(
        coordinate.evaluate(holdout_state)
        for coordinate in action.coordinates
    )
    holdout_entry = records[holdout_key]
    holdout_observation = source.read_range(
        holdout_entry["byte_start"], holdout_entry["byte_length"],
    )
    if holdout_observation.revision_id != address.revision:
        raise RuntimeError("held-out observation revision mismatch")
    observed_sample = json.loads(holdout_observation.data.decode("utf-8"))
    observed_next_state = tuple(observed_sample["next_state"])
    observed_digest = hashlib.sha256(holdout_observation.data).hexdigest()

    heldout_source = snapshot_from_range_observation(
        address.locator, address.revision, address.media_type,
        holdout_observation, revision_strength=address.revision_strength,
    )
    if heldout_source.reference.address_fingerprint != address.fingerprint:
        raise RuntimeError("held-out evidence is not bound to the training source address")
    evidence = EvidenceLink(
        source_fingerprint=heldout_source.reference.fingerprint,
        interpretation_fingerprint=value_digest(trained_result.identification.to_dict()),
        observation_digest=observed_digest,
        locator=f"bytes:{holdout_observation.start}-{holdout_observation.end}",
    )
    claim = StructuralClaim(
        proposition={
            "predicate": "polynomial_transition_prediction",
            "action": observed_sample["action"],
            "state": list(holdout_state),
            "predicted_next_state": list(predicted_next_state),
            "observed_next_state": list(observed_next_state),
        },
        status="observed",
        evidence=(evidence,),
        assumptions=(
            "The identified model is restricted to reduced polynomials of total degree at most one over GF(2).",
        ),
        limitations=(
            "One withheld transition from a finite controlled fixture is challenged.",
            "This does not establish transfer beyond the declared polynomial hypothesis class.",
        ),
    )
    challenge_digest = value_digest({
        "source_address": address.fingerprint,
        "holdout_state": list(holdout_state),
        "observation_digest": observed_digest,
        "predicted": list(predicted_next_state),
        "observed": list(observed_next_state),
    })
    verification = VerificationReceipt(
        claim_identity=claim.identity_fingerprint,
        verifier_id="heldout-transition-equality-oracle",
        verifier_version="1",
        challenge_set_digest=challenge_digest,
        outcome="supports" if predicted_next_state == observed_next_state else "refutes",
        checked_evidence=(evidence.fingerprint,),
        independence_basis=(
            "The held-out state was excluded from model fitting and exact acquisition; "
            "its record was separately range-read through FileVisor and compared to "
            "the identified polynomial action."
        ),
    )
    adjudicated = adjudicate_claim(claim, verification)
    if adjudicated.status != "verified":
        raise RuntimeError("held-out challenge refuted the identified model")

    verified_action = trained_result.identification.candidate_actions[0]
    verified_model = {
        "schema": "tempsynth.verified-polynomial-model.v1",
        "model_id": "polynomial-transition-gf2-3d",
        "version": "1",
        "prime": 2,
        "state_dimension": 3,
        "max_total_degree": 1,
        "actions": [{
            "name": verified_action.name,
            "coordinates": [
                {
                    "terms": [
                        {"exponents": list(exponents), "coefficient": coefficient}
                        for exponents, coefficient in coordinate.terms
                    ]
                }
                for coordinate in verified_action.coordinates
            ],
        }],
        "source_address_fingerprint": address.fingerprint,
        "source_revision_strength": address.revision_strength,
        "training_observations": [
            {
                "byte_start": initial_observation.start,
                "byte_end": initial_observation.start + len(initial_observation.data),
                "sha256": hashlib.sha256(initial_observation.data).hexdigest(),
            },
            *[
                {
                    "byte_start": item.byte_start,
                    "byte_end": item.byte_start + item.byte_length,
                    "sha256": item.content_digest,
                }
                for item in execution.receipts
            ],
        ],
        "heldout_verification": {
            "adjudicated_status": adjudicated.status,
            "receipt": {
                **verification.to_dict(),
                "verification_fingerprint": verification.fingerprint,
            },
        },
        "epistemic_status": "verified_within_declared_hypothesis_class",
    }
    verified_model["model_fingerprint"] = value_digest(verified_model)
    (ROOT / "verified-polynomial-model.json").write_text(
        json.dumps(verified_model, sort_keys=True, indent=2) + "\\n",
        encoding="utf-8",
    )

    result = {
        "schema": "tempsynth.polynomial-active-acquisition-experiment.v1",
        "source_address_fingerprint": address.fingerprint,
        "source_revision_strength": address.revision_strength,
        "source_locator_commit": SOURCE_COMMIT,
        "index_address_fingerprint": index_snapshot.reference.address_fingerprint,
        "index_content_fingerprint": index_snapshot.reference.content_fingerprint,
        "index_bytes_transferred": index_source.bytes_transferred,
        "index_requests": index_source.request_count,
        "initial_seed_state": list(initial_sample["state"]),
        "selected_queries": list(selection.selected_names),
        "selection_verified": selection.verify(),
        "selection_complete": selection.recovery_complete,
        "selected_range_count": len(plan.entries),
        "training_sample_count": len(training_samples),
        "model_unique_within_hypothesis_class": trained_result.unique,
        "model_verification": trained_result.verify(trained_document),
        "heldout_state": list(holdout_state),
        "predicted_next_state": list(predicted_next_state),
        "observed_next_state": list(observed_next_state),
        "heldout_match": predicted_next_state == observed_next_state,
        "epistemic_status": adjudicated.status,
        "verified_model_fingerprint": verified_model["model_fingerprint"],
        "verification_fingerprint": verification.fingerprint,
        "initial_bytes": len(initial_observation.data),
        "training_bytes": execution.bytes_transferred,
        "heldout_bytes": len(holdout_observation.data),
        "data_bytes_transferred": source.bytes_transferred,
        "total_bytes_transferred": source.bytes_transferred + index_source.bytes_transferred,
        "total_http_requests": source.request_count + index_source.request_count,
        "raw_source_body_retained_in_receipt": False,
        "range_plan": plan.to_dict(),
        "range_receipts": [item.to_dict() for item in execution.receipts],
        "heldout_evidence": evidence.to_dict(),
    }
    output = ROOT / "polynomial-active-acquisition-receipt.json"
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# Polynomial active acquisition\n\n")
            stream.write(f"- Verified selected reads: {len(plan.entries)}\n")
            stream.write(f"- Model unique: {trained_result.unique}\n")
            stream.write(f"- Held-out prediction: {list(predicted_next_state)} vs {list(observed_next_state)}\n")
            stream.write(f"- Epistemic status: `{adjudicated.status}`\n")
            stream.write(f"- Total bytes transferred: {result['total_bytes_transferred']}\n")
    print(json.dumps({
        key: result[key] for key in (
            "selected_range_count", "training_sample_count",
            "model_unique_within_hypothesis_class", "heldout_state",
            "predicted_next_state", "observed_next_state", "epistemic_status",
            "total_bytes_transferred",
        )
    }, sort_keys=True))


if __name__ == "__main__":
    main()
