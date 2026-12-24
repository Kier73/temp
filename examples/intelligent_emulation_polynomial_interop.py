"""Import TEMP's verified polynomial model into Intelligent Emulation."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "Intelligent-Emulation"))

from intelligent_emulation.kernel import EmulatedState, execute_step
from intelligent_emulation.polynomial_model_adapter import import_verified_polynomial_model


def evaluate_coordinate(polynomial, state, prime):
    total = 0
    for term in polynomial["terms"]:
        monomial = 1
        for value, exponent in zip(state, term["exponents"]):
            monomial = (monomial * pow(value, exponent, prime)) % prime
        total = (total + term["coefficient"] * monomial) % prime
    return total


def main():
    envelope = json.loads(
        (ROOT / "verified-polynomial-model.json").read_text(encoding="utf-8")
    )
    imported = import_verified_polynomial_model(envelope)
    action = envelope["actions"][0]
    action_name = action["name"]
    dimension = envelope["state_dimension"]
    prime = envelope["prime"]
    mismatches = []
    checked = 0

    for state in itertools.product(range(prime), repeat=dimension):
        initial = EmulatedState(
            revision=0,
            data={
                "state": list(state),
                "next_state": [0] * dimension,
            },
        )
        result = execute_step(imported.system, initial, action_name)
        if not result.receipt.committed:
            raise RuntimeError("Intelligent Emulation did not commit the imported transition")
        actual = tuple(result.state.data["next_state"])
        expected = tuple(
            evaluate_coordinate(polynomial, state, prime)
            for polynomial in action["coordinates"]
        )
        checked += 1
        if actual != expected:
            mismatches.append({
                "state": list(state),
                "expected": list(expected),
                "actual": list(actual),
            })

    result = {
        "schema": "tempsynth.intelligent-emulation-polynomial-interop.v1",
        "model_fingerprint": imported.model_fingerprint,
        "source_address_fingerprint": imported.source_address_fingerprint,
        "verification_fingerprint": imported.verification_fingerprint,
        "genome_digest": imported.genome.genome_digest,
        "system_contract_digest": imported.system.contract_digest,
        "states_checked": checked,
        "mismatches": mismatches,
        "interop_status": "verified" if not mismatches else "refuted",
        "execution_scope": "all states in the finite GF(2)^3 state space",
        "source_code_executed": False,
    }
    Path("intelligent-emulation-polynomial-interop.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\\n",
        encoding="utf-8",
    )
    if mismatches:
        raise RuntimeError("Intelligent Emulation genome differs from the verified polynomial model")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# Intelligent Emulation model interoperability\n\n")
            stream.write(f"- States checked: {checked}\n")
            stream.write(f"- Genome digest: `{imported.genome.genome_digest}`\n")
            stream.write("- Mismatches: 0\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
