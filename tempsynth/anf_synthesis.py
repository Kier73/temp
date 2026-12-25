"""Arbitrary-width exact ANF (GF(2)) active Boolean synthesis over TBOOL2 sources.

Breaks the exponential 2^n truth-table and 8-bit TBOOL1 ceiling by exploiting
exact algebraic normal form (Zhegalkin/Mobius) degree stratification over GF(2):

    f_j(x) = XOR_{|S| <= d} c_{j, S} * prod_{i in S} x_i   (mod 2)

For state dimension n and algebraic degree d, the monomial basis has size
M(n, d) = sum_{k=0..d} C(n, k) << 2^n. Evaluating on the indicator states
{e_S : |S| <= d} yields a unit lower-triangular Mobius matrix over GF(2)
(determinant = 1), identifying the unique degree-<=d nonlinear transition
in exactly M(n, d) bounded range reads instead of 2^n.

If a held-out range challenge refutes degree d, the counterexample is promoted
to training evidence and the synthesizer escalates cleanly along the declared
degree ladder without discarding any previously acquired range observations.
All synthesized expressions are pure data-only Boolean ASTs; no candidate
source code is generated or executed.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Mapping, Sequence

from .boolean_synthesis import evaluate_boolean_expression
from .external import (
    ExternalIOError,
    snapshot_from_range_observation,
    source_address_from_descriptor,
    value_digest,
)

TBOOL2_MAGIC = b"TBOOL2\x00\x00"
TBOOL2_HEADER_BYTES = 12
SCHEMA_V2 = "tempsynth.boolean-anf-source-ground.v2"
MODEL_SCHEMA = "tempsynth.boolean-transition-model.v1"


class ANFSynthesisError(ValueError):
    """Invalid TBOOL2 wire format, range observation, or ANF synthesis budget."""


class NoConsistentANFModelError(ANFSynthesisError):
    """Observed transitions cannot be represented within the declared GF(2) degree."""


def _bit_tuple(value: Sequence[int], dimension: int, label: str = "state") -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != dimension:
        raise ANFSynthesisError(f"{label} must have length {dimension}")
    out = []
    for bit in value:
        if type(bit) is not int or bit not in (0, 1):
            raise ANFSynthesisError(f"{label} must contain only integer bits 0 or 1")
        out.append(bit)
    return tuple(out)


def state_to_index(state: Sequence[int]) -> int:
    """Lexicographic binary row index (MSB = x[0], matching TBOOL1)."""
    index = 0
    for bit in state:
        index = (index << 1) | bit
    return index


def index_to_state(index: int, dimension: int) -> tuple[int, ...]:
    return tuple((index >> (dimension - 1 - i)) & 1 for i in range(dimension))


def row_bytes_for_dimension(dimension: int) -> int:
    if type(dimension) is not int or dimension < 1 or dimension > 65535:
        raise ANFSynthesisError("dimension must be an integer in [1, 65535]")
    return (dimension + 7) // 8


def encode_tbool2(
    dimension: int,
    transition_fn: Callable[[tuple[int, ...]], Sequence[int]],
) -> bytes:
    """Encode an n-bit Boolean transition map into the TBOOL2 binary wire format."""
    row_bytes = row_bytes_for_dimension(dimension)
    header = (
        TBOOL2_MAGIC
        + dimension.to_bytes(2, "little")
        + row_bytes.to_bytes(2, "little")
    )
    buf = bytearray(header)
    for row_index in range(1 << dimension):
        state = index_to_state(row_index, dimension)
        output = _bit_tuple(transition_fn(state), dimension, "transition output")
        mask = 0
        for bit_idx, bit in enumerate(output):
            if bit:
                mask |= 1 << bit_idx
        buf.extend(mask.to_bytes(row_bytes, "little"))
    return bytes(buf)


def monomial_basis(dimension: int, max_degree: int) -> tuple[tuple[int, ...], ...]:
    """Ordered multilinear GF(2) monomials S subset {0..n-1} with |S| <= max_degree."""
    if type(dimension) is not int or dimension < 1:
        raise ANFSynthesisError("dimension must be a positive integer")
    if type(max_degree) is not int or max_degree < 0 or max_degree > dimension:
        raise ANFSynthesisError("max_degree must be in [0, dimension]")
    basis: list[tuple[int, ...]] = []
    for deg in range(max_degree + 1):
        basis.extend(itertools.combinations(range(dimension), deg))
    return tuple(basis)


def monomial_feature_mask(
    state: tuple[int, ...],
    basis: Sequence[tuple[int, ...]],
) -> int:
    """Bitmask of degree-<=d monomial evaluations phi_d(state) over GF(2)."""
    mask = 0
    for idx, subset in enumerate(basis):
        if all(state[pos] == 1 for pos in subset):
            mask |= 1 << idx
    return mask


class GF2IncrementalANFSolver:
    """Incremental exact GF(2) RREF over all n output coordinates simultaneously."""

    def __init__(self, dimension: int, max_degree: int):
        self.dimension = dimension
        self.max_degree = max_degree
        self.basis = monomial_basis(dimension, max_degree)
        self.basis_size = len(self.basis)
        self._pivots: dict[int, tuple[int, int]] = {}

    @property
    def rank(self) -> int:
        return len(self._pivots)

    @property
    def is_full_rank(self) -> bool:
        return len(self._pivots) == self.basis_size

    def is_independent(self, state: tuple[int, ...]) -> bool:
        row = monomial_feature_mask(state, self.basis)
        while row:
            pivot = row.bit_length() - 1
            entry = self._pivots.get(pivot)
            if entry is None:
                return True
            row ^= entry[0]
        return False

    def add_observation(self, state: tuple[int, ...], output: tuple[int, ...]) -> bool:
        """Insert (state, output). Returns True iff rank increased; raises if inconsistent."""
        row = monomial_feature_mask(state, self.basis)
        out_mask = 0
        for j, bit in enumerate(output):
            if bit:
                out_mask |= 1 << j
        while row:
            pivot = row.bit_length() - 1
            entry = self._pivots.get(pivot)
            if entry is None:
                self._pivots[pivot] = (row, out_mask)
                return True
            row ^= entry[0]
            out_mask ^= entry[1]
        if out_mask != 0:
            raise NoConsistentANFModelError(
                f"observation at {state} refutes GF(2) degree <= {self.max_degree}"
            )
        return False

    def solve_anf_monomials(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Back-substitute exact ANF monomials for each output coordinate 0..n-1."""
        if not self.is_full_rank:
            raise ANFSynthesisError(
                f"ANF system underdetermined: rank {self.rank} < basis size {self.basis_size}"
            )
        # Back-substitute from lowest pivot bit (0) up to basis_size - 1.
        # Because each pivot stores its highest set bit as key, solving ascending
        # eliminates all lower bits in each row.
        coeff_masks = [0] * self.basis_size
        for col in range(self.basis_size):
            row, rhs = self._pivots[col]
            lower = row ^ (1 << col)
            val = rhs
            while lower:
                lsb = lower & -lower
                bit_idx = lsb.bit_length() - 1
                val ^= coeff_masks[bit_idx]
                lower ^= lsb
            coeff_masks[col] = val
        per_output: list[tuple[tuple[int, ...], ...]] = []
        for out_idx in range(self.dimension):
            bit = 1 << out_idx
            terms = tuple(
                self.basis[col]
                for col in range(self.basis_size)
                if coeff_masks[col] & bit
            )
            per_output.append(terms)
        return tuple(per_output)


def _balanced_binary(op: str, nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(nodes) == 1:
        return nodes[0]
    mid = len(nodes) // 2
    return {
        "op": op,
        "left": _balanced_binary(op, nodes[:mid]),
        "right": _balanced_binary(op, nodes[mid:]),
    }


def anf_terms_to_ast(monomials: Sequence[tuple[int, ...]]) -> dict[str, Any]:
    """Compile exact GF(2) ANF monomials into a balanced data-only Boolean AST."""
    if not monomials:
        return {"op": "const", "value": 0}
    term_nodes: list[dict[str, Any]] = []
    for subset in monomials:
        if not subset:
            term_nodes.append({"op": "const", "value": 1})
        else:
            vars_nodes = [{"op": "var", "index": idx} for idx in subset]
            term_nodes.append(_balanced_binary("and", vars_nodes))
    return _balanced_binary("xor", term_nodes)


def ast_node_count(ast: Mapping[str, Any]) -> int:
    op = ast["op"]
    if op in ("var", "const"):
        return 1
    if op == "not":
        return 1 + ast_node_count(ast["arg"])
    return 1 + ast_node_count(ast["left"]) + ast_node_count(ast["right"])


class TBOOL2TransitionSource:
    """Revision-pinned arbitrary-width TBOOL2 range source over FileVisor."""

    def __init__(self, remote: Any, locator: str):
        self.remote = remote
        self.locator = locator
        try:
            self.descriptor = remote.describe()
            self.address = source_address_from_descriptor(locator, self.descriptor)
            header = self._read(0, TBOOL2_HEADER_BYTES)
        except (AttributeError, ExternalIOError) as exc:
            raise ANFSynthesisError(f"source does not satisfy bounded range contract: {exc}") from exc
        if len(header.payload) != TBOOL2_HEADER_BYTES or header.payload[:8] != TBOOL2_MAGIC:
            raise ANFSynthesisError("source header is not the TBOOL2 wire format")
        self.dimension = int.from_bytes(header.payload[8:10], "little")
        self.row_bytes = int.from_bytes(header.payload[10:12], "little")
        expected_row_bytes = row_bytes_for_dimension(self.dimension)
        if self.row_bytes != expected_row_bytes:
            raise ANFSynthesisError(
                f"TBOOL2 row_bytes={self.row_bytes} does not match expected {expected_row_bytes}"
            )
        expected_size = TBOOL2_HEADER_BYTES + (1 << self.dimension) * self.row_bytes
        if self.address.object_size != expected_size:
            raise ANFSynthesisError(
                f"TBOOL2 object_size={self.address.object_size} does not match expected {expected_size}"
            )
        self.header_reference = header.reference

    def _read(self, start: int, length: int):
        try:
            observation = self.remote.read_range(start, length)
            if observation.revision_id != self.address.revision:
                raise ANFSynthesisError("source revision changed during observation")
            if (
                observation.start != start
                or observation.end - observation.start + 1 != length
                or len(observation.data) != length
                or observation.total_length != self.address.object_size
            ):
                raise ANFSynthesisError("range response does not match requested bounded interval")
            return snapshot_from_range_observation(
                self.locator,
                self.address.revision,
                self.address.media_type,
                observation,
                revision_strength=self.address.revision_strength,
            )
        except (AttributeError, ExternalIOError) as exc:
            raise ANFSynthesisError(f"invalid range observation: {exc}") from exc

    def observe(self, state: Sequence[int]) -> dict[str, Any]:
        normalized = _bit_tuple(state, self.dimension, "query state")
        row_index = state_to_index(normalized)
        start = TBOOL2_HEADER_BYTES + row_index * self.row_bytes
        end = start + self.row_bytes - 1
        snapshot = self._read(start, self.row_bytes)
        mask = int.from_bytes(snapshot.payload, "little")
        if mask >> self.dimension:
            raise ANFSynthesisError("output mask contains bits outside declared dimension")
        output = tuple((mask >> bit) & 1 for bit in range(self.dimension))
        return {
            "state": list(normalized),
            "output": list(output),
            "source_address_fingerprint": self.address.fingerprint,
            "source_revision": self.address.revision,
            "revision_strength": self.address.revision_strength,
            "range": {
                "start": start,
                "end": end,
                "total_length": self.address.object_size,
                "sha256": snapshot.reference.sha256,
                "source_ref_fingerprint": snapshot.reference.fingerprint,
                "content_fingerprint": snapshot.reference.content_fingerprint,
            },
        }


def _splitmix64(x: int) -> int:
    z = x & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def _arbitrary_width_prng_bits(dimension: int, seed: int, step: int) -> int:
    """Generate a full `dimension`-bit deterministic mask using chunked SplitMix64 words."""
    n_words = (dimension + 63) // 64
    acc = 0
    for w in range(n_words):
        word = _splitmix64(seed + (step * 0x9E3779B97F4A7C15) + (w * 0xD1B54A32D192ED03))
        acc |= word << (64 * w)
    return acc & ((1 << dimension) - 1)


def _default_heldout_states(
    dimension: int,
    max_degree: int,
    observed: Mapping[tuple[int, ...], tuple[int, ...]],
    count: int,
) -> list[tuple[int, ...]]:
    """Deterministically pick unobserved states with stratified multi-weight arbitrary-width coverage."""
    if count <= 0:
        return []
    chosen: list[tuple[int, ...]] = []
    seen = set(observed.keys())

    def add(state: tuple[int, ...]) -> bool:
        if state in seen:
            return False
        seen.add(state)
        chosen.append(state)
        return len(chosen) >= count

    # 1. All-ones state (hits every positive monomial simultaneously)
    if add(tuple(1 for _ in range(dimension))):
        return chosen

    # 2. Bounded weight-(max_degree + 1) probes strided across all variables
    #    (catches negated-literal traps that vanish on weight n and weight n - 1)
    if max_degree + 1 <= dimension:
        wt_d1_budget = max(1, count // 4)
        wt_d1_added = 0
        w = max_degree + 1
        # Sliding cyclic windows covering every coordinate evenly
        for start in range(dimension):
            if wt_d1_added >= wt_d1_budget:
                break
            vec = [0] * dimension
            for offset in range(w):
                vec[(start + offset) % dimension] = 1
            if add(tuple(vec)):
                return chosen
            wt_d1_added += 1

    # 3. Bounded weight-(dimension - 1) states strided across coordinates
    #    (capped so high dimensions never starve medium/low-weight probes)
    if dimension > max_degree + 1:
        wt_n1_budget = min(dimension, max(2, count // 4))
        stride = max(1, dimension // wt_n1_budget)
        wt_n1_added = 0
        for idx in range(wt_n1_budget):
            drop = (idx * stride) % dimension
            vec = tuple(0 if i == drop else 1 for i in range(dimension))
            if add(vec):
                return chosen
            wt_n1_added += 1

    # 4. Arbitrary-width multi-density SplitMix64 states across ALL `dimension` bits:
    #    cycles 50% balanced, ~75% high-density (OR of two masks, boosts sparse positive monomial hits),
    #    and ~25% low-density (AND of two masks, boosts negated-literal trap hits).
    seed = (
        0x9E3779B97F4A7C15
        ^ (dimension * 0x517CC1B727220A95)
        ^ (max_degree * 0x94D049BB133111EB)
    ) & 0xFFFFFFFFFFFFFFFF
    max_steps = min((1 << dimension) if dimension <= 20 else 1_000_000, count * 24 + 192)
    for step in range(1, max_steps + 1):
        mode = step % 3
        m1 = _arbitrary_width_prng_bits(dimension, seed, step * 2 - 1)
        if mode == 1:
            idx_mask = m1
        elif mode == 2:
            m2 = _arbitrary_width_prng_bits(dimension, seed ^ 0xA0761D6478BD642F, step * 2)
            idx_mask = m1 | m2
        else:
            m2 = _arbitrary_width_prng_bits(dimension, seed ^ 0xE7037ED1A0B428DB, step * 2)
            idx_mask = m1 & m2
        vec = index_to_state(idx_mask, dimension)
        if sum(vec) > max_degree and add(vec):
            return chosen

    # 5. Exact weight (max_degree + 1) and sequential fallback for small domains
    if max_degree + 1 <= dimension:
        for subset in itertools.combinations(range(dimension), max_degree + 1):
            vec = tuple(1 if i in subset else 0 for i in range(dimension))
            if add(vec):
                return chosen
    if dimension <= 20:
        for idx in range(1 << dimension):
            if add(index_to_state(idx, dimension)):
                return chosen
    return chosen


def synthesize_boolean_anf_source_adaptive(
    remote: Any,
    locator: str,
    *,
    degree_ladder: Sequence[int] = (1, 2, 3),
    heldout_challenges: int = 32,
    max_training_observations: int | None = None,
) -> dict[str, Any]:
    """Counterexample-guided active ANF synthesis over an arbitrary-width TBOOL2 source.

    No 8-bit dimension ceiling and no exhaustive 2^n scan required: acquires
    only the M(n, d) exact rank-completing basis states plus independent
    held-out challenge states through FileVisor's bounded range interface.
    """
    if not degree_ladder or not all(type(d) is int for d in degree_ladder):
        raise ANFSynthesisError("degree_ladder must be a non-empty sequence of integers")
    if type(heldout_challenges) is not int or heldout_challenges < 1:
        raise ANFSynthesisError("heldout_challenges must be a positive integer")
    if max_training_observations is not None and (
        type(max_training_observations) is not int or max_training_observations < 1
    ):
        raise ANFSynthesisError("max_training_observations must be a positive integer")

    source = TBOOL2TransitionSource(remote, locator)
    dimension = source.dimension
    valid_ladder = tuple(sorted({d for d in degree_ladder if 0 <= d <= dimension}))
    if not valid_ladder:
        raise ANFSynthesisError("degree_ladder contains no valid degrees for source dimension")

    observations: dict[tuple[int, ...], tuple[int, ...]] = {}
    training_receipts: list[dict[str, Any]] = []
    heldout_receipts: list[dict[str, Any]] = []
    ladder_receipts: list[dict[str, Any]] = []
    selected: tuple[int, tuple[tuple[tuple[int, ...], ...], ...], list[dict[str, Any]], int] | None = None

    for stage_index, degree in enumerate(valid_ladder):
        solver = GF2IncrementalANFSolver(dimension, degree)
        counterexample: dict[str, Any] | None = None
        stage_challenges: list[dict[str, Any]] = []
        outcome = "budget_exhausted"
        refuted = False

        # Replay low-weight (<= degree) observations first so canonical basis pivots
        # establish the exact degree-d Mobius subspace before higher-weight checks.
        prior_low = [(s, o) for s, o in observations.items() if sum(s) <= degree]
        prior_high = [(s, o) for s, o in observations.items() if sum(s) > degree]

        for state, output in prior_low:
            try:
                solver.add_observation(state, output)
            except NoConsistentANFModelError:
                outcome = "refuted_by_prior_observation"
                refuted = True
                break

        if not refuted:
            # Actively acquire ONLY the remaining canonical basis states e_S (|S| <= degree)
            for subset in solver.basis:
                if solver.is_full_rank:
                    break
                vec = [0] * dimension
                for pos in subset:
                    vec[pos] = 1
                state = tuple(vec)
                if state in observations or not solver.is_independent(state):
                    continue
                if max_training_observations is not None and len(training_receipts) >= max_training_observations:
                    outcome = "training_budget_exhausted"
                    break
                receipt = source.observe(state)
                output = tuple(receipt["output"])
                receipt["grammar_stage"] = stage_index
                receipt["basis_monomial"] = list(subset)
                observations[state] = output
                training_receipts.append(receipt)
                try:
                    solver.add_observation(state, output)
                except NoConsistentANFModelError:
                    outcome = "refuted_during_basis_acquisition"
                    refuted = True
                    break

        if not refuted:
            # Now verify ALL promoted high-weight observations against the completed basis
            for state, output in prior_high:
                try:
                    solver.add_observation(state, output)
                except NoConsistentANFModelError:
                    outcome = "refuted_by_prior_observation"
                    refuted = True
                    break

        if not refuted and solver.is_full_rank:
            anf_monomials = solver.solve_anf_monomials()
            expressions = [anf_terms_to_ast(terms) for terms in anf_monomials]
            # Verify exact agreement with ALL training observations before challenging
            for obs_state, obs_out in observations.items():
                pred = tuple(evaluate_boolean_expression(expr, obs_state, max_depth=64) for expr in expressions)
                if pred != obs_out:
                    raise ANFSynthesisError("internal ANF back-substitution verification failed")

            remaining_unobserved = (1 << dimension) - len(observations)
            if remaining_unobserved == 0:
                outcome = "identified_exhaustively"
                heldout_receipts = []
                selected = (degree, anf_monomials, expressions, stage_index)
            else:
                target_challenges = min(heldout_challenges, remaining_unobserved)
                challenge_states = _default_heldout_states(dimension, degree, observations, target_challenges)
                if not challenge_states:
                    outcome = "no_unobserved_heldout_states"
                else:
                    stage_refuted = False
                    for c_state in challenge_states:
                        receipt = source.observe(c_state)
                        actual = tuple(receipt["output"])
                        predicted = tuple(
                            evaluate_boolean_expression(expr, c_state, max_depth=64)
                            for expr in expressions
                        )
                        receipt["predicted_output"] = list(predicted)
                        receipt["matches_model"] = actual == predicted
                        receipt["challenge_stage"] = stage_index
                        observations[c_state] = actual
                        if actual == predicted:
                            stage_challenges.append(receipt)
                            continue
                        counterexample = {
                            "state": list(c_state),
                            "predicted_output": list(predicted),
                            "observed_output": list(actual),
                            "source_ref_fingerprint": receipt["range"]["source_ref_fingerprint"],
                        }
                        for prior in stage_challenges:
                            prior["challenge_promoted_to_training"] = True
                            training_receipts.append(prior)
                        stage_challenges.clear()
                        receipt["challenge_promoted_to_training"] = True
                        training_receipts.append(receipt)
                        outcome = "refuted_by_heldout_counterexample"
                        stage_refuted = True
                        break
                    if not stage_refuted:
                        outcome = "identified_and_heldout_passed"
                        heldout_receipts = stage_challenges
                        selected = (degree, anf_monomials, expressions, stage_index)

        ladder_receipts.append({
            "stage": stage_index,
            "max_degree": degree,
            "basis_size": solver.basis_size,
            "achieved_rank": solver.rank,
            "observation_count": len(training_receipts),
            "counterexample": counterexample,
            "challenge_count": len(stage_challenges),
            "outcome": outcome,
        })
        if selected is not None:
            break

    if selected is None:
        raise ANFSynthesisError(
            "all ANF degree stages were refuted or exhausted their observation budget"
        )

    accepted_degree, anf_monomials, expressions, selected_stage = selected
    basis_spec = {
        "schema": "tempsynth.anf-basis.v1",
        "dimension": dimension,
        "max_degree": accepted_degree,
        "basis_size": sum(math.comb(dimension, k) for k in range(accepted_degree + 1)),
    }
    library_fingerprint = value_digest(basis_spec)
    node_counts = [ast_node_count(expr) for expr in expressions]
    model_body = {
        "schema": MODEL_SCHEMA,
        "dimension": dimension,
        "expressions": expressions,
        "node_counts": node_counts,
        "library_fingerprint": library_fingerprint,
        "library_truncated": False,
        "epistemic_scope": f"unique_within_gf2_anf_degree_le_{accepted_degree}",
    }
    model_dict = {**model_body, "model_fingerprint": value_digest(model_body)}

    domain_size = 1 << dimension
    total_reads = 1 + len(training_receipts) + len(heldout_receipts)
    bytes_read = TBOOL2_HEADER_BYTES + (len(training_receipts) + len(heldout_receipts)) * source.row_bytes
    compression_ratio_milli = (source.address.object_size * 1000) // max(bytes_read, 1)

    body = {
        "schema": SCHEMA_V2,
        "source": {
            "locator": source.address.locator,
            "revision": source.address.revision,
            "revision_strength": source.address.revision_strength,
            "media_type": source.address.media_type,
            "object_size": source.address.object_size,
            "address_fingerprint": source.address.fingerprint,
            "header_range": {
                "start": 0,
                "end": TBOOL2_HEADER_BYTES - 1,
                "total_length": source.address.object_size,
                "scope": source.header_reference.scope,
                "sha256": source.header_reference.sha256,
                "source_ref_fingerprint": source.header_reference.fingerprint,
                "content_fingerprint": source.header_reference.content_fingerprint,
            },
        },
        "wire_format": {
            "name": "TBOOL2",
            "dimension": dimension,
            "header_bytes": TBOOL2_HEADER_BYTES,
            "row_count": domain_size,
            "row_bytes": source.row_bytes,
            "state_order": "lexicographic_binary",
            "output_bit_order": "least_significant_bit_first",
        },
        "search": {
            "strategy": "counterexample_guided_gf2_anf_ladder.v1",
            "library_fingerprint": library_fingerprint,
            "max_degree": accepted_degree,
            "basis_size": basis_spec["basis_size"],
            "training_observations": len(training_receipts),
            "degree_ladder": ladder_receipts,
            "selected_stage": selected_stage,
            "total_range_reads": total_reads,
            "bytes_transferred": bytes_read,
            "source_bytes": source.address.object_size,
            "transfer_compression_milli": compression_ratio_milli,
        },
        "anf_monomials": [[list(term) for term in out_terms] for out_terms in anf_monomials],
        "model": model_dict,
        "training_receipts": training_receipts,
        "heldout_receipts": heldout_receipts,
        "verification": {
            "heldout_count": len(heldout_receipts),
            "heldout_passed": all(item["matches_model"] for item in heldout_receipts),
            "all_domain_states_observed": len(observations) == domain_size,
            "domain_coverage_basis": (
                "exhaustive" if len(observations) == domain_size
                else f"rank_complete_gf2_degree_{accepted_degree}_plus_{len(heldout_receipts)}_heldout"
            ),
        },
        "retention": {
            "raw_source_bytes_retained": 0,
            "retained_items": [
                "source revision and address fingerprint",
                "TBOOL2 header and per-row range digests",
                "exact GF(2) ANF monomials and balanced AST model",
                "counterexample-guided degree ladder receipts",
            ],
        },
        "limitations": [
            f"Uniqueness holds within GF(2) Boolean functions of algebraic degree <= {accepted_degree}.",
            "When dimension exceeds exhaustive scan range, held-out verification tests a finite subset of unobserved states.",
        ],
    }
    return {**body, "envelope_fingerprint": value_digest(body)}


__all__ = [
    "ANFSynthesisError",
    "GF2IncrementalANFSolver",
    "NoConsistentANFModelError",
    "SCHEMA_V2",
    "TBOOL2TransitionSource",
    "TBOOL2_HEADER_BYTES",
    "TBOOL2_MAGIC",
    "anf_terms_to_ast",
    "ast_node_count",
    "encode_tbool2",
    "index_to_state",
    "monomial_basis",
    "monomial_feature_mask",
    "row_bytes_for_dimension",
    "state_to_index",
    "synthesize_boolean_anf_source_adaptive",
]
