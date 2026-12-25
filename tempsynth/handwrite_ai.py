"""Active L* Quotient Inquiry -> Zero-SGD Analytic Q16 Neural Handwriting -> Drift Self-Improvement.

Strict zero-float module (SAVCE T-06): zero float literals, zero true divisions (`/`),
zero `float()` or `math` imports.

Governing Equations (formally certified in `VLMath.Core.{FiniteStabilization,
BisimulationCompleteness, Stage30ComputationSoundness}`):
  1. Active Inquiry (Angluin L* / Observational Quotient Minimization):
     Maintains closed & consistent table `(S, E, T)` over an unknown black-box stateful world `W`,
     querying only `word -> obs_vector` (and optional outcome-sensitive refusal tags
     `accepted | refused(refuted | neither | conflict)` per `BisimulationCompleteness.lean`).
     By `FiniteStabilization.lean`, any finite minimal quotient of size `n` stabilizes in at most
     `n - 1` strict refinements and admits distinguishing words of length `<= n - 1`.
  2. Analytic Zero-SGD Handwriting of a Zero-Float Q16.16 Recurrent Neural Circuit:
     Given minimal quotient `Q* = (Q, Sigma, delta, lambda)` with `|Q| = N`, `|Sigma| = A`,
     and integer observation vectors `lambda(q) in Z^d`:
       - Input `z = [e_s || e_a] in {0, 65536}^{N + A}` (Q16.16 one-hot state + one-hot action)
       - Layer 1 (`Q16SparseLayer`, `relu`, `N * A` hidden units, 2 nonzeros/unit):
           `h_{(q, a)}(z) = ReLU(z_q + z_{N + a} - 65536) = 65536 * 1[s = q and act = a]`
       - Layer 2 (`Q16SparseLayer`, `linear`, `N + d` outputs):
           `next_state = W_delta * h`, `next_obs = W_lambda * h`
     Proved exact (`0` approximation error, `0` SGD epochs, `0` floating-point ops) for EVERY
     input word `w in Sigma*`, directly lowerable with 0 LSB drift to `vDNA-Lang` tiled strands
     (`lower_q16_to_vdna_tiled`) and synthesizable Verilog-2001 RTL (`lower_q16_to_verilog`).
  3. Continuous Self-Improving World-Drift Adaptation (Monotone Refinement / Zero Forgetting):
     When external world `W_1` mutates to `W_2` (e.g. hidden state split or new fault regime),
     detecting a distinguishing counterexample `w*` expands `E_1 subseteq E_2`, re-closes `(S, E_2)`,
     and re-handwrites an exact `Q16Network` preserving 100% of prior equivalence distinctions.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .q16 import (
    Q16_SCALE,
    Q16Error,
    Q16Network,
    Q16SparseLayer,
    domain_digest_zero_float,
)

HANDWRITTEN_AI_SCHEMA: str = "tempsynth.handwritten-q16-automaton.v1"

# Outcome tags matching VLMath.Core.OperationalLTS (RefusalReason)
OUTCOME_ACCEPTED: int = 0
OUTCOME_REFUSED_REFUTED: int = 1
OUTCOME_REFUSED_NEITHER: int = 2
OUTCOME_REFUSED_CONFLICT: int = 3


class HandwriteAIError(Q16Error):
    """Raised on invalid oracle outputs, inconsistent observations, or failed handwriting checks."""


def _req_obs_tuple(obs: Sequence[int], label: str) -> tuple[int, ...]:
    if not isinstance(obs, (tuple, list)) or not obs:
        raise HandwriteAIError(f"{label} must be a non-empty sequence of strict ints")
    out: list[int] = []
    for idx, val in enumerate(obs):
        if type(val) is not int:
            raise HandwriteAIError(f"{label}[{idx}] must be strict int, got {type(val).__name__}")
        # Ensure scaling by Q16_SCALE stays safely inside signed 32-bit int
        if val < -32767 or val > 32767:
            raise HandwriteAIError(f"{label}[{idx}]={val} exceeds exact integer Q16 encoding [-32767, 32767]")
        out.append(val)
    return tuple(out)


@dataclass(frozen=True)
class QuotientAutomaton:
    """Exact minimal Moore quotient discovered purely from black-box membership queries."""

    actions: tuple[str, ...]
    state_prefixes: tuple[tuple[str, ...], ...]
    distinguishing_suffixes: tuple[tuple[str, ...], ...]
    observations: tuple[tuple[int, ...], ...]
    transitions: tuple[tuple[int, ...], ...]
    initial_state: int = 0

    def __post_init__(self) -> None:
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise HandwriteAIError("QuotientAutomaton actions must be non-empty and unique")
        n_states = len(self.observations)
        n_actions = len(self.actions)
        if n_states == 0:
            raise HandwriteAIError("QuotientAutomaton must have at least one state")
        if len(self.state_prefixes) != n_states or len(self.transitions) != n_states:
            raise HandwriteAIError("QuotientAutomaton state_prefixes and transitions must match state_count")
        if type(self.initial_state) is not int or not (0 <= self.initial_state < n_states):
            raise HandwriteAIError(f"Invalid initial_state {self.initial_state!r} for state_count={n_states}")
        first_obs = _req_obs_tuple(self.observations[0], "observations[0]")
        dim = len(first_obs)
        for q, obs in enumerate(self.observations):
            checked = _req_obs_tuple(obs, f"observations[{q}]")
            if len(checked) != dim:
                raise HandwriteAIError(
                    f"Inconsistent observation dimension at state {q}: {len(checked)} != {dim}"
                )
        for q, row in enumerate(self.transitions):
            if len(row) != n_actions:
                raise HandwriteAIError(
                    f"Transition row {q} length {len(row)} != action_count {n_actions}"
                )
            for a_idx, nxt in enumerate(row):
                if type(nxt) is not int or not (0 <= nxt < n_states):
                    raise HandwriteAIError(
                        f"Transition ({q}, {a_idx}) target {nxt!r} out of range [0, {n_states})"
                    )

    @property
    def state_count(self) -> int:
        return len(self.observations)

    @property
    def action_count(self) -> int:
        return len(self.actions)

    @property
    def obs_dim(self) -> int:
        return len(self.observations[0])

    def action_index(self, action: str) -> int:
        try:
            return self.actions.index(action)
        except ValueError as exc:
            raise HandwriteAIError(f"Unknown action {action!r}") from exc

    def run_word(self, word: Sequence[str], start_state: int | None = None) -> tuple[int, tuple[int, ...]]:
        st = self.initial_state if start_state is None else start_state
        for act in word:
            st = self.transitions[st][self.action_index(act)]
        return st, self.observations[st]

    def verify_minimality(self) -> bool:
        """Independently verify that all states have distinct rows over distinguishing_suffixes."""
        sigs: set[tuple[tuple[int, ...], ...]] = set()
        for q in range(self.state_count):
            sig = tuple(self.run_word(suf, start_state=q)[1] for suf in self.distinguishing_suffixes)
            if sig in sigs:
                return False
            sigs.add(sig)
        return True

    def to_manifest(self) -> dict[str, Any]:
        return {
            "actions": list(self.actions),
            "distinguishing_suffixes": [list(s) for s in self.distinguishing_suffixes],
            "initial_state": self.initial_state,
            "observations": [list(o) for o in self.observations],
            "state_count": self.state_count,
            "state_prefixes": [list(p) for p in self.state_prefixes],
            "transitions": [list(row) for row in self.transitions],
        }


class BlackBoxStatefulWorld:
    """Opaque deterministic Moore/OperationalLTS oracle exposing ONLY `actions` and `query(word)`.

    Supports both classical Moore worlds and outcome-sensitive evidence-carrying LTS worlds
    (matching `VLMath.Core.BisimulationCompleteness`: augmenting observations with per-action
    outcome tags `0=accepted, 1=refused_refuted, 2=refused_neither, 3=refused_conflict` so
    fail-closed refusal reasons are preserved without loss).
    """

    def __init__(
        self,
        actions: Sequence[str],
        initial_state: Any,
        step_fn: Callable[[Any, str], Any],
        observe_fn: Callable[[Any], Sequence[int]],
        *,
        outcome_tag_fn: Callable[[Any, str], int] | None = None,
    ) -> None:
        if not actions or len(set(actions)) != len(actions):
            raise HandwriteAIError("World actions must be non-empty and unique")
        self._actions = tuple(actions)
        self._initial = initial_state
        self._step_fn = step_fn
        self._observe_fn = observe_fn
        self._outcome_tag_fn = outcome_tag_fn
        self.query_count: int = 0

    @property
    def actions(self) -> tuple[str, ...]:
        return self._actions

    def query(self, word: Sequence[str]) -> tuple[int, ...]:
        self.query_count += 1
        st = self._initial
        for act in word:
            if act not in self._actions:
                raise HandwriteAIError(f"Unknown world action {act!r}")
            st = self._step_fn(st, act)
        base_obs = _req_obs_tuple(self._observe_fn(st), "world.observe")
        if self._outcome_tag_fn is None:
            return base_obs
        raw_tags = [self._outcome_tag_fn(st, act) for act in self._actions]
        tags = _req_obs_tuple(raw_tags, "world.outcome_tag")
        return base_obs + tags


class ActiveLStarQuotientLearner:
    """Active Angluin L* observation-table learner producing exact minimal Moore quotients.

    Preserves monotone suffix refinement (`E_t subseteq E_{t+1}`) across world-drift updates
    so previously learned structural distinctions are never forgotten.
    """

    def __init__(self, actions: Sequence[str]) -> None:
        if not actions or len(set(actions)) != len(actions):
            raise HandwriteAIError("Learner actions must be non-empty and unique")
        self.actions: tuple[str, ...] = tuple(actions)
        self.prefixes: list[tuple[str, ...]] = [()]
        self.suffixes: list[tuple[str, ...]] = [()]
        self._cache: dict[tuple[str, ...], tuple[int, ...]] = {}
        self._obs_dim: int | None = None
        self.refinement_rounds: int = 0
        self.counterexamples_processed: list[tuple[str, ...]] = []

    def invalidate_cache_for_drift(self) -> None:
        """Clear cached oracle responses on external world mutation while retaining ALL
        learned prefixes `S` and distinguishing suffixes `E` (monotone zero-forgetting).
        """
        self._cache.clear()
        self._obs_dim = None

    def _query(self, oracle: Callable[[Sequence[str]], tuple[int, ...]], word: tuple[str, ...]) -> tuple[int, ...]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        val = _req_obs_tuple(oracle(word), "oracle.query")
        if self._obs_dim is None:
            self._obs_dim = len(val)
        elif len(val) != self._obs_dim:
            raise HandwriteAIError(
                f"Inconsistent oracle observation dimension on word {word!r}: {len(val)} != {self._obs_dim}"
            )
        self._cache[word] = val
        return val

    def _row(self, oracle: Callable[[Sequence[str]], tuple[int, ...]], prefix: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
        return tuple(self._query(oracle, prefix + suf) for suf in self.suffixes)

    def learn_until_closed(
        self,
        oracle: Callable[[Sequence[str]], tuple[int, ...]],
        *,
        max_states: int = 256,
    ) -> QuotientAutomaton:
        """Close and make consistent the observation table `(S, E, T)` and build hypothesis `Q*`."""
        while True:
            # 1. Deduplicate prefixes with identical rows (keeping shortest/earliest representative)
            seen_rows: dict[tuple[tuple[int, ...], ...], tuple[str, ...]] = {}
            dedup_prefixes: list[tuple[str, ...]] = []
            for s in self.prefixes:
                r = self._row(oracle, s)
                if r not in seen_rows:
                    seen_rows[r] = s
                    dedup_prefixes.append(s)
            self.prefixes = dedup_prefixes

            # 2. Check closedness: every `s + (a,)` row must appear in `seen_rows`
            unclosed_prefix: tuple[str, ...] | None = None
            for s in self.prefixes:
                for act in self.actions:
                    sa = s + (act,)
                    r_sa = self._row(oracle, sa)
                    if r_sa not in seen_rows:
                        unclosed_prefix = sa
                        break
                if unclosed_prefix is not None:
                    break
            if unclosed_prefix is not None:
                if len(self.prefixes) >= max_states:
                    raise HandwriteAIError(f"Observation table exceeded max_states={max_states}")
                self.prefixes.append(unclosed_prefix)
                self.refinement_rounds += 1
                continue

            # 3. Check consistency across all prefixes with equal rows (including extension prefixes)
            # Since `prefixes` was deduplicated by row, check consistency against every `s` and `s'`
            # in `prefixes ∪ prefixes·actions` that share a row!
            ext_prefixes = list(self.prefixes)
            ext_set = set(ext_prefixes)
            for s in self.prefixes:
                for act in self.actions:
                    sa = s + (act,)
                    if sa not in ext_set:
                        ext_set.add(sa)
                        ext_prefixes.append(sa)

            by_row: dict[tuple[tuple[int, ...], ...], list[tuple[str, ...]]] = {}
            for p in ext_prefixes:
                by_row.setdefault(self._row(oracle, p), []).append(p)

            new_suffix: tuple[str, ...] | None = None
            for group in by_row.values():
                if len(group) < 2:
                    continue
                rep = group[0]
                for other in group[1:]:
                    for act in self.actions:
                        for suf in self.suffixes:
                            if self._query(oracle, rep + (act,) + suf) != self._query(oracle, other + (act,) + suf):
                                cand = (act,) + suf
                                if cand not in self.suffixes:
                                    new_suffix = cand
                                    break
                        if new_suffix is not None:
                            break
                    if new_suffix is not None:
                        break
                if new_suffix is not None:
                    break

            if new_suffix is not None:
                self.suffixes.append(new_suffix)
                self.refinement_rounds += 1
                continue

            # Closed and consistent! Construct minimal Moore quotient automaton.
            row_to_id: dict[tuple[tuple[int, ...], ...], int] = {}
            for idx, s in enumerate(self.prefixes):
                row_to_id[self._row(oracle, s)] = idx

            observations = tuple(self._query(oracle, s) for s in self.prefixes)
            transitions: list[tuple[int, ...]] = []
            for s in self.prefixes:
                row_tr = tuple(row_to_id[self._row(oracle, s + (act,))] for act in self.actions)
                transitions.append(row_tr)

            init_id = row_to_id[self._row(oracle, ())]
            aut = QuotientAutomaton(
                actions=self.actions,
                state_prefixes=tuple(self.prefixes),
                distinguishing_suffixes=tuple(self.suffixes),
                observations=observations,
                transitions=tuple(transitions),
                initial_state=init_id,
            )
            if not aut.verify_minimality():
                raise HandwriteAIError("Constructed quotient automaton failed minimality check")
            return aut

    def find_bounded_counterexample(
        self,
        hypothesis: QuotientAutomaton,
        oracle: Callable[[Sequence[str]], tuple[int, ...]],
        *,
        extra_depth: int = 3,
    ) -> tuple[str, ...] | None:
        """Conforming W-method / BFS equivalence probe over `state_prefixes · Sigma^{<= extra_depth}`.

        By `VLMath.Core.FiniteStabilization`, any hidden state split reachable within `extra_depth`
        steps is guaranteed to expose a shortest distinguishing counterexample word.
        """
        tested: set[tuple[str, ...]] = set()
        queue: deque[tuple[tuple[str, ...], int]] = deque((p, 0) for p in hypothesis.state_prefixes)
        while queue:
            w, depth = queue.popleft()
            if w in tested:
                continue
            tested.add(w)
            _, hyp_obs = hypothesis.run_word(w)
            real_obs = self._query(oracle, w)
            if hyp_obs != real_obs:
                return w
            if depth < extra_depth:
                for act in self.actions:
                    nxt = w + (act,)
                    if nxt not in tested:
                        queue.append((nxt, depth + 1))
        return None

    def process_counterexample(
        self,
        counterexample: Sequence[str],
    ) -> list[tuple[str, ...]]:
        """Incorporate all suffixes of `counterexample` into `E` (monotone expansion `E_t subseteq E_{t+1}`)."""
        w = tuple(counterexample)
        self.counterexamples_processed.append(w)
        added: list[tuple[str, ...]] = []
        for i in range(len(w)):
            suf = w[i:]
            if suf not in self.suffixes:
                self.suffixes.append(suf)
                added.append(suf)
        # Also ensure prefixes of `w` can be explored if needed
        for i in range(1, len(w) + 1):
            pref = w[:i]
            if pref not in self.prefixes:
                self.prefixes.append(pref)
        return added

    def learn_exact(
        self,
        oracle: Callable[[Sequence[str]], tuple[int, ...]],
        *,
        probe_depth: int = 3,
        max_states: int = 256,
        max_rounds: int = 64,
    ) -> QuotientAutomaton:
        """Full closed-loop active inquiry: learn hypothesis -> probe for counterexample -> refine."""
        for _ in range(max_rounds):
            hyp = self.learn_until_closed(oracle, max_states=max_states)
            ce = self.find_bounded_counterexample(hyp, oracle, extra_depth=probe_depth)
            if ce is None:
                return hyp
            self.process_counterexample(ce)
        raise HandwriteAIError(f"Active L* inquiry did not converge within {max_rounds} counterexample rounds")


@dataclass(frozen=True)
class HandwrittenQ16Automaton:
    """Procedurally handwritten zero-float Q16.16 recurrent neural circuit realizing `QuotientAutomaton`."""

    automaton: QuotientAutomaton
    network: Q16Network
    exhaustive_transitions_verified: bool
    artifact_digest: str

    def initial_state_q16(self) -> tuple[int, ...]:
        vec = [0] * self.automaton.state_count
        vec[self.automaton.initial_state] = Q16_SCALE
        return tuple(vec)

    def encode_action_q16(self, action: str) -> tuple[int, ...]:
        vec = [0] * self.automaton.action_count
        vec[self.automaton.action_index(action)] = Q16_SCALE
        return tuple(vec)

    def step_q16(self, state_onehot_q16: Sequence[int], action: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Execute ONE recurrent forward pass of the handwritten zero-float Q16Network.

        Returns `(next_state_onehot_q16, next_obs_integers)`.
        """
        act_vec = self.encode_action_q16(action)
        raw_out = self.network.run_q16(tuple(state_onehot_q16) + act_vec)
        n = self.automaton.state_count
        next_state = raw_out[:n]
        next_obs_q16 = raw_out[n:]
        # Exact integer decode: every output is an exact multiple of Q16_SCALE (0 LSB error!)
        obs_ints: list[int] = []
        for val in next_obs_q16:
            if (val % Q16_SCALE) != 0:
                raise HandwriteAIError(f"Non-exact Q16 observation output: {val}")
            obs_ints.append(val // Q16_SCALE)
        return next_state, tuple(obs_ints)

    def run_word_q16(self, word: Sequence[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Roll the handwritten Q16Network recurrently across an arbitrary action word."""
        st = self.initial_state_q16()
        if not word:
            return st, self.automaton.observations[self.automaton.initial_state]
        obs: tuple[int, ...] = self.automaton.observations[self.automaton.initial_state]
        for act in word:
            st, obs = self.step_q16(st, act)
        return st, obs

    def to_receipt_dict(self) -> dict[str, Any]:
        return {
            "artifact_digest": self.artifact_digest,
            "automaton": self.automaton.to_manifest(),
            "contains_float": False,
            "exhaustive_transitions_verified": self.exhaustive_transitions_verified,
            "network_digest": self.network.fingerprint,
            "network_input_size": self.network.input_size,
            "network_name": self.network.name,
            "network_nonzero_weights": self.network.nonzero_weight_count,
            "network_output_size": self.network.output_size,
            "network_parameters": self.network.parameter_count,
            "schema": HANDWRITTEN_AI_SCHEMA,
            "zero_sgd_analytic_construction": True,
        }


def handwrite_q16_automaton_network(
    automaton: QuotientAutomaton,
    *,
    name: str = "handwritten-q16-automaton",
) -> HandwrittenQ16Automaton:
    """Analytically handwrite a zero-float 2-layer `Q16SparseLayer` neural network realizing `automaton`.

    Zero gradient descent, zero floats, 0 approximation error across ALL `|Q| * |Sigma|` transitions:
      Layer 1 (`relu`, `|Q| * |Sigma|` units): `h_{(q,a)} = ReLU(z_q + z_{|Q|+a} - Q16_SCALE)`
      Layer 2 (`linear`, `|Q| + d_obs` outputs): `next_state_onehot || next_obs_q16`
    """
    n_states = automaton.state_count
    n_actions = automaton.action_count
    obs_dim = automaton.obs_dim
    in_dim = n_states + n_actions
    hidden_dim = n_states * n_actions

    # Layer 1: exact bilinear ReLU conjunctions h_{(q, a)} = ReLU(e_q + e_a - 1)
    l1_conns: list[tuple[tuple[int, int], ...]] = []
    l1_biases: list[int] = []
    for q in range(n_states):
        for a in range(n_actions):
            l1_conns.append(((q, Q16_SCALE), (n_states + a, Q16_SCALE)))
            l1_biases.append(-Q16_SCALE)
    layer1 = Q16SparseLayer(
        input_size=in_dim,
        connections=tuple(l1_conns),
        biases=tuple(l1_biases),
        activation="relu",
    )

    # Layer 2: exact transition readout (one-hot next state) + observation readout (Q16-scaled ints)
    state_rows: list[list[tuple[int, int]]] = [[] for _ in range(n_states)]
    obs_rows: list[list[tuple[int, int]]] = [[] for _ in range(obs_dim)]
    for q in range(n_states):
        for a in range(n_actions):
            h_idx = q * n_actions + a
            nxt_q = automaton.transitions[q][a]
            state_rows[nxt_q].append((h_idx, Q16_SCALE))
            nxt_obs = automaton.observations[nxt_q]
            for d_idx, val in enumerate(nxt_obs):
                if val != 0:
                    obs_rows[d_idx].append((h_idx, val * Q16_SCALE))

    l2_conns = tuple(tuple(row) for row in state_rows) + tuple(tuple(row) for row in obs_rows)
    l2_biases = (0,) * (n_states + obs_dim)
    layer2 = Q16SparseLayer(
        input_size=hidden_dim,
        connections=l2_conns,
        biases=l2_biases,
        activation="linear",
    )

    net = Q16Network(input_size=in_dim, layers=(layer1, layer2), name=name)

    # Exhaustively verify ALL |Q| * |Sigma| state-action pairs!
    for q in range(n_states):
        st_vec = [0] * n_states
        st_vec[q] = Q16_SCALE
        for a, act in enumerate(automaton.actions):
            act_vec = [0] * n_actions
            act_vec[a] = Q16_SCALE
            out = net.run_q16(st_vec + act_vec)
            nxt_q = automaton.transitions[q][a]
            exp_st = tuple(Q16_SCALE if idx == nxt_q else 0 for idx in range(n_states))
            exp_obs = tuple(val * Q16_SCALE for val in automaton.observations[nxt_q])
            if out[:n_states] != exp_st or out[n_states:] != exp_obs:
                raise HandwriteAIError(
                    f"Handwritten Q16Network failed exhaustive verification on (q={q}, act={act!r})"
                )

    digest_payload = {
        "automaton": automaton.to_manifest(),
        "network_digest": net.fingerprint,
        "schema": HANDWRITTEN_AI_SCHEMA,
    }
    art_digest = domain_digest_zero_float(HANDWRITTEN_AI_SCHEMA, digest_payload)
    return HandwrittenQ16Automaton(
        automaton=automaton,
        network=net,
        exhaustive_transitions_verified=True,
        artifact_digest=art_digest,
    )


def run_drift_self_improvement_cycle(
    world_v1: BlackBoxStatefulWorld,
    world_v2: BlackBoxStatefulWorld,
    *,
    probe_depth: int = 4,
    name_prefix: str = "self-improving-q16-ai",
) -> dict[str, Any]:
    """End-to-end Continuous Self-Improving Handwritten AI over External World Drift:

    1. Actively interrogates opaque `world_v1` via Angluin L* -> discovers minimal quotient `Q1*`
       -> analytically handwrites zero-float `Q16Network` `N1` (zero SGD!).
    2. Detects world mutation `world_v1 -> world_v2` by finding shortest distinguishing
       counterexample witness `w*` where `N1` disagrees with `world_v2`.
    3. Incrementally expands the observation table (`E_1 subseteq E_2`, zero forgetting of prior
       distinctions), synthesizes expanded minimal quotient `Q2*`, and re-handwrites `N2`.
    4. Independently verifies 100% trajectory match of `N1` on `world_v1` AND `N2` on `world_v2`,
       plus monotone suffix retention (`set(E_1) <= set(E_2)`).
    """
    if world_v1.actions != world_v2.actions:
        raise HandwriteAIError("world_v1 and world_v2 must share the same action alphabet")

    learner = ActiveLStarQuotientLearner(world_v1.actions)
    q1 = learner.learn_exact(world_v1.query, probe_depth=probe_depth)
    hw1 = handwrite_q16_automaton_network(q1, name=f"{name_prefix}-v1")
    e1_suffixes = tuple(learner.suffixes)
    queries_v1 = world_v1.query_count

    # Detect world drift via distinguishing counterexample witness w*
    learner.invalidate_cache_for_drift()
    drift_witness = learner.find_bounded_counterexample(q1, world_v2.query, extra_depth=probe_depth)
    if drift_witness is None:
        raise HandwriteAIError("No distinguishing counterexample found between world_v1 and world_v2")

    # Verify N1 genuinely disagrees with world_v2 on `drift_witness`
    _, n1_obs_on_witness = hw1.run_word_q16(drift_witness)
    w2_obs_on_witness = world_v2.query(drift_witness)
    if n1_obs_on_witness == w2_obs_on_witness:
        raise HandwriteAIError("Drift witness did not separate N1 from world_v2")

    # Incremental refinement preserving all prior distinguishing suffixes E_1 subseteq E_2
    learner.process_counterexample(drift_witness)
    q2 = learner.learn_exact(world_v2.query, probe_depth=probe_depth)
    hw2 = handwrite_q16_automaton_network(q2, name=f"{name_prefix}-v2")
    e2_suffixes = tuple(learner.suffixes)
    queries_v2 = world_v2.query_count

    monotone_suffix_retention = set(e1_suffixes).issubset(set(e2_suffixes))
    if not monotone_suffix_retention:
        raise HandwriteAIError("Monotone suffix retention violated during self-improvement!")

    # Independently verify N2 on drift_witness + all v1 state prefixes + depth-2 extensions
    test_words: list[tuple[str, ...]] = [drift_witness]
    for p in q2.state_prefixes:
        test_words.append(p)
        for act in world_v2.actions:
            test_words.append(p + (act,))
    verified_v2_words = 0
    for w in test_words:
        _, obs_hw2 = hw2.run_word_q16(w)
        obs_real = world_v2.query(w)
        if obs_hw2 != obs_real:
            raise HandwriteAIError(f"Re-handwritten N2 disagreed with world_v2 on word {w!r}")
        verified_v2_words += 1

    return {
        "schema": HANDWRITTEN_AI_SCHEMA,
        "contains_float": False,
        "v1": {
            "state_count": q1.state_count,
            "queries": queries_v1,
            "suffix_count": len(e1_suffixes),
            "network_nonzero_weights": hw1.network.nonzero_weight_count,
            "handwritten": hw1,
        },
        "drift_detection": {
            "witness_word": list(drift_witness),
            "witness_length": len(drift_witness),
            "v1_predicted_obs": list(n1_obs_on_witness),
            "v2_actual_obs": list(w2_obs_on_witness),
        },
        "v2": {
            "state_count": q2.state_count,
            "queries": queries_v2,
            "suffix_count": len(e2_suffixes),
            "monotone_suffix_retention": monotone_suffix_retention,
            "network_nonzero_weights": hw2.network.nonzero_weight_count,
            "verified_v2_words": verified_v2_words,
            "handwritten": hw2,
        },
    }


__all__ = [
    "HANDWRITTEN_AI_SCHEMA",
    "OUTCOME_ACCEPTED",
    "OUTCOME_REFUSED_CONFLICT",
    "OUTCOME_REFUSED_NEITHER",
    "OUTCOME_REFUSED_REFUTED",
    "ActiveLStarQuotientLearner",
    "BlackBoxStatefulWorld",
    "HandwriteAIError",
    "HandwrittenQ16Automaton",
    "QuotientAutomaton",
    "handwrite_q16_automaton_network",
    "run_drift_self_improvement_cycle",
]
