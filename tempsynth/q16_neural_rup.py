r"""Phase 1 (Leap 1 + Leap 4.2): Zero-Float Q16.16 Neural RUP Verifiers & Orthogonal Direct-Sum Graft.

Strictly zero-float pure-integer implementation (passes strict AST zero-float audit:
zero float literals, zero true division `/`, zero `float()`, zero `math` imports).

Governing Equations (Kernel-Proved in Lean 4.36.0 `VLMath.Core.Q16NeuralRUPSoundness`
and `VLMath.Core.UniversalQ16TransformerSoundness`):

  1. Tier 1 — Formula-Compiled Q16.16 ReLU Neural RUP Verifier (`Q16NeuralRUPVerifier`):
     For S = 2^16 = 65536 and literal state x in {0, S}^{2N}:
       h_{C,u}(x) = ReLU( sum_{l in C \ {u}} x(~l) - (|C| - 2) * S )    [q16_clause_neuron_exact]
       r_l        = ReLU( S - (x_l + sum_{C} h_{C,l}(x)) )              [q16_clamp_reLU_exact]
       x'_l       = ReLU( S - r_l ) = S - r_l
       c_v        = ReLU( S - r_{2v} - r_{2v+1} )                       [q16_conflict_from_complement_exact]
     Compiles directly to a 3-layer pure-ReLU `Q16Network` (lowerable to vDNA-Lang & Verilog-2001 RTL).

  2. Tier 2 — Fixed-Weight Universal Ternary Q16.16 Binary-Attention Transformer
     (`HardenedUniversalQ16Transformer`):
     Single formula-agnostic fixed-weight network with weights strictly in {-S, 0, +S},
     d_model = 2N + 2, internal anti-spoof clause length k_j * S = sum_l c_{j,l},
     2-ReLU Heaviside H(z) = ReLU(z + S) - ReLU(z), Big-M-free masked monotone FFN:
       u_l   = sum_j c_{j,l} * H((f_j(a) - k_j + 1) * S)
       a'_l  = S - ReLU(S - (a_l + ReLU(clamp(u_l) - a_{~l})))
       conf' = clamp(conf + sum_j H((f_j(a) - k_j) * S) + sum_v ReLU(a'_{2v} + a'_{2v+1} - S))
     Supports full DRAT (RUP + RAT + clause deletion) and prompt-encoded RUP verification.

  3. Tier 2 Kronecker Attention Primitive (`q16_binary_attn_kronecker`):
     For bipolar q, k in {-S, +S}^d (d >= 1):
       ReLU(dot_Q16(q, k) - (d - 1) * S) = S  iff  q = k  else 0.       [universal_binary_attn_kronecker_exact]

  4. Orthogonal Direct-Sum Residual Graft (`OrthogonalDirectSumGraft`):
     W_ext = block_diag(W_sem, W_alg) with W2[:d_sem, h_sem:] == 0
     => Pi_sem(W_ext(x_sem (+) x_alg)) == W_sem(x_sem) with 0 LSB drift unconditionally.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .q16 import (
    I32_MAX,
    I32_MIN,
    Q16_SCALE,
    Q16Error,
    Q16Network,
    Q16SparseLayer,
    clamp_i32,
    domain_digest_zero_float,
    q16_mac_tie_even,
)

Q16_ONE: int = Q16_SCALE
Q16_NEURAL_RUP_SCHEMA: str = "tempsynth.q16-neural-rup.v1"
UNIVERSAL_Q16_DRAT_SCHEMA: str = "tempsynth.universal-q16-drat.v1"


def lit_to_idx(lit: int, max_vars: int | None = None) -> int:
    """Map DIMACS literal (+v -> 2*(v-1), -v -> 2*(v-1)+1) with strict bounds validation."""
    if type(lit) is not int or lit == 0:
        raise Q16Error(f"Invalid DIMACS literal {lit!r}: must be a non-zero strict int")
    v = abs(lit) - 1
    if max_vars is not None:
        if type(max_vars) is not int or max_vars < 1:
            raise Q16Error(f"max_vars must be a positive strict int, got {max_vars!r}")
        if v >= max_vars:
            raise Q16Error(f"Literal {lit} exceeds max_vars={max_vars}")
    return (v << 1) if lit > 0 else ((v << 1) + 1)


def idx_to_lit(idx: int) -> int:
    """Inverse of `lit_to_idx`: 2*v -> +(v+1), 2*v+1 -> -(v+1)."""
    if type(idx) is not int or idx < 0:
        raise Q16Error(f"Literal index must be a non-negative strict int, got {idx!r}")
    v = (idx >> 1) + 1
    return v if (idx & 1) == 0 else -v


def is_tautological_clause(clause: Sequence[int]) -> bool:
    """Return True iff `clause` contains both `lit` and `-lit` for some literal."""
    seen: set[int] = set()
    for lit in clause:
        if (-lit) in seen:
            return True
        seen.add(lit)
    return False


def normalize_clause(
    clause: Sequence[int],
    max_vars: int,
    *,
    reject_tautologies: bool = False,
) -> tuple[int, ...]:
    """Validate, deduplicate (order-preserving), and optionally check non-tautology of a DIMACS clause."""
    seen: list[int] = []
    seen_set: set[int] = set()
    for lit in clause:
        lit_to_idx(lit, max_vars=max_vars)
        if lit not in seen_set:
            if reject_tautologies and (-lit) in seen_set:
                raise Q16Error(f"Tautological clause rejected in Tier 1 verifier: {list(clause)!r}")
            seen_set.add(lit)
            seen.append(lit)
    return tuple(seen)


def q16_relu_int(z: int) -> int:
    return z if z > 0 else 0


def q16_heaviside_int(z: int) -> int:
    """Exact 2-ReLU Heaviside step on S*Z: H(m*S) = S iff m >= 0 else 0."""
    return q16_relu_int(z + Q16_ONE) - q16_relu_int(z)


def q16_clamp_unit_int(z: int) -> int:
    """Exact 2-ReLU saturation on S*N: clamp(m*S) = S iff m >= 1 else 0."""
    return q16_relu_int(z) - q16_relu_int(z - Q16_ONE)


def q16_bipolar_dot(q: Sequence[int], k: Sequence[int]) -> int:
    """Exact Q16 scaled dot product for bipolar vectors in {-S, +S}^d."""
    if len(q) != len(k) or len(q) == 0:
        raise Q16Error("q16_bipolar_dot requires non-empty equal-length vectors")
    acc = 0
    for a, b in zip(q, k):
        if a not in (-Q16_ONE, Q16_ONE) or b not in (-Q16_ONE, Q16_ONE):
            raise Q16Error("q16_bipolar_dot inputs must be strictly bipolar in {-65536, +65536}")
        # (a * b) / Q16_ONE is exact +/- Q16_ONE
        acc += Q16_ONE if a == b else -Q16_ONE
    return acc


def q16_binary_attn_kronecker(q: Sequence[int], k: Sequence[int]) -> int:
    """Exact fixed-weight Binary-Attention Kronecker gate matching `universal_binary_attn_kronecker_exact`."""
    d = len(q)
    dot = q16_bipolar_dot(q, k)
    return q16_relu_int(dot - (d - 1) * Q16_ONE)


# ============================================================================
# 1. Tier 1: Formula-Compiled Pure-ReLU Q16.16 Neural RUP Verifier
# ============================================================================


@dataclass(frozen=True)
class Q16NeuralRUPCompilation:
    """Compiled 3-layer pure-ReLU `Q16Network` and metadata for a CNF formula."""

    n_vars: int
    clauses: tuple[tuple[int, ...], ...]
    network: Q16Network
    unit_neuron_count: int
    direct_conflict_neuron_count: int

    def to_receipt_dict(self) -> dict[str, Any]:
        return {
            "clause_count": len(self.clauses),
            "contains_float": False,
            "direct_conflict_neuron_count": self.direct_conflict_neuron_count,
            "layer_count": len(self.network.layers),
            "n_vars": self.n_vars,
            "network_digest": self.network.fingerprint,
            "nonzero_weight_count": self.network.nonzero_weight_count,
            "parameter_count": self.network.parameter_count,
            "schema": Q16_NEURAL_RUP_SCHEMA,
            "unit_neuron_count": self.unit_neuron_count,
        }


def compile_cnf_to_q16_rup_network(
    clauses: Sequence[Sequence[int]],
    n_vars: int,
    *,
    name: str = "q16_neural_rup_verifier",
    reject_tautologies: bool = True,
) -> Q16NeuralRUPCompilation:
    """Compile an arbitrary non-tautological CNF into a 3-layer pure-ReLU `Q16Network`.

    Input vector:  x in {0, 65536}^{2*n_vars} (active derived literal indicator).
    Output vector: length (2*n_vars + n_vars + 1):
      - out[0 .. 2N-1]:     x'_l in {0, 65536} (monotonically updated literal state)
      - out[2N .. 3N-1]:    c_v  in {0, 65536} (per-variable contradiction readout)
      - out[3N]:            c_dir >= 0          (direct falsified-clause conflict readout)
    """
    if type(n_vars) is not int or n_vars < 1:
        raise Q16Error(f"n_vars must be a positive strict int, got {n_vars!r}")
    lit_dim = n_vars << 1
    norm_clauses = tuple(
        normalize_clause(c, n_vars, reject_tautologies=reject_tautologies) for c in clauses
    )

    # Layer 1 (ReLU):
    #   [0 .. 2N-1]: literal identity passthroughs p_l(x) = ReLU(x_l)
    #   [2N .. 2N+U-1]: clause unit-implication neurons h_{C,u}(x)
    #   [2N+U .. 2N+U+M-1]: direct falsified-clause neurons d_C(x)
    l1_conns: list[tuple[tuple[int, int], ...]] = []
    l1_biases: list[int] = []

    for l_idx in range(lit_dim):
        l1_conns.append(((l_idx, Q16_ONE),))
        l1_biases.append(0)

    unit_targets: list[list[int]] = [[] for _ in range(lit_dim)]
    unit_count = 0
    for clause in norm_clauses:
        k = len(clause)
        if k == 0:
            continue
        bias_val = -(k - 2) * Q16_ONE
        if bias_val < I32_MIN or bias_val > I32_MAX:
            raise Q16Error(f"Clause length {k} exceeds int32 bias range")
        for u in clause:
            u_idx = lit_to_idx(u, max_vars=n_vars)
            row = tuple(
                sorted(
                    (lit_to_idx(-other, max_vars=n_vars), Q16_ONE)
                    for other in clause
                    if other != u
                )
            )
            neuron_idx = len(l1_conns)
            l1_conns.append(row)
            l1_biases.append(bias_val)
            unit_targets[u_idx].append(neuron_idx)
            unit_count += 1

    direct_indices: list[int] = []
    for clause in norm_clauses:
        k = len(clause)
        bias_val = -(k - 1) * Q16_ONE
        if bias_val < I32_MIN or bias_val > I32_MAX:
            raise Q16Error(f"Clause length {k} exceeds int32 bias range")
        row = tuple(sorted((lit_to_idx(-lit, max_vars=n_vars), Q16_ONE) for lit in clause))
        neuron_idx = len(l1_conns)
        l1_conns.append(row)
        l1_biases.append(bias_val)
        direct_indices.append(neuron_idx)

    l1 = Q16SparseLayer(
        input_size=lit_dim,
        connections=tuple(l1_conns),
        biases=tuple(l1_biases),
        activation="relu",
    )

    # Layer 2 (ReLU):
    #   [0 .. 2N-1]: complement clamp r_l = ReLU(S - x_l - sum h_{C,l})
    #   [2N]:        direct conflict sum d_tot = ReLU(sum d_C)
    l2_conns: list[tuple[tuple[int, int], ...]] = []
    l2_biases: list[int] = []
    for l_idx in range(lit_dim):
        terms = [(l_idx, -Q16_ONE)] + [(n_idx, -Q16_ONE) for n_idx in unit_targets[l_idx]]
        l2_conns.append(tuple(terms))
        l2_biases.append(Q16_ONE)

    l2_conns.append(tuple((d_idx, Q16_ONE) for d_idx in direct_indices))
    l2_biases.append(0)

    l2 = Q16SparseLayer(
        input_size=l1.output_size,
        connections=tuple(l2_conns),
        biases=tuple(l2_biases),
        activation="relu",
    )

    # Layer 3 (ReLU):
    #   [0 .. 2N-1]: x'_l = ReLU(S - r_l)
    #   [2N .. 3N-1]: c_v = ReLU(S - r_{2v} - r_{2v+1})
    #   [3N]: c_dir = ReLU(d_tot)
    l3_conns: list[tuple[tuple[int, int], ...]] = []
    l3_biases: list[int] = []
    for l_idx in range(lit_dim):
        l3_conns.append(((l_idx, -Q16_ONE),))
        l3_biases.append(Q16_ONE)
    for v in range(n_vars):
        pos_idx = v << 1
        neg_idx = pos_idx + 1
        l3_conns.append(((pos_idx, -Q16_ONE), (neg_idx, -Q16_ONE)))
        l3_biases.append(Q16_ONE)
    l3_conns.append(((lit_dim, Q16_ONE),))
    l3_biases.append(0)

    l3 = Q16SparseLayer(
        input_size=l2.output_size,
        connections=tuple(l3_conns),
        biases=tuple(l3_biases),
        activation="relu",
    )

    net = Q16Network(input_size=lit_dim, layers=(l1, l2, l3), name=name)
    return Q16NeuralRUPCompilation(
        n_vars=n_vars,
        clauses=norm_clauses,
        network=net,
        unit_neuron_count=unit_count,
        direct_conflict_neuron_count=len(direct_indices),
    )


class Q16NeuralRUPVerifier:
    """Tier 1 Q16.16 Pure-ReLU Neural RUP Verifier backed by a compiled `Q16Network`."""

    def __init__(
        self,
        clauses: Sequence[Sequence[int]],
        n_vars: int,
        *,
        name: str = "q16_neural_rup_verifier",
        reject_tautologies: bool = True,
    ) -> None:
        self.n_vars = n_vars
        self.lit_dim = n_vars << 1
        self.name = name
        self.reject_tautologies = reject_tautologies
        self._clauses: list[tuple[int, ...]] = [
            normalize_clause(c, n_vars, reject_tautologies=reject_tautologies) for c in clauses
        ]
        self._compilation: Q16NeuralRUPCompilation = compile_cnf_to_q16_rup_network(
            self._clauses, n_vars, name=name, reject_tautologies=reject_tautologies
        )

    @property
    def compilation(self) -> Q16NeuralRUPCompilation:
        return self._compilation

    @property
    def network(self) -> Q16Network:
        return self._compilation.network

    @property
    def clauses(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self._clauses)

    def encode_candidate_state(self, candidate_clause: Sequence[int]) -> tuple[int, ...]:
        """Encode initial Q16 state vector falsifying every literal of `candidate_clause`."""
        state = [0] * self.lit_dim
        for lit in candidate_clause:
            neg_idx = lit_to_idx(-lit, max_vars=self.n_vars)
            state[neg_idx] = Q16_ONE
        return tuple(state)

    def step_q16(self, state: Sequence[int]) -> tuple[tuple[int, ...], bool]:
        """Run 1 forward pass of the compiled `Q16Network`, returning `(next_state, conflict)`."""
        out = self._compilation.network.run_q16(state)
        next_state = out[: self.lit_dim]
        var_conflicts = out[self.lit_dim : self.lit_dim + self.n_vars]
        direct_conflict = out[self.lit_dim + self.n_vars]
        has_conflict = direct_conflict > 0 or any(c > 0 for c in var_conflicts)
        return next_state, has_conflict

    def verify_rup_step(self, candidate_clause: Sequence[int]) -> tuple[bool, int]:
        """Iteratively execute the compiled `Q16Network` until conflict or fixed point."""
        state = self.encode_candidate_state(candidate_clause)
        for step_idx in range(1, self.n_vars + 3):
            next_state, conflict = self.step_q16(state)
            if conflict:
                return True, step_idx
            if next_state == state:
                return False, step_idx
            state = next_state
        return False, self.n_vars + 2

    def append_clause(self, clause: Sequence[int]) -> Q16NeuralRUPCompilation:
        """Append a newly certified RUP clause via orthogonal Layer-1 row extension."""
        norm = normalize_clause(clause, self.n_vars, reject_tautologies=self.reject_tautologies)
        self._clauses.append(norm)
        self._compilation = compile_cnf_to_q16_rup_network(
            self._clauses,
            self.n_vars,
            name=self.name,
            reject_tautologies=self.reject_tautologies,
        )
        return self._compilation

    def verify_rup_proof(self, proof_clauses: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Verify an entire sequence of RUP steps ending in the empty clause `[]`."""
        working = Q16NeuralRUPVerifier(
            self._clauses,
            self.n_vars,
            name=self.name,
            reject_tautologies=self.reject_tautologies,
        )
        total_passes = 0
        derived_empty = False
        for step_num, clause in enumerate(proof_clauses):
            ok, passes = working.verify_rup_step(clause)
            total_passes += passes
            if not ok:
                return {
                    "contains_float": False,
                    "derived_empty": False,
                    "failed_step": step_num,
                    "steps_verified": step_num,
                    "total_network_passes": total_passes,
                    "verified": False,
                }
            if len(clause) == 0:
                derived_empty = True
                return {
                    "contains_float": False,
                    "derived_empty": True,
                    "failed_step": -1,
                    "final_network_digest": working.network.fingerprint,
                    "steps_verified": step_num + 1,
                    "total_network_passes": total_passes,
                    "verified": True,
                }
            # A verified tautological RUP lemma adds zero semantic constraints to F;
            # skip appending it so strict non-tautological Tier 1 compilation stays sound.
            if not (self.reject_tautologies and is_tautological_clause(clause)):
                working.append_clause(clause)
        return {
            "contains_float": False,
            "derived_empty": derived_empty,
            "failed_step": len(proof_clauses),
            "steps_verified": len(proof_clauses),
            "total_network_passes": total_passes,
            "verified": False,
        }


# ============================================================================
# 2. Tier 2: Hardened Fixed-Weight Universal Ternary Q16.16 Transformer
# ============================================================================


def _q16_dot_shift16(row: Sequence[int], vec: Sequence[int]) -> int:
    """Exact zero-float Q16.16 inner product `(sum a_i * b_i) >> 16`."""
    acc = 0
    for a, b in zip(row, vec):
        if a != 0 and b != 0:
            acc += a * b
    return acc >> 16


def q16_matmul_pure(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> list[list[int]]:
    """Exact zero-float Q16.16 matrix multiplication `(A @ B) >> 16` in pure Python ints."""
    if not A or not B or not B[0]:
        raise Q16Error("q16_matmul_pure requires non-empty 2D matrices")
    k_dim = len(A[0])
    if len(B) != k_dim:
        raise Q16Error(f"Matrix shape mismatch: ({len(A)}, {k_dim}) vs ({len(B)}, {len(B[0])})")
    n_cols = len(B[0])
    b_cols = [[B[k][j] for k in range(k_dim)] for j in range(n_cols)]
    out: list[list[int]] = []
    for row in A:
        out.append([_q16_dot_shift16(row, col) for col in b_cols])
    return out


class HardenedUniversalQ16Transformer:
    """Fixed-weight formula-agnostic Ternary Q16.16 Binary-Attention Transformer Verifier.

    Every weight lies strictly in `{-65536, 0, +65536}` (`assert_ternary`).
    Clause length `k_j * S = sum(c_j)` is computed INTERNALLY by fixed all-ones
    ternary columns in `W_KA` and `W_KB` (zero external length-spoofing surface).
    Bit-identical (0 LSB) to `universal_q16_rup_core.v` (RTL), Rust `vl-core`,
    and 0-import `vl_wasm.wasm`.
    """

    def __init__(self, max_vars: int) -> None:
        if type(max_vars) is not int or max_vars < 1:
            raise Q16Error(f"max_vars must be a positive strict int, got {max_vars!r}")
        self.N: int = max_vars
        self.L: int = max_vars << 1
        # Token layout: [0..L-1]: literal vector | [L]: is_state | [L+1]: conflict (state) / is_clause (clause)
        self.d_model: int = self.L + 2
        L, d = self.L, self.d_model

        self.W_QA: list[list[int]] = [[0] * (L + 2) for _ in range(d)]
        self.W_KA: list[list[int]] = [[0] * (L + 2) for _ in range(d)]
        self.W_VA: list[list[int]] = [[0] * L for _ in range(d)]

        self.W_QB: list[list[int]] = [[0] * (L + 1) for _ in range(d)]
        self.W_KB: list[list[int]] = [[0] * (L + 1) for _ in range(d)]
        self.W_VB: list[list[int]] = [[0] for _ in range(d)]

        self.W_neg: list[list[int]] = [[0] * L for _ in range(L)]
        self.W_var_conf: list[list[int]] = [[0] * L for _ in range(self.N)]

        for i in range(L):
            self.W_QA[i][i] = Q16_ONE
            self.W_KA[i][i ^ 1] = Q16_ONE  # polarity swap: counts falsified literals
            self.W_KA[i][L] = Q16_ONE      # internal k_j = sum(c_j)
            self.W_VA[i][i] = Q16_ONE
            self.W_QB[i][i] = Q16_ONE
            self.W_KB[i][i ^ 1] = Q16_ONE
            self.W_KB[i][L] = Q16_ONE      # internal k_j = sum(c_j)
            self.W_neg[i][i ^ 1] = Q16_ONE

        self.W_QA[L][L] = -Q16_ONE         # -k_j * S
        self.W_QA[L][L + 1] = Q16_ONE      # +S
        self.W_KA[L + 1][L + 1] = Q16_ONE  # is_clause
        self.W_QB[L][L] = -Q16_ONE         # -k_j * S
        self.W_VB[L + 1][0] = Q16_ONE      # scalar S per falsified clause

        for v in range(self.N):
            self.W_var_conf[v][v << 1] = Q16_ONE
            self.W_var_conf[v][(v << 1) + 1] = Q16_ONE

        self.assert_ternary()

    def assert_ternary(self) -> None:
        allowed = {-Q16_ONE, 0, Q16_ONE}
        for W in (
            self.W_QA,
            self.W_KA,
            self.W_VA,
            self.W_QB,
            self.W_KB,
            self.W_VB,
            self.W_neg,
            self.W_var_conf,
        ):
            for row in W:
                for val in row:
                    if val not in allowed:
                        raise Q16Error(f"Non-ternary weight detected: {val}")

    def encode_clause_token(self, clause: Sequence[int]) -> tuple[int, ...]:
        tok = [0] * self.d_model
        for lit in clause:
            idx = lit_to_idx(lit, max_vars=self.N)
            tok[idx] = Q16_ONE  # bitvector automatically deduplicates
        tok[self.L + 1] = Q16_ONE
        return tuple(tok)

    def encode_state_token(self, falsify_clause: Sequence[int]) -> tuple[int, ...]:
        tok = [0] * self.d_model
        for lit in falsify_clause:
            idx = lit_to_idx(lit, max_vars=self.N) ^ 1
            tok[idx] = Q16_ONE
        tok[self.L] = Q16_ONE
        return tuple(tok)

    def forward_block(
        self,
        state_tok: Sequence[int],
        clause_mem: Sequence[Sequence[int]],
    ) -> tuple[int, ...]:
        """Run one exact zero-float ternary cross-attention + Big-M-free masked FFN block.

        Bit-exact with full matrix form `q16_matmul(q16_heaviside(q16_matmul(QA, KA.T)), VA)`
        and `universal_q16_rup_core.v` on BOTH boolean `{0, S}` and fractional Q16 states.
        """
        if len(state_tok) != self.d_model:
            raise Q16Error(f"Expected state_tok length {self.d_model}, got {len(state_tok)}")
        L = self.L
        a = list(state_tok[:L])
        is_state = state_tok[L]
        conf_in = state_tok[L + 1]

        u = [0] * L
        c_direct = 0

        for c_tok in clause_mem:
            if len(c_tok) != self.d_model:
                raise Q16Error(f"Expected clause token length {self.d_model}, got {len(c_tok)}")
            is_clause = c_tok[L + 1]
            # Exact Q16 dot product matching QA @ KA.T and QB @ KB.T
            f_q16 = 0
            k_q16 = 0
            for i in range(L):
                c_neg = c_tok[i ^ 1]
                if c_neg != 0 and a[i] != 0:
                    f_q16 += (a[i] * c_neg) >> 16
                c_pos = c_tok[i]
                if c_pos != 0:
                    k_q16 += c_pos
            k_scaled = (is_state * k_q16) >> 16
            bias_a = (is_state * is_clause) >> 16
            s_a = (f_q16 - k_scaled) + bias_a
            s_b = f_q16 - k_scaled
            attn_a = q16_heaviside_int(s_a)
            attn_b = q16_heaviside_int(s_b)
            if attn_a != 0:
                for i in range(L):
                    c_pos = c_tok[i]
                    if c_pos != 0:
                        u[i] += (attn_a * c_pos) >> 16
            if attn_b != 0 and is_clause != 0:
                c_direct += (attn_b * is_clause) >> 16

        # Big-M-free masked monotone FFN (always executes even when clause_mem is empty!)
        a_next = [0] * L
        for i in range(L):
            u_sat = q16_clamp_unit_int(u[i])
            delta_a = q16_relu_int(u_sat - a[i ^ 1])
            a_next[i] = Q16_ONE - q16_relu_int(Q16_ONE - (a[i] + delta_a))

        # Variable contradiction readout (catches tautological candidates even when M == 0)
        c_var = 0
        for v in range(self.N):
            c_var += q16_relu_int((a_next[v << 1] + a_next[(v << 1) + 1]) - Q16_ONE)

        conf_next = q16_clamp_unit_int(conf_in + c_direct + c_var)
        return tuple(a_next + [is_state, conf_next])

    def forward_block_matrix_reference(
        self,
        state_tok: Sequence[int],
        clause_mem: Sequence[Sequence[int]],
    ) -> tuple[int, ...]:
        """Explicit dense ternary matrix form `(QA @ KA^T)` for cross-checking sparse fast path."""
        st_mat = [list(state_tok)]
        L = self.L
        if not clause_mem:
            u = [0] * L
            c_direct = 0
        else:
            mem_mat = [list(row) for row in clause_mem]
            qa = q16_matmul_pure(st_mat, self.W_QA)
            ka = q16_matmul_pure(mem_mat, self.W_KA)
            va = q16_matmul_pure(mem_mat, self.W_VA)
            ka_t = [[ka[j][c] for j in range(len(ka))] for c in range(len(ka[0]))]
            scores_a = q16_matmul_pure(qa, ka_t)
            attn_a = [[q16_heaviside_int(v) for v in row] for row in scores_a]
            u = q16_matmul_pure(attn_a, va)[0]

            qb = q16_matmul_pure(st_mat, self.W_QB)
            kb = q16_matmul_pure(mem_mat, self.W_KB)
            vb = q16_matmul_pure(mem_mat, self.W_VB)
            kb_t = [[kb[j][c] for j in range(len(kb))] for c in range(len(kb[0]))]
            scores_b = q16_matmul_pure(qb, kb_t)
            attn_b = [[q16_heaviside_int(v) for v in row] for row in scores_b]
            c_direct = q16_matmul_pure(attn_b, vb)[0][0]

        a = list(state_tok[:L])
        a_col = [[v] for v in a]
        a_neg = [row[0] for row in q16_matmul_pure(self.W_neg, a_col)]
        a_next = [
            Q16_ONE - q16_relu_int(Q16_ONE - (a[i] + q16_relu_int(q16_clamp_unit_int(u[i]) - a_neg[i])))
            for i in range(L)
        ]
        an_col = [[v] for v in a_next]
        var_sums = [row[0] for row in q16_matmul_pure(self.W_var_conf, an_col)]
        c_var = sum(q16_relu_int(v - Q16_ONE) for v in var_sums)
        conf_next = q16_clamp_unit_int(state_tok[L + 1] + c_direct + c_var)
        return tuple(a_next + [state_tok[L], conf_next])

    def verify_rup_step(
        self,
        clause_mem: Sequence[Sequence[int]],
        candidate: Sequence[int],
    ) -> bool:
        st = self.encode_state_token(candidate)
        for _ in range(self.N + 2):
            if st[self.L + 1] >= Q16_ONE:
                return True
            nxt = self.forward_block(st, clause_mem)
            if nxt == st:
                break
            st = nxt
        return st[self.L + 1] >= Q16_ONE

    def verify_rat_step(
        self,
        clause_mem: Sequence[Sequence[int]],
        active_clauses: Sequence[frozenset[int]],
        candidate: Sequence[int],
    ) -> bool:
        """Sound Q16 DRAT step verification (RUP fast-path + sound Q16 RAT pivot check)."""
        if self.verify_rup_step(clause_mem, candidate):
            return True
        if len(candidate) == 0:
            return False
        pivot = candidate[0]
        for lit in candidate:
            lit_to_idx(lit, max_vars=self.N)
        neg_pivot = -pivot
        cand_list = list(dict.fromkeys(candidate))
        for clause_set in active_clauses:
            if neg_pivot in clause_set:
                resolvent = cand_list + [x for x in clause_set if x != neg_pivot]
                if not self.verify_rup_step(clause_mem, resolvent):
                    return False
        return True

    def verify_drat_proof(
        self,
        cnf: Sequence[Sequence[int]],
        steps: Sequence[tuple[str, Sequence[int]]],
        *,
        allow_rat: bool = True,
    ) -> tuple[bool, int]:
        """Verify a DRAT (`allow_rat=True`) or DRUP (`allow_rat=False`) proof."""
        active: list[tuple[frozenset[int], tuple[int, ...]]] = [
            (frozenset(c), self.encode_clause_token(c)) for c in cnf
        ]
        for idx, (op, cl) in enumerate(steps):
            if op == "d":
                for lit in cl:
                    lit_to_idx(lit, max_vars=self.N)
                key = frozenset(cl)
                for i, (k, _) in enumerate(active):
                    if k == key:
                        active.pop(i)
                        break
            elif op == "a":
                mem = [tok for _, tok in active]
                ok = (
                    self.verify_rat_step(mem, [k for k, _ in active], cl)
                    if allow_rat
                    else self.verify_rup_step(mem, cl)
                )
                if not ok:
                    return False, idx
                if len(cl) == 0:
                    return True, idx
                active.append((frozenset(cl), self.encode_clause_token(cl)))
            else:
                raise Q16Error(f"Unknown DRAT operation: {op!r}")
        return False, len(steps)

    def verify_drup_proof(
        self,
        cnf: Sequence[Sequence[int]],
        steps: Sequence[tuple[str, Sequence[int]]],
    ) -> tuple[bool, int]:
        return self.verify_drat_proof(cnf, steps, allow_rat=False)


def parse_prompt_cnf_drat(prompt_text: str) -> tuple[int, list[list[int]], list[tuple[str, list[int]]]]:
    """Parse an arbitrary prompt-encoded CNF + RUP/DRAT text specification into integer clauses.

    Supported prompt format:
      - Header line `p cnf <n_vars> <n_clauses>` (optional; n_vars inferred if omitted)
      - Clause lines `<lit1> <lit2> ... 0` (under optional `CNF:` section)
      - Proof lines `a <lit1> ... 0` or `d <lit1> ... 0` (under `PROOF:` / `RUP:` / `DRAT:` section;
        bare clause lines after `PROOF:` default to `'a'`)
    """
    section = "cnf"
    n_vars_hdr = 0
    cnf: list[list[int]] = []
    steps: list[tuple[str, list[int]]] = []
    max_var_seen = 0

    for raw_line in prompt_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c ") or line == "c" or line.startswith("#"):
            continue
        upper = line.upper()
        if upper in ("CNF:", "FORMULA:"):
            section = "cnf"
            continue
        if upper in ("PROOF:", "RUP:", "DRAT:", "DRUP:"):
            section = "proof"
            continue
        if line.startswith("p "):
            parts = line.split()
            if len(parts) >= 3 and parts[1].lower() == "cnf":
                n_vars_hdr = int(parts[2])
            continue
        tokens = line.split()
        if section == "proof":
            idx_tok = 0
            while idx_tok < len(tokens):
                if tokens[idx_tok] in ("a", "d"):
                    op = tokens[idx_tok]
                    idx_tok += 1
                else:
                    op = "a"
                lits: list[int] = []
                saw_zero = False
                while idx_tok < len(tokens):
                    val = int(tokens[idx_tok])
                    idx_tok += 1
                    if val == 0:
                        saw_zero = True
                        break
                    max_var_seen = max(max_var_seen, abs(val))
                    lits.append(val)
                steps.append((op, lits))
                if not saw_zero:
                    break
        else:
            lits = []
            for tok in tokens:
                val = int(tok)
                if val == 0:
                    cnf.append(lits)
                    lits = []
                else:
                    max_var_seen = max(max_var_seen, abs(val))
                    lits.append(val)
            if lits:
                cnf.append(lits)

    n_vars = max(n_vars_hdr, max_var_seen, 1)
    return n_vars, cnf, steps


def verify_prompt_encoded_drat(prompt_text: str, *, allow_rat: bool = True) -> dict[str, Any]:
    """End-to-end Tier 2 verification of an arbitrary prompt-encoded CNF + RUP/DRAT proof."""
    n_vars, cnf, steps = parse_prompt_cnf_drat(prompt_text)
    transformer = HardenedUniversalQ16Transformer(max_vars=n_vars)
    ok, stop_idx = transformer.verify_drat_proof(cnf, steps, allow_rat=allow_rat)
    body: dict[str, Any] = {
        "allow_rat": allow_rat,
        "clause_count": len(cnf),
        "contains_float": False,
        "d_model": transformer.d_model,
        "max_vars": n_vars,
        "proof_step_count": len(steps),
        "schema": UNIVERSAL_Q16_DRAT_SCHEMA,
        "stop_step_index": stop_idx,
        "verified": ok,
    }
    body["receipt_digest"] = domain_digest_zero_float(UNIVERSAL_Q16_DRAT_SCHEMA, body)
    return body


# ============================================================================
# 3. Orthogonal Direct-Sum Residual Graft (`0 LSB` Semantic Invariance)
# ============================================================================


def build_orthogonal_direct_sum_projection(
    w_sem_q16: Sequence[Sequence[int]],
    alg_in_dim: int,
    alg_out_dim: int = 0,
    w_alg_q16: Sequence[Sequence[int]] | None = None,
) -> list[list[int]]:
    """Construct block-diagonal direct-sum Q16 projection `W_ext = diag(W_sem, W_alg)`.

    Convention (row-major `out x in`, matching `Q16Layer` and `embeddinggemma-2` linear projections):
      - `W_sem` has shape `(d_sem_out, d_sem_in)`.
      - `W_ext` has shape `(d_sem_out + alg_out_dim, d_sem_in + alg_in_dim)`.
      - Upper-right block `W_ext[:d_sem_out, d_sem_in:] == 0` (strict zero algorithmic->semantic bleed).
      - Lower-left block `W_ext[d_sem_out:, :d_sem_in] == 0` (strict zero semantic->algorithmic bleed).
    """
    if not w_sem_q16 or not w_sem_q16[0]:
        raise Q16Error("w_sem_q16 must be a non-empty 2D integer matrix")
    d_sem_out = len(w_sem_q16)
    d_sem_in = len(w_sem_q16[0])
    if any(len(row) != d_sem_in for row in w_sem_q16):
        raise Q16Error("w_sem_q16 must be rectangular")
    if type(alg_in_dim) is not int or alg_in_dim < 0 or type(alg_out_dim) is not int or alg_out_dim < 0:
        raise Q16Error("alg_in_dim and alg_out_dim must be non-negative strict ints")

    total_out = d_sem_out + alg_out_dim
    total_in = d_sem_in + alg_in_dim
    w_ext = [[0] * total_in for _ in range(total_out)]
    for i in range(d_sem_out):
        for j in range(d_sem_in):
            val = w_sem_q16[i][j]
            if type(val) is not int:
                raise Q16Error(f"w_sem_q16[{i}][{j}] must be strict int")
            w_ext[i][j] = val

    if w_alg_q16 is not None:
        if len(w_alg_q16) != alg_out_dim or any(len(row) != alg_in_dim for row in w_alg_q16):
            raise Q16Error("w_alg_q16 shape must match (alg_out_dim, alg_in_dim)")
        for i in range(alg_out_dim):
            for j in range(alg_in_dim):
                val = w_alg_q16[i][j]
                if type(val) is not int:
                    raise Q16Error(f"w_alg_q16[{i}][{j}] must be strict int")
                w_ext[d_sem_out + i][d_sem_in + j] = val
    return w_ext


def apply_q16_linear_row_major(
    w_q16: Sequence[Sequence[int]],
    x_q16: Sequence[int],
) -> tuple[int, ...]:
    """Exact pure-integer Q16 matrix-vector product (ties-to-even + i32 saturation)."""
    out: list[int] = []
    for row in w_q16:
        acc = 0
        for w, x in zip(row, x_q16):
            if w != 0 and x != 0:
                acc = q16_mac_tie_even(acc, w, x)
        out.append(clamp_i32(acc))
    return tuple(out)


def verify_orthogonal_graft_zero_lsb(
    w_sem_q16: Sequence[Sequence[int]],
    w_ext_q16: Sequence[Sequence[int]],
    semantic_inputs: Sequence[Sequence[int]],
    algorithmic_inputs: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Verify strict `max_lsb_err == 0` over paired semantic & algorithmic inputs."""
    d_sem_out = len(w_sem_q16)
    d_sem_in = len(w_sem_q16[0])
    # Structural orthogonality check: W2[:d_sem, h_sem:] == 0
    for i in range(d_sem_out):
        for j in range(d_sem_in, len(w_ext_q16[i])):
            if w_ext_q16[i][j] != 0:
                raise Q16Error(f"Non-zero off-diagonal coupling at ({i}, {j}): {w_ext_q16[i][j]}")

    max_lsb_err = 0
    n_checked = 0
    for x_sem, x_alg in zip(semantic_inputs, algorithmic_inputs):
        y_base = apply_q16_linear_row_major(w_sem_q16, x_sem)
        y_hyb = apply_q16_linear_row_major(w_ext_q16, tuple(x_sem) + tuple(x_alg))
        y_hyb_sem = y_hyb[:d_sem_out]
        for a, b in zip(y_base, y_hyb_sem):
            diff = abs(a - b)
            if diff > max_lsb_err:
                max_lsb_err = diff
        n_checked += 1
    return {
        "contains_float": False,
        "d_sem_in": d_sem_in,
        "d_sem_out": d_sem_out,
        "max_lsb_err": max_lsb_err,
        "n_inputs_verified": n_checked,
        "off_diagonal_zero": True,
        "zero_lsb_exact": max_lsb_err == 0 and n_checked > 0,
    }
