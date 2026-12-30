# Discovery Log — Observation-to-Verified-Silicon Compiler & Proof-Carrying E-Graph Optimizer

**Scope:** Compounding bridge spanning `Intelligent-Emulation-main` (black-box synthesized standalone `.interpreter.json` artifacts) $\to$ `Virtual-Layer-Dynamics-main` (`vld.egraph_optimizer` backed by `ProofProducingEGraph` + zero-import standalone proof checker `vld.independent_audit`) $\to$ `temp-main` (`tempsynth.observation_to_silicon` zero-SGD, zero-float `Q16Network` + 0-LSB `vDNA-Lang` RS(32,28) tiled strands + synthesizable Verilog-2001 RTL verified live in WSL2 `iverilog -g2001 -Wall` / `vvp`).

---

## 1. Governing Mathematical Equations

1. **End-to-End Semantics-Preserving Silicon Pipeline:**
   $$\mathcal{M}_{\text{obs}}\;(\texttt{.interpreter.json})
     \;\xrightarrow{\text{SHA-256 Seal Check}}\; \mathcal{C}_{\text{raw}}
     \;\xrightarrow{\text{ProofProducingEGraph}}\; (\mathcal{C}_{\text{opt}}, \Pi_{\text{eq}})
     \;\xrightarrow{\text{Analytic Zero-SGD}}\; \mathcal{N}_{\text{Q16}}
     \;\xrightarrow{\text{0-LSB Lower}}\; (\text{vDNA},\; \text{Verilog-2001 RTL})$$
   with exact bit-level agreement across all four execution substrates:
   $$\forall \text{ trace } w:\quad
     \llbracket \mathcal{M}_{\text{obs}} \rrbracket(w)
     = \llbracket \mathcal{N}_{\text{Q16}} \rrbracket_{\text{Python}}(w)
     = \llbracket \text{vDNA}(\mathcal{N}_{\text{Q16}}) \rrbracket_{\text{RS(32,28)}}(w)
     = \llbracket \text{RTL}(\mathcal{N}_{\text{Q16}}) \rrbracket_{\texttt{iverilog/vvp}}(w).$$

2. **Proof-Carrying Equality Saturation & Global DAG-Aware CSE Cost:**
   For every output $k$, the optimizer emits an independently checkable proof chain $\pi_k = (e_k^{(0)} \xrightarrow{r_0} \dots \xrightarrow{r_{L_k - 1}} e_k^{(L_k)})$ verified without trusting the e-graph by `vld.independent_audit.verify_circuit_optimization_certificate_standalone`, minimizing shared multi-output DAG gate cost:
   $$C_{\text{DAG}}(E_1, \dots, E_m) = \sum_{u \in \bigcup_{k=1}^m \operatorname{Sub}(E_k)} w(\operatorname{op}(u)).$$

3. **Zero-SGD, Zero-Float Boolean-to-ReLU Q16.16 Realization ($S = 2^{16} = 65536$, $x, y, s \in \{0, S\}$):**
   $$\operatorname{NOT}(x) = \operatorname{ReLU}(S - x), \qquad
     \operatorname{AND}(x, y) = \operatorname{ReLU}(x + y - S),$$
   $$\operatorname{OR}(x, y) = \operatorname{ReLU}\!\bigl(S - \operatorname{ReLU}(S - x - y)\bigr), \qquad
     \operatorname{XOR}(x, y) = \operatorname{ReLU}\!\bigl(\operatorname{ReLU}(x - y) + \operatorname{ReLU}(y - x)\bigr),$$
   $$\operatorname{MUX}(s, h, l) = \operatorname{ReLU}\!\bigl(\operatorname{ReLU}(s + h - S) + \operatorname{ReLU}(l - s)\bigr).$$
   Every layer uses pure `relu` (with final `linear` readout) and weights strictly in $\{-S, +S\}$, guaranteeing `continuous_lipschitz_valid == True` and `0` LSB error.

4. **Division-Free Binary-Restoring Modular Reduction in Pure-ReLU Q16.16 ($0 \le y < 2^K M \le 16383$):**
   For $D_j = 2^j M$ ($j = K - 1, \dots, 0$), with zero `/` and zero `%` operators in Python, vDNA-Lang, and Verilog-2001 RTL:
   $$b_j = \operatorname{ReLU}\!\Bigl(\operatorname{ReLU}\bigl(y - (D_j - 1)S\bigr) - \operatorname{ReLU}\bigl(y - D_j S\bigr)\Bigr) = S \cdot \mathbf{1}[y \ge D_j S], \qquad
     y \leftarrow \operatorname{ReLU}(y - D_j \cdot b_j).$$
   For `stream_checksum` ($M = 251$, $y_{\max} = 10{,}969$), $K = \lceil \log_2(10970 / 251) \rceil = 6$ stages replace $43$ linear threshold comparators (**7.17x fewer threshold stages**).

---

## 2. Empirical Results Across All 3 Real Black-Box Synthesized Interpreters

All artifacts were ingested directly (read-only, SHA-256 verified) from `Intelligent-Emulation-main/capabilities/artifacts/`, optimized via `vld.egraph_optimizer`, lowered to zero-float `Q16Network`, executed live on `vDNA-Lang/reference/stage1/vdna_ref.py` (with RS(32,28) single-byte fault-injection healing), and compiled & simulated live in WSL2 `iverilog -g2001 -Wall` (Icarus Verilog 12.0) + `vvp` with **0 compiler warnings**, **0 FP violations**, and **0 mismatches**:

| Artifact (`model_kind`) | E-Graph DAG Gates (Pre $\to$ Post) | E-Graph Tree Gates (Pre $\to$ Post) | Cross-Out CSE Gates | Verified Proof Steps | Q16 NNZ Weights (Naive $\to$ Opt) | Q16 Layers (Naive $\to$ Opt) | vDNA RS(32,28) Tiles / Bytes | Live `iverilog`/`vvp` MACs / Cycles / Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hidden_mode_protocol.interpreter.json` (`mealy_transducer`, 7 states, 5 syms) | `127 -> 102` (**-19.7%**) | `646 -> 170` (**-73.7%**) | `13` | `1,480` (`VERIFIED`) | `757 -> 496` (**-34.5%**) | `37 -> 20` (**-45.9%**) | `392` / `50,176 B` (`0` LSB, RS heal PASS) | `496` / `324` / **`0`** |
| `unknown_isa.interpreter.json` (`register_isa`, 8 opcodes, 3x8b regs + Z/C, 67M states) | `196 -> 190` (**-3.1%**) | `3,815 -> 1,607` (**-57.9%**) | `164` | `219` (`VERIFIED`, `41.3s` E2E) | `2,431 -> 2,251` (**-7.4%**) | `51 -> 47` (**-7.8%**) | `1,855` / `237,440 B` (`0` LSB, RS heal PASS) | `2,251` / `193` / **`0`** |
| `stream_checksum.interpreter.json` (`modular_stream`, $M=251, W=2, P=2$, sync `0x7E`, 32M+ states) | `24 -> 18` (**-25.0%**) | `24 -> 18` (**-25.0%**) | `0` | `9` (`VERIFIED`) | `188` (`6` bin-restoring vs `43` linear) | `23` | `159` / `20,416 B` (`0` LSB, RS heal PASS) | `188` / `169` / **`0`** |

**Verified Digests:**
- `hidden_mode_protocol`: E-Graph cert `51b75589e7d18316...`, Q16 `5ae07439d392e903...`, Verilog `c3cf874514ce0328...`
- `unknown_isa`: E-Graph cert `b1ab6c68f769ea38...`, Q16 `ac4ce7162972621b...`, Verilog `ff91505d29c9add5...`, Bundle `7d2b6e97f90dff95...`
- `stream_checksum`: E-Graph cert `459174c78e936ace...`, Q16 `4f0aefe2f71f525c...`, Verilog `4d82e0aae5966f46...`, Bundle `1e32b24e5d8bcb2e...`

---

## 3. Hard Drift-to-Silicon Re-Synthesis Stress Test (`v1 -> Drift -> v2 RTL`)

Injected a stealth external protocol mutation into `hidden_mode_protocol`: transition `q5 --DATA--> (q7, HOLD)` introduces a hidden 8th state `q7` whose entire 1-step output vector `(OK, OK, HOLD, DENY, OK)` is **identical** to `q4`, except `q7 --DATA--> (q6, HOLD)` secretly drops into fault state `q6`.

| Stage | States | L\* Suffix Basis $|E|$ | E-Graph DAG / Tree Gates | Verified Proof Steps | Q16 NNZ / Layers | Live `iverilog`/`vvp` Cycles / Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Silicon (`vl_hmp_v1_tile`)** | `7` | `3` | `127 -> 102` / `646 -> 170` | `1,500` (`VERIFIED`) | `496` / `20` | `236` / **`0`** (against v1) |
| **Drift Detection** | — | Witness `['AUTH','AUTH','AUTH','DATA','DATA','DATA','AUTH']` + stealth probe `['AUTH','AUTH','AUTH','DATA','DATA','DATA','DATA','PING']` | `RTL1` predicts `ERR`/`OK` vs mutated v2 `OK`/`ERR` live in `iverilog`/`vvp` | — | — | Discrepancy caught live |
| **v2 Re-Synthesized Silicon (`vl_hmp_v2_tile`)** | `8` | `8` (**monotone $E_1 \subsetneq E_2$**) | `156 -> 119` (**-23.7%**) / `769 -> 204` (**-73.5%**) | `1,799` (`VERIFIED`) | `547` / `20` (vs `1,064` / `43` naive!) | `329` / **`0`** (all 40 transitions + witness + stealth + 288 trace steps!) |

Stress-test receipt digest: `e73e50cbe540ecf62c6b1078414f75c7bffb190ffcd56889ef945bda866f6656`.

---

## 4. Real Discoveries & Honest Synthesis Boundaries Hit in Motion

1. **AC-Flattening vs Multi-Output CSE Interference in Ripple-Carry Adders (Discovered & Fixed):**
   During initial benchmarking on `unknown_isa.interpreter.json`, unconditionally flattening associative-commutative `b_xor` spines (`(d_i ^ s_i) ^ carry_i -> d_i ^ (s_i ^ carry_i)`) reduced tree gates `3,815 -> 1,607` but **increased** shared DAG gates `196 -> 212` (+19 `b_xor` nodes) because flattening broke apart the multi-fanout half-adder propagate term `(d_i ^ s_i)` shared between sum and carry! Fixing `EGraphCircuitOptimizer._simplify_ac_spine` to preserve original parenthesization whenever zero algebraic reductions fire on a $\ge 3$-leaf AC spine immediately turned `unknown_isa` into a strict joint win (**DAG `196 -> 190`, Tree `3,815 -> 1,607`, Q16 NNZ `2,431 -> 2,251`, AND cut `hidden_mode_protocol` proof length `3,798 -> 1,500` steps — 2.53x shorter proofs!**).
2. **`INT32_MIN` Negation Asymmetry Wall in Q16.16 Rewrite Soundness:**
   In saturating signed 32-bit Q16.16, `q16_neg(I32_MIN) = clamp_i32(+2^31) = 2^31 - 1`, so `q16_neg(q16_neg(x)) != x` at `x = -2^31`. Therefore double-negation elimination is restricted strictly to provably non-negative subterms (`q16_double_neg_relu`: `q16_neg(q16_neg(q16_relu(x))) == q16_relu(x)`), and adversarial tests verify that forged double-negation on an arbitrary `q16_var` is refused fail-closed by `vld.independent_audit`.
3. **Signed Q16.16 Int32 Headroom Boundary for Division-Free Modular Reduction:**
   Exact big-$M$ phase muxing and binary-restoring modular reduction in single-limb Q16.16 require $y_{\max} + 1 < B_{\text{phase}} = 16{,}384$ (so $B_{\text{phase}} \cdot 2^{16} = 2^{30} < 2^{31} - 1$ never saturates). When an adversarial `modular_stream` sets `input_weight = 100` ($y_{\max} > 25{,}500$), `compile_modular_stream_to_q16_network` fails closed with `SYNTHESIS_BOUNDARY_OVERFLOW` rather than silently saturating; handling larger moduli/weights requires multi-limb Q32.16 or bit-sliced modular arithmetic.
4. **Proof-Checking Throughput, DAG Memoization & Spine Depth:**
   Elementary step-by-step congruence proofs over deep DAGs can blow up memory if `to_dict()` expands shared subexpressions per step and if 2-leaf `bool_commute` lifts through deep ripple-carry chains. Memoizing `IntentExpr -> dict` by `expr_digest` inside `extract_proof_chain` and bounding non-reducing 2-leaf `bool_commute` to `ast_size <= 5` cut `unknown_isa` proof size `822 -> 219` steps (`3.75x` smaller), brought full `unknown_isa` E2E + live `iverilog`/`vvp` compilation down to `41.3s` (`< 60s` envelope SLA), and brought VLD's full `7/7` pytest suite to `4.66s` while keeping the zero-import standalone checker 100% untrusted-optimizer compliant.
5. **Combinational Critical-Path Depth vs Area in `rtl_lowering.py`:**
   Because `lower_q16_to_verilog` places a single 1-cycle synchronous register boundary around all sequential `Q16SparseLayer`s, deep circuits like `unknown_isa` (47 sparse layers, 2,251 MACs) synthesize and simulate bit-exact in `iverilog`/`vvp` (1-cycle latency), whereas physical FPGA/ASIC clock-frequency closure at high MHz would require inter-layer pipeline registers (a natural next hardware-pipelining stage).
