# Autonomous Multimodal Model Programme — capability census and CPU-first plan v0.1

**Date:** 2026-12-26  
**Primary integration workspace:** `Kier73/temp`  
**Repository scope:** 23 actively developed/interacting Virtual Layer repositories  
**Status:** initial source-level census; implementation claims are deliberately bounded by inspected files and workflow evidence.

## 1. Objective

Build an autonomous multimodal language-and-action system through the composition of the connected repositories. The target is not merely a language model with image/audio inputs. It is a system that can acquire external observations, preserve provenance, form multimodal representations, learn predictive parameters and structural abstractions, operate tools under independent authority, retain experience, and improve its own models through reproducible experiments.

GitHub Actions is the orchestration and evidence plane. It is not assumed to be a persistent training host. Training may run on CPU, GPU, or other qualified execution backends; every run must bind its exact source, data, model, optimizer, RNG and checkpoint state.

The user has explicitly authorized ambitious CPU-first experimentation and algorithmic substitution where accelerators are unavailable. This programme therefore treats compute reduction and alternative algorithms as first-class research objectives, not merely fallback settings.

## 2. Scope: the 25-repository working set

The read-only TEMP evidence coordinator previously monitored eight repositories. The current coordinated target configuration covers the following 25-repository set:

1. The-Virtual-Layer
2. E-CPU
3. R-CPU
4. VL-K
5. VL-I
6. VL-64
7. Virtual-Ground-Interpreter
8. vDNA-Lang
9. VLD-Genomic-Algebra
10. Virtual-Layer-Observer
11. V.I.P
12. FileVisor
13. Structural-Vision
14. Algosolve
15. I_Star
16. S.A.V.C.E
17. In-Formation-Space
18. Navigable-Compute
19. Virtual-Layer-Dynamics
20. P-NP
21. VL-Math
22. temp
23. Intelligent-Emulation
24. Agent-Improv
25. formal-papers

This is a focus set, not a claim that other accessible repositories are irrelevant. Any new dependency discovered in the 25-repository audit should be recorded with exact source revision and an explicit reason for inclusion.

## 3. Evidence already found

### 3.1 TEMP: model construction, acquisition and synthesis

The current TEMP README and source establish a substantial dependency-light model-construction environment:

- Dense and sparse model graphs, deterministic forward execution and canonical parameter/model fingerprints.
- Byte-context prediction, relational inference, compositional model DAGs and a Structural Vision observation tokenizer.
- External-first interpretation, source-bound receipts, bounded interpreter composition and active observation selection.
- FileVisor range acquisition, source revision checks and a live one-read experiment.
- Polynomial active acquisition, withheld-transition checks and an Intelligent Emulation Genome interoperability bridge.
- Resumable graph checkpoints and an E-CPU DAG checkpoint interchange adapter.
- A synthesis laboratory with Architect, Builder, Adversary, Verifier, Evaluator and Curator roles.
- Counterexample-guided structural evolution, finite observer refinement and bounded configuration search.

The TEMP synthesis laboratory explicitly does **not** currently train neural parameters, perform gradient descent, execute candidate-supplied Python, or establish generalization beyond declared cases. It is a strong model-structure search and verification substrate, not yet the neural trainer.

The repository also now has a read-only GitHub Actions evidence coordinator. Commit `120f72bd62edb34801f0d7c036c2a943340d34a6` expanded it to enumerate every workflow definition before querying each workflow's latest completed run. The collector records source revisions, workflow/run/job evidence, dependency freshness and anomalies. Its latest observed run #4 succeeded for the prior eight-repository configuration; its snapshot artifact was retained. The coordinator does not dispatch workflows or mutate source repositories.

**Immediate consequence:** extend and reuse this collector for the 25-repository working set; do not build a competing Actions inventory collector.

### 3.2 E-CPU: a narrow but genuine trainable model and model-operation substrate

Inspected files include:

- `examples/model_ground_os.py`
- `docs/MODEL_OPERATED_GROUND_OS.md`
- `docs/VLI_NEURAL_MODEL_RUNTIME_CONTINUITY.md`
- `docs/AI_COMPUTATIONAL_GROUND_ATLAS.md`
- `mailcpu/ai_ground_atlas.v1.json`
- `docs/WEIGHT_SPACE_PROGRAMMING.md`
- `docs/OBSERVER_HOST_MODEL_ORBIT_HFG003.md`

A genuine CPU-only trainable example already exists: an eight-feature logistic policy, trained by explicit stochastic gradient updates using labels produced by E-CPU's law certifier. It trains on 24 reproducible mathematical streams, emits a content-addressed checkpoint, and runs held-out unforced operating requests. The model is advisory; receiver-owned E-CPU admission and verification remain authoritative. This is real parameter learning, but it is a small workload policy—not a language model or general neural interpreter.

E-CPU also hosts the original VL-I COORD-002 finite neural model, including generated ReLU weights, finite-domain verification, forward evaluation and causal conversation checkpoint reconstruction. Its own documentation explicitly distinguishes this from a pretrained LLM decoder.

HFG-003 contains source-level model-layer handoff code and local tests. Its documentation explicitly leaves native E-CPU execution, pretrained tensor acquisition and two independent GitHub observer-job realizations as gates. It must not be reported as verified federated pretrained-model inference until those gates pass.

The AI Computational Ground Atlas contains 108 typed descriptions across eight stages. The learning stage contains 17 entries:
- 1 mainline-scoped entry: scalar law navigation for learning-rate/phase scheduling, not an end-to-end AI training scheduler.
- 16 candidate entries: objective, autodiff, gradient, optimizer, RNG, distributed gradients, checkpoint continuity, adapters, preference learning, distillation, evaluation, federated updates, contrastive learning, regularization, activation rematerialization and architecture search.

The atlas is explicit that these are candidate mappings, not admitted executable AI Grounds. This gives us a precise learning-workflow backlog.

### 3.3 Structural Vision: modality-neutral observation and predictive structure

The inspected README describes adapters for raw bytes, text, HTML, tables, JSON and images, all translated into source-linked observation units and relationships. Its current image path uses multi-scale grayscale patch statistics and requires Pillow. Its reference latent projector uses deterministic feature hashing and relational aggregation; prediction residuals and uncertainty drive active attention.

This is a valuable multimodal *observation and structural tokenization* substrate. It is not yet a learned deep visual encoder. That distinction should be preserved in every evaluation.

### 3.4 Virtual-Layer-Dynamics: compute substitution and qualified model realization

The inspected README and source map identify:

- A zero-mandatory-dependency Python core and optional Rust native C-ABI kernels.
- Exact rational, modular and Signal8 backends.
- StructuralLinearOperator sufficient-statistic contraction for declared structured matrices.
- Low-rank plus sparse operator decompositions.
- Affine and GF(2) recurrence jumps using logarithmic composition.
- Sparse active-expert MoE routing and bounded Safetensors range observation.
- FP8/BF16/FP4-related codecs and model-layer realization experiments.
- Proof-producing graph rewriting, resource-aware routing and independent audits.

These methods can reduce work when their structural assumptions hold. They do not automatically replace arbitrary dense attention, softmax, backpropagation or a general Transformer. Each substitution requires a declared domain, equivalence or error bound, and independent measurement.

### 3.5 In-Formation-Space: neural formation and distributed model operations

Inspected repository descriptions identify:
- Semantic Neural Compilation (SNC): constructive piecewise-affine-to-ReLU compilation.
- Procedural Neural Formation (PNF): dyadic Net2Wider neural block morphisms.
- Hugging Face bounded Safetensors range reading.
- Neural Graph IR and model-native operations.
- Separate-runner model-operation experiments with evidence reconstruction.

These are useful for model formation, representation transfer and distributed operation. Their scope must remain distinct from generic data-driven parameter training unless a particular training run demonstrates otherwise.

### 3.6 Current CI evidence

The latest inspected TEMP Actions evidence for commit `120f72bd...` shows:
- The standard TEMP test/demonstration job completed successfully.
- The read-only repository evidence coordination workflow completed successfully.
- The evidence artifact was uploaded and retained.

The existing Intelligent Emulation organism and In-Formation-Space exchange workflows were also previously inspected with successful scheduled runs. These are positive infrastructure signals, not proof of multimodal learning.

## 4. Current gap statement

The ecosystem already has strong pieces for:
- deterministic model construction;
- finite-domain exact learning and synthesis;
- source-grounded observation;
- structural prediction and active acquisition;
- neural weight formation from known laws;
- model execution, handoff and recovery;
- architecture search and independent verification;
- compute reduction for structured operators.

The central missing integration is a reproducible, persistent training pipeline that connects real trainable parameters, multimodal datasets, optimizer state, structural memory, independent evaluation and accepted model revisions.

The most important technical gap is not simply "no model exists". It is that the training lifecycle is not yet represented as a complete, shared, evidence-bearing state transition across the ecosystem.

## 5. CPU-first compute strategy

CPU-first does not mean trying to emulate a large GPU workload inefficiently. It means selecting or reformulating tasks so that CPUs and the existing algorithmic substrate can learn useful capabilities directly.

Every method is classified as one of:

- **Exact substitution:** same declared observable behavior under explicit assumptions.
- **Bounded approximation:** measured error or precision loss with an explicit tolerance.
- **Alternative algorithm:** a different method solving the same declared task; no claim of numerical equivalence.
- **Research hypothesis:** plausible substitution not yet validated.

### 5.1 Exact and symbolic methods

Use these first when observations expose finite or algebraic structure:

- Boolean/ANF synthesis and bounded grammar search.
- Finite-state learning, partition refinement and minimal predictive quotients.
- Polynomial, affine, recurrence and GF(2) law discovery.
- Counterexample-guided inductive synthesis.
- E-graph rewrite search with proof obligations.
- Exact rational/modular arithmetic and finite-domain exhaustive verification.
- Reversible computation where the transition law supports an inverse or explicit uncompute.

These can replace neural inference for a task only when the task's relevant behavior is captured by the verified law. They should also generate high-quality synthetic supervision for neural students.

### 5.2 CPU numerical methods

Implement a small, inspectable reference trainer before adding a framework dependency:

- Logistic regression and linear models with SGD, mini-batch SGD and deterministic evaluation.
- Perceptron and margin-based classifiers for linearly separable or nearly separable tasks.
- Small MLPs with explicit forward, backward and optimizer state.
- Coordinate descent and block-coordinate updates for sparse or separable objectives.
- Recursive least squares for online linear adaptation.
- Low-rank factor updates and sparse-gradient accumulation.
- Fixed-point/Q-format arithmetic, integer matrix kernels and quantized inference.
- Blocked matrix operations, cache-aware layouts, vectorized NumPy where installed, and optional Rust kernels.

For every numerical method, preserve a slow, simple reference implementation. Compare optimized implementations against it on deterministic cases and report both error and speed/memory cost.

### 5.3 Structural and procedural alternatives

Investigate:
- Direct construction of small neural weights from verified finite laws.
- Piecewise-affine/ReLU compilation from source rules.
- Procedural widening/deepening with function-preservation certificates.
- Learned residual correction on top of an exact structural baseline.
- Distillation from verified algorithmic teachers into compact neural policies.
- Mixtures of specialized predictors selected by a measured routing policy.
- Retrieval and exact execution instead of parameterizing facts that can be queried externally.

These are alternative learning paths, not universal replacements for gradient-based learning.

### 5.4 CPU multimodal path

Start with low-cost modality-specific representations:
- Text: byte/subword streams, variable-order context models, small recurrent/Transformer baselines.
- Images: multi-scale patches, edges/regions, deterministic descriptors, then small learned projection heads.
- Audio: framed waveform features, spectral summaries, temporal envelopes and small sequence predictors.
- Video: sparse frame sampling, change/event tokens and temporal relation models.
- Cross-modal: paired observation identifiers, contrastive objectives on small embeddings, correspondence prediction and shared structural relations.

Use CPU-friendly minibatches and small datasets initially. Increase scale only when measurements justify it. Preserve raw source links and modality-specific evidence so a shared latent representation never erases provenance.

### 5.5 What CPU cannot magically substitute

Do not claim that exact algebra, sparse routing or low-rank decomposition makes arbitrary dense Transformer training cheap. Softmax attention, large dense matrix products and general backpropagation remain expensive absent special structure or approximation.

The correct approach is to:
1. identify the expensive operation;
2. state its exact semantics and required observables;
3. search for an exact structural law;
4. if none exists, propose a bounded approximation or alternative task formulation;
5. compare against the original operation on held-out inputs;
6. accept the substitution only within its declared scope.

## 6. Shared training contract

The next common interface should represent the entire training state, not just model weights.

A versioned TrainingRun manifest should bind:
- run ID, repository and exact source commits;
- dataset source, license/permission basis, revision and content digests;
- preprocessing, tokenizer and modality adapter versions;
- train/validation/challenge partition identities and leakage checks;
- architecture and parameter manifest;
- objective/loss definition and reduction semantics;
- optimizer type, hyperparameters and optimizer moments;
- RNG algorithm and state;
- batch order, epoch and data cursor;
- compute backend, precision, device and software environment;
- parent checkpoint and resulting checkpoint digests;
- metrics, baseline, ablations and evaluation receipt;
- resource measurements and termination reason.

A checkpoint is resumable only when all state required for the declared training algorithm is restored. Weights alone are insufficient for exact optimizer continuation.

Use the existing E-CPU execution/recovery authority for committed operations and TEMP's content-addressed artifacts for experiment interchange. Do not introduce a competing durable ledger.

## 7. Proposed development stages

### Stage 1 — complete 25-repository capability census
- Expand TEMP's coordinator targets from eight to the 23 focus repositories.
- Collect every workflow definition and latest completed run per workflow.
- Preserve all anomalies, incomplete inventory warnings and dependency freshness results.
- Inventory source modules for models, optimizers, datasets, encoders, memory, checkpointing, tests and artifacts.
- Record exact revisions, paths and evidence class.
- Produce a machine-readable capability atlas and a human-readable gap report.

### Stage 2 — unified model and training interface
- Define typed modality observations, structural representations, model artifacts, training state, evaluation receipts and checkpoints.
- Add adapters without copying sibling implementations.
- Pin every cross-repository dependency.
- Validate round trips and source provenance.

### Stage 3 — CPU reference trainer
- Implement a standard-library reference logistic/linear trainer and a small MLP with explicit gradient calculations.
- Add deterministic SGD, mini-batching, checkpoint/resume and finite-difference gradient checks.
- Compare with an optional NumPy/PyTorch backend when installed.
- Use E-CPU's verified labels and synthetic tasks first.
- Establish learning curves, held-out performance and resource baselines.

### Stage 4 — CPU algorithm substitution laboratory
- Benchmark exact symbolic synthesis, finite automata, polynomial/affine discovery, low-rank/sparse operators, fixed-point arithmetic and procedural neural formation.
- Build a common task suite and compare exactness, approximation error, data efficiency, runtime, memory and model size.
- Let TEMP search bounded compositions of these operators.
- Preserve failures as counterexamples.

### Stage 5 — multimodal vertical slice
- Connect Structural Vision observations to TEMP's model interface.
- Add image/text paired tasks first, then audio and video temporal tasks.
- Train small modality heads and shared embeddings on CPU.
- Evaluate cross-modal retrieval, correspondence and out-of-distribution generalization.
- Keep modality-specific provenance and uncertainty visible.

### Stage 6 — hybrid structural-neural learning
- Use verified structural laws as teachers and constraints.
- Train neural models to predict residuals, select operations, compress representations or generalize beyond finite structural coverage.
- Compare structural-only, neural-only and hybrid systems.
- Test whether structural priors reduce data or compute requirements.

### Stage 7 — persistent continual learning
- Connect model, optimizer, RNG and data-cursor state to E-CPU recovery.
- Add episodic replay and structural memory with retention policies.
- Test catastrophic forgetting, replay selection, distribution shift and recovery after worker termination.
- Use content-addressed checkpoints and append-only experiment evidence.

### Stage 8 — autonomous research and model improvement
- Extend TEMP's synthesis roles with Researcher, Trainer and Operator.
- Generate proposals from observed residuals and capability gaps.
- Enforce budgets, sandbox boundaries and independent verification.
- Promote only model revisions that beat declared baselines on held-out and challenge tasks.
- Preserve all failed candidates and their counterexamples.

## 8. Immediate implementation order

1. Merge the 25-repository target expansion only after the TEMP tests pass.
2. Run the existing read-only coordinator and inspect the resulting 23-repository workflow evidence snapshot.
3. Use the snapshot to prioritize source-level audits by dependency centrality and active workflow health.
4. Audit the 17 E-CPU learning-stage Ground descriptions against actual implementations, beginning with objective, autodiff, gradient, optimizer, checkpoint, adapter and evaluation.
5. Locate the existing SNC/PNF and VL-I neural compiler source and tests; establish exactly what they construct, train, and verify.
6. Build the smallest CPU reference trainer in TEMP, with E-CPU as an independent teacher/runtime and VLD as the compute-substitution library.
7. Only then expand to multimodal encoders and cross-modal training.

## 9. Promotion and epistemic policy

A successful workflow is not a successful model. A digest is not proof of correctness. A generated architecture is not a trained architecture. A finite test is not generalization.

Every capability claim must be classified as:
- observed in source;
- executed in a recorded run;
- passed against a declared test suite;
- independently verified within a stated scope;
- hypothesized or not yet examined.

A model may propose observations and operations. It may not grant itself authority, change its own oracle, relabel challenge data as training data, or certify its own output.

Model promotion requires an independent verifier and a measurable improvement over an identified baseline. Failed and inconclusive experiments remain in the evidence history.

## 10. First acceptance criteria

The first integrated milestone is not a large model. It is a complete, reproducible, CPU-only learning loop that:

1. obtains source-grounded examples;
2. trains a parameterized model with an explicit optimizer;
3. saves weights, optimizer, RNG and data-cursor state;
4. resumes in a fresh process and reproduces the uninterrupted result within the declared determinism contract;
5. demonstrates improvement on held-out cases;
6. is independently evaluated against a separate reference;
7. records source, data, model and result digests;
8. can compare a neural learner with at least one exact or structural alternative.

Once this works, the same contract can be extended to image, audio, video and cross-modal tasks. This prevents the programme from mistaking infrastructure sophistication for learned capability while still allowing ambitious architectural experimentation.


## 11. Additional multimodal and algorithmic assets discovered during the census

### 11.1 VLD-Genomic-Algebra: pretrained tri-modal parameter foundation

A deeper inspection of the current VLD-Genomic-Algebra README and source tree found a substantially more advanced foundation than the initial census captured.

The repository documents a translation of Google's `google/embeddinggemma-2` checkpoint:
- 1,376 BF16 tensors and 744,371,992 parameters.
- A full GenomicTensor container reported at 358.25 MB.
- A text-only Q8 profile at 305.28 MB and a Q4 profile at 176.62 MB.
- Integer Q16.16 inference, zero-float C11 scalar and AVX2 runtimes.
- A reported 24-example comparison against a PyTorch FP32 oracle.
- Vision and audio tower parameter compilation and a full tri-modal container.

The reported Q8 text profile has mean cosine 0.999455, minimum cosine 0.998941 and 12/12 Recall@1 across the four reported Matryoshka dimensions on that specific 24-example evaluation. These are repository-reported results for a small retrieval evaluation, not broad multimodal benchmark results.

**Critical boundary:** the README states that full 24-layer text-encoder execution is currently covered, while end-to-end vision/audio tower execution remains separately scoped in an archive. The presence of image/audio/video tokens, tower weights or a full tri-modal container must not be described as complete multimodal inference.

The source tree exposes `compiler.py`, `ribosome.py`, `trimodal_tier2.py`, `vld_vision_ribosome.py`, `vld_audio_ribosome.py`, `koopman_5to1_skip.py`, and associated tests. These should be inspected and run before creating duplicate modality encoders.

**Strategic consequence:** treat this checkpoint as a high-value pretrained foundation candidate. First verify its exact artifact availability, upstream revision, model license/terms, tokenizer, preprocessing, and reproducibility. Weights are described as Drive-hosted / locally compiled artifacts rather than ordinary tracked Git files; do not assume they are already downloadable from the repository. Use an authorized, revision-pinned acquisition path and preserve tensor-range provenance.

### 11.2 Virtual-Layer-Observer: executable audio and video observers

The `frontier_multimodal/` directory contains:
- `multimodal_stream_observer.py`
- A WAV PCM acoustic Doppler-shift fixture and receipt.
- A raw RGB24 video stream fixture and receipt.
- C11 and Verilog audio/video twins.
- CRN descriptions for the emitted twins.

The inspected receipt reports:
- Audio: 256 samples, 8 kHz, a synthetic signal-law shift detected at its declared boundary with zero detection lag; exact PCM byte parity and zero floating-point compute in the compiled twin.
- Video: 48 frames of 32×32 RGB24, a synthetic phase-velocity change detected at its declared boundary; 576 probed bytes out of 147,456 total bytes, with exact full-stream byte verification in the receipt and zero floating-point compute in the compiled twin.

These are valuable exact-law observation and temporal change-detection experiments. They do not establish general speech recognition, natural-scene understanding, or semantic video comprehension. Their strongest immediate use is as deterministic modality adapters, temporal challenge generators and CPU reference tasks.

### 11.3 I_Star, S.A.V.C.E and vDNA-Lang: CPU-native algorithmic alternatives

Further README inspection identified additional reusable compute paths:

- **I_Star / KR-HQM:** associative monoid compilation of eligible linear recurrences into logarithmic-horizon matrix composition; tropical/min-plus Viterbi HMM contraction with fail-closed fallback when the required synchronizing condition does not hold; exact validation paths. These are task-specific algorithmic substitutions, not general Transformer replacements.
- **S.A.V.C.E:** integer Q16.16 arithmetic, Sylvester/FWHT factorization, event-driven mismatch gating, bounded integer search and held-out law certification. Its own negative results and precision boundaries should be retained as test cases.
- **vDNA-Lang:** deterministic Genome IR with C11, WASM, WGSL, Verilog and Python execution profiles; integer-only Q16.16 and GF(2^8) operations; a reported Linux C11 swarm and bit-exact cross-substrate checks. This is a portable execution/representation substrate, not a learned language model.

### 11.4 Updated foundation strategy

The first foundation should not be an unnecessary choice between "train from scratch" and "use a pretrained model". Use a three-track baseline:

1. **Pretrained path:** qualify the existing EmbeddingGemma-2 GenomicTensor and text inference path, then determine the exact missing vision/audio execution steps.
2. **CPU-native structural path:** use Structural Vision and Virtual-Layer-Observer for source-grounded image/audio/video observation, temporal change and structural tokens.
3. **Trainable adaptation path:** train small CPU-friendly projection, routing, residual and alignment heads against independently labelled or source-grounded tasks. Compare their outputs with the pretrained and structural baselines.

This lets us measure the value of the hybrid architecture without attempting to reproduce a 744M-parameter foundation before we have established the end-to-end multimodal interface.

## 12. Revised first experiments

The initial CPU reference trainer remains necessary, but it should now be accompanied by these earlier integration probes:

1. **GTN artifact availability and execution probe:** establish whether the exact Q8/Q4 artifacts and required tokenizer/config are accessible through permitted storage; verify hashes and run the existing 24-layer text inference locally or on an Actions runner with sufficient memory.
2. **Audio observer adapter:** expose the VLO audio stream observation as a typed TEMP input, preserve PCM provenance, and replay the synthetic Doppler-shift case through the shared model interface.
3. **Video observer adapter:** expose the VLO sparse temporal probe and full-stream reference as typed TEMP inputs; verify that the observer's compressed evidence preserves the declared temporal distinction.
4. **Cross-modal correspondence task:** construct a small paired audio/video dataset with known shared event identity and deliberately mismatched pairs. Start with structural tokens and a tiny CPU-trained alignment head; do not infer semantic generalization from synthetic phase signals.
5. **Text foundation comparison:** compare a small CPU-trained byte model, the existing TEMP byte-context model, the VLD GenomicTensor text encoder and a structural interpreter on the same held-out retrieval/prediction tasks.
6. **Compute substitution benchmark:** compare the direct reference operator with any FWHT, low-rank, sparse, Q-format, Koopman/recurrence or procedural alternative only where its declared mathematical assumptions apply. Record exactness, error, throughput, memory and task quality.

The full first acceptance criteria in Section 10 remain unchanged: a resumable, evidence-bound training lifecycle must work before any claim of autonomous continual learning.


### 11.5 VLD-Genomic-Algebra v1.1 Tier-2 procedural trainer: useful, but not yet an external-data learner

Source inspection of `src/vld_genomic_algebra/trimodal_tier2.py` found `train_native_tier2_genomic_q16`, a CPU-only Q16.16 trainer. It:
- Generates a deterministic structured context/token stream procedurally.
- Builds exact integer context histograms.
- Updates per-context token logits using integer softmax-like probabilities and integer coordinate/gradient steps.
- Emits a compact int8 genomic seed and a validation perplexity metric.
- Uses no floating-point parameters or gradient tensors.

This is a meaningful alternative-training implementation and should be integrated into the CPU trainer comparison. Its current task is a controlled synthetic grammar: train and validation use the same deterministic context-to-target law on shifted positions. It therefore demonstrates integer parameter adaptation on a generated task, not learning from a real external multimodal corpus or generalizing to an independently sampled semantic distribution.

The function is present in the module, but the inspected top-level VLD test directory contains only `audit_zero_float.py`, `run_v11_e2e_integration.py` and `test_genomic_algebra.py`; the inspected test files did not reference `train_native_tier2_genomic_q16`. Treat the trainer as source-present but not yet independently test-verified until a dedicated test and receipt exercise it.

The same source inspection tightens the vision/audio boundary: `infer_vision_16l_from_gtn` and `infer_audio_12l_from_gtn` read selected normalization tensors from the GTN manifest, then perform much of their attention/convolution and residual mixing through deterministic procedural integer operations. They should not be represented as faithful execution of the complete pretrained vision/audio tower unless a full source-weighted operator path is separately demonstrated.

**Immediate experiment:** add an independent trainer test with an externally supplied corpus, a genuinely held-out source partition, baseline comparisons, checkpoint/resume, and a second implementation of the metric. For the vision/audio paths, compare each output against an independent source-weighted reference and report exactly which tensors/operators are real checkpoint-backed versus procedural.


### 11.6 VL-I: source-directed execution of a much larger original pretrained language model

The VL-I README and qualified experiment reports reveal another major foundation path: original Qwen3.8-27B pretrained weights, source-indexed through VL-64 and executed by architecture-directed layer workers.

The repository documents:
- Immutable source revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- Source-admitted original 64-layer hybrid topology, with Gated DeltaNet and grouped-query attention.
- Eight complete original trained layers executed for a real token.
- Independent CPU PyTorch F64 mathematical parity on the complete trained layer-7 operation, with reported maximum absolute error around `1.78e-15`.
- A two-token experiment preserving independent recurrent and key/value histories, with nontrivial learned attention distributions and reported maximum absolute error around `5.27e-16`.
- Source-bound HTTPS range acquisition, a 128 MiB external cache/host working budget in the cited experiments, and content-addressed causal state/checkpoint receipts.

This is much stronger than an architecture description or synthetic transformer fixture: it is source-bound execution of original trained parameters with an independent numerical implementation. It remains a partial-prefix experiment. The reports explicitly do not claim full 64-layer execution, final vocabulary projection, generated language, full Hugging Face BF16 runtime parity, or a complete multimodal model.

**Strategic consequence:** VL-I should become a primary reference for external-weight navigation, CPU-hosted source-directed execution, causal state recovery and independent operator parity. It can test whether the model can be operated through compact, source-bound windows rather than requiring the entire checkpoint resident in local RAM/VRAM.

### 11.7 Other important roles across the 25-repository set

- **The-Virtual-Layer:** external information as memory, communication paths as computation, typed evidence, admission and minimal realizers. This is the top-level runtime and architectural contract.
- **R-CPU:** physical-signal observations, channel estimation, uncertainty/refusal gates and a reversible Triplet reference language. Useful for real-world signal acquisition and uncertainty-aware sensor tasks; it is not yet a general-purpose physical computer.
- **VL-K:** exact repeated-block/affine Ground evaluation, native C11 and import-free WASM. Useful for fast exact navigation over qualified state transitions, not a general neural engine.
- **VL-64:** constrained 64 KiB state observation/navigation and qualified source-range access; important for external model shard navigation and bounded working memory.
- **Virtual-Ground-Interpreter:** typed task execution, source-grounded interpretation and independently checked operation semantics.
- **FileVisor:** source-revision-pinned remote byte reads, resumable observation history and idempotent writes. It should be the external-data adapter, not a bulk model-weight mirror.
- **Navigable-Compute:** exact induced Boolean rewrite vocabulary (NCR-015) learned from admitted observations and independently checked on unseen contexts. This is a form of structural skill acquisition, with explicit limits on grammar completeness and cost.
- **Algosolve:** a 20-strategy C11/OpenMP + Python solver portfolio with invariant extraction, exact algebraic absorption, routing and independent witness verification. Potential source of CPU search operators and solver baselines.
- **V.I.P:** procedural geometric model synthesis, weak-form local affine charts, sheaf-based morphogenesis and a certified synthetic dataset builder. Useful for candidate dynamical representations and data generation; its inspected morphogenesis path uses NumPy floating-point operations and must not be conflated with the zero-float pipelines.
- **P-NP:** an open mathematical research laboratory. Its results should contribute candidate algorithms and formal obligations, never unverified complexity claims.
- **VL-Math:** Lean 4 and mathematical proof infrastructure for verifying operator laws and substitution preconditions.
- **The remaining representation/algebra repositories (VL-I, VL-K, VL-64, vDNA-Lang, VLD-Genomic-Algebra, S.A.V.C.E and I_Star):** should exchange versioned representation contracts and proof/receipt identities rather than copy implementations into TEMP.

### 11.8 Revised system-level foundation

There are now three distinct, evidence-backed pretrained/formed model paths:

1. **EmbeddingGemma-2 / VLD-Genomic-Algebra:** smaller 744M-parameter pretrained encoder foundation, with qualified integer text inference and incomplete vision/audio end-to-end execution.
2. **Qwen3.8-27B / VL-I:** much larger original pretrained decoder foundation, with qualified source-directed eight-layer/two-token CPU F64 mathematical execution and independent PyTorch parity, but not yet full generation.
3. **VLD Tier-2 procedural genomic trainer:** CPU integer parameter adaptation on a deterministic synthetic context grammar, currently requiring independent tests and external-data generalization.

These should be compared rather than collapsed into one:
- EmbeddingGemma is a plausible first retrieval/representation foundation.
- Qwen is a high-value source-directed causal language execution reference.
- The Tier-2 trainer is a compact candidate for CPU-native learning and optimizer-state lifecycle experiments.

The model-development programme can therefore begin with real pretrained parameters and real CPU learning experiments in parallel. A from-scratch foundation model is not the initial bottleneck.

## 13. Revised immediate experimental priority

After the 25-repository evidence coordinator has run successfully, prioritize:

1. **VL-I replay:** reproduce the saved original Qwen two-token evidence and verify source revision, artifact digest, range-read contracts and recovery tests. This is the strongest existing large-model CPU/external-memory reference.
2. **VLD-GA text baseline:** reproduce the EmbeddingGemma Q8/Q4 text inference receipt and record memory/latency on a CPU runner. Qualify artifact availability and upstream terms before acquiring weights.
3. **VLD-GA multimodal audit:** determine which vision/audio parameters are actually consumed by each operator and which operations are procedural; do not promote current vision/audio functions to pretrained tower parity.
4. **VLO stream adapters:** integrate audio and video observer packets as source-grounded TEMP inputs and retain the exact synthetic fixtures as regression tasks.
5. **Tier-2 trainer verification:** independently test integer training, data partition independence, optimizer/checkpoint state and real external-corpus adapters.
6. **CPU substitution contest:** run exact structural, integer neural, pretrained quantized and sparse/low-rank alternatives against matched tasks and budgets.
7. **Shared model contract:** only after these adapters and baselines are measured, freeze the first common model/training interface.

This order deliberately uses existing pretrained and procedural work to shorten the path to a real integrated system, while preventing synthetic task success, partial-layer parity or parameter compilation from being misreported as general multimodal intelligence.


### 11.9 TEMP's existing neural substrate and the exact missing training layer

Direct inspection of TEMP's current source modules clarifies where the first trainer should be built:

- `tempsynth/q16.py` already defines immutable dense and sparse Q16.16 neural layers, deterministic forward execution, strict integer manifests, model fingerprints, and a Lean-linked zonotope error bound. It does not contain parameter updates, a loss function, backpropagation, optimizer state or a training loop.
- `tempsynth/q16_neural_rup.py` compiles Boolean/RUP verification structures into fixed-weight Q16 ReLU networks and includes a fixed-weight universal ternary attention construction. These are formula-derived verified networks, not general learned language models.
- `tempsynth/network.py` supplies a small explicit-parameter floating-point feed-forward network. Its own module description calls it a construction substrate; there is no optimizer or training loop.
- `tempsynth/sequence.py` defines a manually authored variable-order byte-context probability model and explicitly states that it has no training or hidden updates.
- `tempsynth/datasets.py` already binds train, validation and challenge partitions to source/Ground/Intention execution contexts and fingerprints. It is a useful provenance/evaluation foundation, although a supervised trainer still needs typed targets and a data-cursor contract.
- `tempsynth/benchmark.py` measures repeated execution latency, Python-traced peak allocations and checkpoint size with a separate task-specific information-retention oracle.
- `tempsynth/attention.py` ranks observer-supplied predictions; it correctly does not claim to acquire evidence or generate predictions itself.

This means TEMP already has inference, representation, dataset partitioning, model synthesis and evaluation pieces. The missing layer is an explicit, independently tested parameter-learning lifecycle.

### 11.10 First trainer implementation target

The first new trainer should extend—not replace—`Q16Network` and the existing partition/evidence contracts.

Proposed v0.1 scope:
- Dense Q16.16 layers with linear and ReLU activations only.
- An explicitly specified fixed-point loss and straight-through/declared derivative convention; no claim of exact differentiation through rounded integer operations.
- Deterministic integer SGD, with optional mini-batch accumulation only after the single-example update is independently tested.
- Strict bounds, saturation counters and update receipts.
- A separate high-precision or exact-rational reference on tiny fixtures to check the declared gradient/update rule.
- Immutable parent and child model fingerprints.
- A training-state artifact binding optimizer state, epoch, batch cursor, data partition digests, deterministic sample order and parent model.
- Resume tests comparing uninterrupted training with stop/checkpoint/fresh-process restore.
- Held-out evaluation through an independent evaluator, not the training objective itself.

In parallel, add a trained byte-ngram baseline from actual source text using integer context counts. This is a legitimate CPU language-model baseline and a useful comparator, but must be labeled as a statistical sequence model rather than a neural Transformer. It should use disjoint train/validation/challenge sources and source/license manifests.

The first learned model does not need to be large. It must be genuinely updated by data, reproducibly resumed, measurably better than its initialization and independently evaluated. The next iteration can expand from classification/regression to next-token prediction, then modality adapters and cross-modal objectives.

### 11.11 E-CPU model-orbit status and PR boundary

E-CPU's open PR #270 adds an optional `.[model]` extra for PyTorch and a dedicated CPU model-orbit workflow. Its recorded model-orbit job passed, but the same PR's broader verification matrix still contains failures in privileged Linux observation, state relation and one live GitHub conditional-comparison job. PR #272 is a later repair batch covering several runtime and test regressions, but its broad specification matrix was queued at the time of this census and its own description acknowledges remaining conformance debt.

Neither PR is treated as merged or as a fully green E-CPU baseline. The model-orbit success is useful evidence for the optional CPU PyTorch path; the unresolved checks remain blockers to claiming the complete E-CPU integration gate is healthy.


### Historical baseline: first 23-repository CPU language-model campaign — 2026-12-26

Before the 24- and 25-peer expansions, the first end-to-end campaign completed on [In-Formation-Space run #51987118487](https://github.com/Kier73/In-Formation-Space/actions/runs/51987118487). It observed 23 public repositories and 506 directed messages. The README partition was 15 train / 4 validation / 4 challenge repositories; the exchange partition was 210 train / 12 validation / 12 challenge messages, with cross-partition edges excluded.

| Corpus | Selected model | Validation bits/token | Unigram baseline | Validation gain | Challenge bits/token | Decision |
|---|---|---:|---:|---:|---:|---|
| README | Byte 2-gram | 3.5081 | 5.0031 | 29.9% | 3.9201 | Accepted |
| Exchange | Byte 3-gram | 2.5859 | 5.3072 | 51.3% | 2.3239 | Accepted |

This is retained as the historical first learning result, not the current model registry baseline. The later 24- and 25-peer campaigns expand the repository set and have separate provenance and evaluation receipts.

### Virtual Layer Observer: first CPU multimodal observer validation

The first CPU-only multimodal observer workflow completed successfully in [Virtual Layer Observer run #51987665833](https://github.com/Kier73/Virtual-Layer-Observer/actions/runs/51987665833). It independently reproduced audio transition detection at sample 129 and video transition detection at frame 25, both with zero detection lag and zero C11 parity drift. It also passed sheaf-H1 resolution, zero-floating-point audit and native observer checks. Sparse video probing read 576 bytes while verifying all 147,456 RGB24 bytes.

The retained [frontier multimodal artifact](https://github.com/Kier73/Virtual-Layer-Observer/actions/runs/51987665833/artifacts/17926917820) contains the receipt, generated WAV/RGB24 streams, CRN capsules and C/Verilog twins. This is verified synthetic audio/video observation, not general speech or arbitrary-video understanding.

### First 24-repository CPU training and Agent Improv challenge epoch

The In-Formation-Space hourly exchange completed run [52027890334](https://github.com/Kier73/In-Formation-Space/actions/runs/52027890334) against the merged 24-peer roster.

Verified exchange receipt:
- 24 public peers observed; 0 unavailable and 0 withheld.
- 552 directed peer messages.
- 259 source artefacts, 1,946 operation candidates, 490 invariant candidates, 101 schema-contract candidates and 263 test-evidence candidates.
- Summary digest: `85b33d2c96a87ce98c328cd47f0125d8de855d841e388660fe4d3d1277f91459`.
- Agent Improv was added to the challenge partition, not the training or validation partitions. Its directed inbox is recorded in the exchange ledger.

The same run trained two deterministic CPU integer-count byte n-gram models. Both passed the predeclared validation/challenge promotion policy:
- README corpus: order 2, validation gain 29.88% over unigram, challenge bits-per-token ratio 0.7872.
- Peer-exchange corpus: order 3, validation gain 51.26% over unigram, challenge ratio 0.4832.
- Both models were promoted; GPU was not required.

The content-addressed release is [`byte-lm-06303dbe2fe6f3eb-948234450fcc9303`](https://github.com/Kier73/In-Formation-Space/releases/tag/byte-lm-06303dbe2fe6f3eb-948234450fcc9303). It contains the two promoted model files and a provenance manifest binding them to the trainer commit, exchange run, source artifact digest and model fingerprints.

Interpretation boundary: this is a small CPU byte-language-model baseline trained on repository text and explicitly candidate-only peer messages. The 24-peer run validates the exchange/training/promotion pipeline and held-out challenge guard; it does not establish neural-scale language generation, multimodal semantic understanding or autonomous agent competence. The exchange's structural and lexical relations remain candidates until independently tested.



### First 25-repository exchange and CPU byte-model result — 2026-12-27

The coordinated exchange roster now contains 25 public repositories, including Agent-Improv and Formal Papers. In-Formation-Space run `52037675736` published an immutable epoch at `exchange-ledger/2026/12/27/013104Z-run-52037675736-attempt-1/`.

**Exchange evidence**

- 25 observed public peers; 0 unavailable and 0 withheld peers.
- 600 directed exchanges and 25 complete inboxes.
- 1,203 structural candidates, 414 lexical candidates and 142 contract candidates.
- 521 typed README claims, 267 source test-evidence observations and 459 source-invariant observations.
- 1,952 source-operation observations, 100 schema-contract observations and 32 workflow-pin observations.
- Exchange summary digest: `6d97e798f54171ecedc1ffa5626b3dac60270e780346d693bddd91024be4f28c`.

These are static/textual observations and candidate relationships. The exchange explicitly records that typed README claims are unverified and that structural/lexical relations are not semantic discoveries or independent verification.

**Training contract**

The matching TEMP trainer was pinned to commit `03fe1e78ee8fae56014969e7d053e3d510d4e6b5`. It held the following six repositories out from both training and validation:

- `Kier73/Virtual-Layer-Observer`
- `Kier73/V.I.P`
- `Kier73/temp`
- `Kier73/Intelligent-Emulation`
- `Kier73/Agent-Improv`
- `Kier73/formal-papers`

The resulting split was 15 training, 4 validation and 6 challenge README documents; the within-split exchange counts were 210 training, 12 validation and 30 challenge messages. No cross-partition messages were used.

**CPU byte n-gram results**

Both independently evaluated corpora passed the existing promotion contract:

| Corpus | Selected order | Validation gain vs unigram | Challenge guard ratio | Promotion |
|---|---:|---:|---:|---|
| Directed exchanges | 3 | 0.512526 | 0.487520 | Accepted |
| README documents | 2 | 0.298806 | 0.793915 | Accepted |

- Directed-exchange model fingerprint: `69e0cf2dda4b5c89245babd34811eeb44c44ae6689dee69730c2c5e3efec101e`.
- README model fingerprint: `06303dbe2fe6f3eb4cc7843570d9e2a37d9899131d644921472ae12bca4cae64`.
- Input artifact digest: `8896d02b037e7d42ec7525687e3ebb1f529ec51922c9f0dc781d067f2b07910c`.
- Backend: CPU; GPU required: false.
- Retained training artifact: `exchange-byte-lm-52037675736-1`.

This is the byte n-gram baseline, not the separate causal byte Transformer introduced in PR #67. It demonstrates that the 25-peer corpus, repository-disjoint validation/challenge split, model selection and promotion pipeline execute end to end; it does not establish neural-scale language generation or general semantic understanding.

**Release provenance note**

The training job checked out the correct TEMP trainer commit above. The first run published non-canonical tag `byte-lm-06303dbe2fe6f3eb-69e0cf2dda4b5c89`. The corrected second run published the canonical [release](https://github.com/Kier73/In-Formation-Space/releases/tag/byte-lm-03fe1e78-06303dbe2fe6f3eb-69e0cf2dda4b5c89), which binds the actual TEMP trainer commit `03fe1e78ee8fae56014969e7d053e3d510d4e6b5` and source exchange run `52037675736`.

### Agent Improv executable multimodal bridge

Agent Improv is now a tested consumer of the TEMP contract and the published CPU exchange model. Its CI checks out pinned TEMP and Virtual Layer Observer revisions, downloads the immutable model release, verifies the model-file SHA-256 and canonical model fingerprint, and generates a bounded packet-conditioned continuation with provenance bound to the source packet.

The VLO adapter also executes the complete synthetic audio and video observer pipelines and converts their certified results into TEMP `TrainingExample` records. It keeps pre-transition observations in the input packet and places the known transition sample/frame in the separate verified target. The adapter rejects mismatched source digests, nonzero detection lag, nonzero native parity drift, unresolved sheaf state and defective video K3 guards.

The predictive serialization now deliberately excludes packet ID, raw-source SHA-256 and wall-clock timestamp, while the full packet fingerprint and episode receipt retain them. This prevents identity-only fields from becoming easy model shortcuts.

Agent Improv CI now passes:
- Full Python syntax compilation across the research modules.
- Portable Gemma asset-path tests (the exact Gemma tokenizer remains an external runtime asset).
- All 82 committed GTN2C model shard seal and Merkle-root checks.
- The Virtual Layer native Rust core and WebAssembly verifier builds.
- Existing cold-start inverse-evaluation and three-way parity suite.
- TEMP packet bridge, published CPU model loading/generation, and VLO audio/video adapter tests.

This is a real packet-to-model execution path and reproducible synthetic data adapter. It remains a CPU byte-language baseline and structured-observation experiment, not yet a trained neural multimodal decoder or open-domain media understanding system.
