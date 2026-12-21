# Intelligent Emulation Genome bridge v0.1

## Purpose

TEMP can now wrap a data-only Intelligent Emulation EmulationGenome as a typed ModelGraph component. This connects Intelligent Emulation's explicit state/operation/invariant language to TEMP's composition, execution-context receipts, bounded evaluation and candidate-selection mechanisms.

The adapter imports no Intelligent Emulation package at runtime by default. A caller injects trusted genome-loader, compiler and runner functions from a pinned Intelligent Emulation installation. The genome artifact itself contains JSON data only.

## Contract

The adapter accepts only the exact intelligent_emulation.genome.v1 top-level fields:
- schema;
- system_id and version;
- initial_state;
- operations;
- invariants.

The component stores the normalized genome document and a positive maximum-step budget. It has one JSON program input and one JSON result output.

At registration time the caller provides:
- a trusted EmulationGenome.from_dict-equivalent loader;
- compile_genome;
- run_program.

No module path, function name, Python source or dynamic import instruction can be supplied by the genome. The evaluator ID is fixed by TEMP and resolved only through EvaluatorRegistry.

## Receipt and state verification

The adapter verifies:
1. the trusted loader returns exactly the same canonical genome document;
2. the compiled SystemDefinition implementation digest equals the genome digest;
3. the final state digest recomputes;
4. each execution receipt digest recomputes from its canonical fields;
5. the predecessor receipt digest forms a continuous chain;
6. system and contract identities match on every receipt;
7. revision transitions match committed/rejected status;
8. committed transitions bind candidate and after-state digests;
9. the final state matches the final verified receipt.

The result preserves full per-operation receipt data, the final state, state digest, genome identity, contract identity and receipt-chain digest. TEMP's outer ComponentReceipt then binds the complete result to the graph, evaluator version and execution context.

## Cross-repository test

CI checks out Intelligent Emulation at pinned revision 5ec16a05e0b0536609f05f8a75e0d945a72691b2. The integration test executes a small declarative integer counter genome through the actual Intelligent Emulation compiler and kernel, checks the final result against a separately written arithmetic reference, verifies receipt chaining, confirms invariant rejection is preserved as an uncommitted result, and rejects tampered receipts and invalid program shapes.

The test does not claim that all EmulationGenome operations or all Intelligent Emulation targets are now supported by TEMP. It validates the adapter boundary against the actual pinned interpreter.

## Cross-repository architecture

- Intelligent Emulation remains the owner of Genome semantics, primitive definitions, invariant semantics and the trusted state-transition interpreter.
- TEMP owns model composition, candidate search, independent-oracle evaluation and promotion policy.
- E-CPU owns durable operation and computation recovery authority.
- Structural Vision / In-Formation-Space own source-linked observation and observer-relative evidence.

The same Genome may be evaluated under different independent references, but the reference must not be the candidate interpreter itself. For the counter experiment, the oracle is a direct arithmetic calculation independent of the Genome compiler.

## Limits

- The adapter is an execution bridge, not a sandbox. Only trusted callbacks should be injected.
- Genome programs are bounded by max_steps.
- No automatic translation of arbitrary Python handlers is attempted.
- This does not make model predictions observed facts.
- A successful finite run does not establish universal equivalence.
- TEMP's graph checkpoint and E-CPU's durable operation ledger are still separate; a later adapter must preserve E-CPU's commit-versus-delivery semantics.
