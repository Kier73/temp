# External interpreter substrate v0.1

## Objective

Test an intelligence architecture whose persistent capability is primarily its
ability to address, observe, interpret, compose, verify, and act on information
held by external systems. TEMP should not require a fixed domain corpus or a
central registry of facts to begin operating.

This is not "no prior structure". A bootstrap grammar is necessary:
- address and read a source;
- bind observations to source revision and content digest;
- transform typed representations through explicit interpreters;
- compare, verify, and preserve derived invariants;
- write only through an explicit capability and expected-revision check.

## Separation of concerns

1. **External address spaces** own source data and its persistence.
2. **I/O adapters** navigate and acquire bounded observations. A source locator
   is supplied at the point of inquiry; the interpreter registry is not a
   catalogue of world contents.
3. **Interpreter registry** contains executable operations and typed contracts,
   not source documents. Runtime callbacks are injected; artifacts never load
   arbitrary code.
4. **Interpretation receipts** bind every operation to the exact source
   revision, source digest, input digest, output digest, and interpreter identity.
5. **Epistemic records** distinguish proposed, observed, inferred, predicted,
   challenged, verified, refuted, and unknown claims. Each evidence link binds
   a source fingerprint, interpretation fingerprint, observation digest, and
   locator. A verification receipt binds an adjudication to a verifier identity,
   challenge-set digest, and exact evidence fingerprints. A digest is an
   integrity binding, not proof of truth or verifier independence.
6. **Structural memory** may retain verified relations, invariants, interpreter
   definitions, and receipts. The final interpreted value remains transient
   unless a caller deliberately persists it.
7. **Write capabilities** are separate from read capabilities. A write requires
   an explicit writer and expected revision, making stale writes detectable.

## First implementation

`tempsynth.external` adds:
- `snapshot_from_range_observation`: adapts FileVisor's verified range observations
  into TEMP source snapshots without reimplementing network transport.
- `SourceRef` / `SourceSnapshot`: source identity is separate from transient
  bytes; payload digest and byte length are verified. Revision strength is
  explicit (`strong`, `weak`, `unknown`), and content identity is separate from
  source-revision identity.
- `InterpreterRegistry`: injected operations with typed input/output kinds.
- strict UTF-8 and JSON interpreters as minimal bootstrap operations.
- `interpret`: deterministic, source-bound per-step receipts.
- `write_external`: explicit compare-and-swap write interface and receipt.

No learned model weights, safetensor registry, domain corpus, or automatic
knowledge base is required by this substrate.

The `tempsynth.planning` module searches the registered typed operation graph
for bounded paths between representation kinds. Plans bind to the exact
registry fingerprint and each operation's spec fingerprint; execution refuses
if the registry changes after planning. The initial planner admits only
operations with an explicit empty-configuration contract, avoiding implicit
parameter guesses.

The `tempsynth.epistemics` module prevents parser output from silently becoming
semantic truth. The live cycle now emits source-linked `observed` claims for
measured feed properties. Only a challenge-bound receipt from an explicitly
identified verifier can move a claim to `verified` or `refuted`; an
inconclusive challenge remains `challenged`. The receipt records the
independence basis but cannot cryptographically establish that independence. The first interpreters are
small deterministic transducers, not evidence of general intelligence.

Remote transport is deliberately delegated to FileVisor rather than duplicated
inside TEMP. The scheduled workflow pins FileVisor's `RemoteHTTPSource`,
which performs public-IP resolution and pinning, explicit host admission,
redirect rejection, byte-range validation, revision checks, and resource
budgeting. TEMP consumes the verified observation and focuses on interpretation.

## Iterative research protocol

Each scheduled Actions cycle should:
1. fetch bounded external observations through FileVisor's admitted range transport;
2. interpret them using the current typed operation graph;
3. emit source and per-step digests, coverage, uncertainty, and resource data;
4. compare candidate interpreter compositions against frozen independent
   challenge cases and a prior baseline;
5. retain only evidence and structural improvements, not the fetched corpus;
6. propose the next smallest interpreter extension from observed failures;
7. admit code changes only through tests, independent verification, and review.

An Actions cycle is an experiment, not a self-authorizing code mutation. It may
update a data-only evidence ledger, but it must not execute code discovered in
external sources or promote its own unverified interpreter.

## Research hypotheses

- A small, typed interpreter grammar can be reused across heterogeneous sources.
- Structural memory and source-addressable evidence may provide better
  persistence efficiency than copying all encountered content.
- Cross-source relations can be discovered by composing interpreters rather
  than by maintaining a global fact registry.

These remain hypotheses until evaluated on held-out, changing external sources.


## Epistemic contract milestone

The first live cycle now emits compact source-linked claim records for
deterministic measurements (such as parsed entry count and distinct category
count). They remain `observed`, not `verified`. This is deliberate: repeating
the same parser or hashing its output is not independent corroboration.

The evidence model is designed to make later cross-source verification
auditable:
- source fingerprint and revision/scope identity;
- interpreter-chain fingerprint;
- digest of the exact observed structure;
- precise structural locator;
- claim assumptions and limitations;
- verifier identity/version and frozen challenge-set digest;
- exact evidence fingerprints checked by the verifier.

An independent verification receipt is a record of an adjudication, not a
mathematical proof. Trust in verifier independence must come from the
experiment's separately governed verifier implementation and data partition.


## Interpreter composition search milestone

TEMP now searches the trusted operation registry for typed paths from an input
representation to a requested output representation. Search is deterministic,
bounded by depth, candidate count, and expansion count, and reports truncation.
It does not execute code from external sources or synthesize executable
callbacks. A plan binds to the exact registry and operation-spec fingerprints;
execution refuses registry drift.

The live external cycle now asks the planner for a path from `bytes` to
`json`, then executes the selected trusted chain. The current Atom metadata
parser and strict JSON parser are alternative text-to-JSON operations. The
selected path is recorded in the receipt. This is a first demonstration of
operation-order construction, not yet adaptive semantic interpreter learning.


## Source revision confidence and content identity

A URL is an address, not a version. A source may expose a strong ETag, a weak
validator, a last-modified hint, or no stable revision metadata at all.

TEMP therefore separates:
- **source fingerprint:** locator + revision claim + revision strength + content identity;
- **content fingerprint:** observed digest + byte length + media type + observed scope.

When the same bytes are reacquired from an unversioned source, the content
fingerprint remains stable while the source fingerprint changes with the
session-local revision identity. This prevents a session nonce from being
mistaken for a durable version identifier while still permitting content-level
comparison.

The current arXiv probe reports revision strength `unknown`. It can establish
the identity of the bytes it read, but a later revisit must reacquire the
relevant content and compare digests; it cannot safely assume that the URL
still denotes the same revision. The digest does not reconstruct discarded
bytes. This is a first-class constraint for external-data-first intelligence,
not a transport implementation detail.


## Active observation and information gain

The new `tempsynth.acquisition` module ranks proposed source reads by expected
information gain per byte. A query explicitly binds:
- the current source fingerprint and exact byte range;
- the competing hypotheses and current prior distribution;
- predicted outcome likelihoods for each hypothesis;
- the predictor identity and version.

The planner chooses one next read, not a batch. After the observation is
interpreted, a receipt binds the actual outcome and observation digest to the
planned query and records the Bayes-updated posterior. One-at-a-time selection
avoids silently assuming conditional independence or reusing a stale prior
across a batch.

This is a planning mechanism, not a source acquisition mechanism. The
likelihoods are predictions and may be miscalibrated. The current example is
synthetic; the next integration step is to generate candidate ranges from
Structural Vision / FileVisor observations, acquire the selected range through
FileVisor, and compare predicted outcomes with observed ones. Calibration and
decision quality must be measured on held-out tasks.


## FileVisor-backed active acquisition vertical slice

The live active-acquisition workflow now exercises a complete one-read loop:

1. FileVisor describes the remote source and returns a revision-scoped descriptor.
2. TEMP converts that descriptor to a `SourceAddress` before reading content.
3. Candidate byte ranges are proposed with explicit hypotheses, priors, and
   predicted outcome likelihoods.
4. TEMP selects one range under a strict byte budget using expected
   information gain per byte.
5. FileVisor acquires exactly that range, applying its revision and transport
   rules. Unknown-revision sources are limited by FileVisor to one range read
   per source session.
6. The observed marker is interpreted and bound to the source address,
   acquisition plan, range digest, and posterior update receipt.
7. The workflow persists only the compact evidence record, not the acquired
   range body.

The current Atom-prefix and closing-tag likelihoods are hand-declared
experimental predictions. The workflow demonstrates the acquisition
architecture, not learned or calibrated active perception. The next step is
to estimate likelihoods from training observations and evaluate calibration,
decision quality, and cost on held-out sources.


## Exact structural acquisition bridge

Structural Vision already has exact acquisition engines for finite-field
linear and polynomial transition models. Its polynomial acquisition selector
can produce a replay-verified minimum-cost set of action/state measurements
that completes the declared coefficient-space rank within the supplied
candidate set. That is a different objective from Shannon information gain.

TEMP now provides a narrow bridge:
- consumes a Structural Vision selection only if its own `verify()` replay passes;
- maps each selected logical action/state candidate to an explicit byte range;
- preserves the selection digest, exact cost, state, action, and declared
  optimality scope;
- enforces byte/read budgets and rejects overlapping ranges;
- refuses multi-range plans when the source revision strength is unknown,
  matching FileVisor's one-range-per-session policy for unversioned sources;
- executes through a FileVisor-compatible `read_range` interface and emits
  range receipts without embedding acquired bytes in the receipt.

The bridge does not recreate Structural Vision's optimizer and does not infer
physical byte offsets from semantic states. A separately verified range
manifest must map logical candidates to source ranges. This is intentional:
logical identifiability and physical addressability are separate contracts.

The two acquisition objectives now coexist:
1. **Expected information gain per byte** for uncertain hypotheses with a
   predictive likelihood model.
2. **Exact rank-completing minimum-cost acquisition** for finite algebraic
   models with a replay-verifiable candidate set.

Neither objective should be substituted for the other. Their optimality claims
have different assumptions and scopes.


## Structural Vision attention-to-acquisition bridge

The active acquisition planner can now consume Structural Vision observation
units and prediction outputs directly. It:
- applies the existing residual/uncertainty attention ranking;
- resolves each selected unit's provenance to an end-exclusive byte range;
- requires the provenance source to match the planned FileVisor source address;
- requires the caller to bind the observation to the exact source revision;
- requires an explicit hypothesis prior and outcome-likelihood model for each
  selected unit;
- binds the query and final acquisition plan to the exact source revision,
  Structural Vision observation fingerprint, and attention rank.

Residual and uncertainty are used only to prioritize candidate units. They are
not converted into probabilities. The likelihood model must be supplied
separately and is responsible for its own calibration. The subsequent
information-gain selector can choose a lower attention-ranked target when its
predicted information gain per byte is higher.

This connects Structural Vision's active inspection with FileVisor's external
address spaces and TEMP's probabilistic query planner without collapsing their
different meanings.


## End-to-end polynomial active acquisition and held-out challenge

A remote experiment now composes the actual Structural Vision polynomial
identification/acquisition engine with FileVisor range reads and TEMP's
epistemic adjudication. Both the compact range index and transition source are
fetched from immutable raw GitHub commit URLs through FileVisor; the source
exposes a strong HTTP revision validator:

1. Read one seed transition from a line-addressed external fixture through
   FileVisor.
2. Identify the remaining affine polynomial hypothesis family over
   `GF(2)^3`, with total degree at most one.
3. Ask Structural Vision for a replay-verified minimum-cost acquisition set
   that completes the declared coefficient-space rank.
4. Map each selected action/state query through a compact sidecar index to
   exact byte ranges.
5. Acquire only those selected ranges through FileVisor.
6. Reconstruct the model from the seed plus selected observations and verify
   uniqueness inside the declared hypothesis class.
7. Predict a state deliberately withheld from model fitting.
8. Acquire that held-out transition through a separate range read and compare
   the actual next state with the prediction.
9. Emit a challenge-bound verification receipt and an epistemic claim.

The successful CI experiment selected three training ranges (165 bytes),
combined with a 55-byte seed, identified a unique model within the declared
class, and correctly predicted a withheld transition. The held-out range
required another 55 bytes, for 275 bytes transferred from a 440-byte source.
The resulting claim was adjudicated `verified` against that one held-out
transition. The compact receipt contains range digests and evidence lineage,
not the source body.

This is the first complete remote controlled demonstration of the central loop:
external observation → exact acquisition → model construction → prediction →
external challenge → verified claim. The data and index are both acquired from
revision-pinned remote addresses, and all byte ranges share the strong source
revision. The experiment remains deliberately narrow: the sidecar index is
provided, the hypothesis class is known in advance, and one held-out transition
does not establish generalization beyond the finite fixture. The next
experiment must generate its own range index from structural observations and
test transfer to a different transition family.


## Remote revision-addressability probe

A manual workflow now probes the same transition fixture through its immutable
`raw.githubusercontent.com` commit URL. It asks FileVisor to describe the
source, reads a bounded prefix, and reads a second bounded range only when the
HTTP descriptor supplies a strong or weak revision validator. It records the
revision-strength classification, exact range digests, request count, and
bytes transferred without retaining source bytes.

The commit-addressed URL is itself an immutable locator, but this probe does
not silently promote that URL property into an HTTP validator. The next design
decision is whether FileVisor should accept an explicit, verified
content-addressed revision anchor as a separate source of revision authority.
That would allow multiple ranges from an immutable commit URL even when the
server omits ETag, without weakening the conservative policy for ordinary
mutable URLs.


## Verified model handoff to Intelligent Emulation

After TEMP's held-out challenge adjudicates the polynomial claim as verified,
the experiment exports a canonical
`tempsynth.verified-polynomial-model.v1` envelope. It contains the affine
coefficients, source-address fingerprint, training range digests, and the
challenge-bound verification receipt. The envelope is written as data; it
contains no executable source.

Intelligent Emulation's
`polynomial_model_adapter.py` validates the model fingerprint, source
identity, training evidence digests, and verification receipt. It then
compiles the supported affine GF(2) subset into the existing allowlisted
`set_literal` and `xor` Genome primitives with explicit state-dimension and
bit-domain invariants.

The TEMP CI workflow checks out Intelligent Emulation at a pinned commit,
imports the model artifact produced earlier in the same run, and compares the
compiled genome against a separate polynomial evaluator for every state in
the finite `GF(2)^3` state space. No imported code is executed. Unsupported
polynomial families and unverified envelopes are rejected.

This is a first end-to-end model transfer between repositories: Structural
Vision identifies, FileVisor acquires, TEMP verifies and exports, and
Intelligent Emulation emulates the verified model.


## Capability-scoped external writes and durable recovery

The external I/O contract now distinguishes read addressability from write
authority. A `WriteCapability` is scoped to one exact source-address
fingerprint, a finite set of permitted operations, and a maximum payload size.
Writes are refused for unknown-revision sources, stale or mismatched source
addresses, unauthorized operations, and payloads over the declared limit.

`write_external` requires that capability and a stable idempotency key. The
sink contract requires compare-and-swap against the expected source revision
and deduplication by idempotency key. A successful write returns a receipt
binding the old/new revisions, payload digest, capability fingerprint, source
identity, and operation identity.

`write_external_durable` coordinates the effect with FileVisor's
prepare/commit/publish operation ledger:
- prepare the operation with a canonical descriptor;
- deliver the CAS write using the ledger's stable operation ID;
- commit the write receipt;
- publish only after the sink has acknowledged delivery.

The tests simulate process loss after the sink effect but before ledger commit,
and after commit but before publish. In both cases, retrying with the same
operation ID lets the idempotent sink return the original result without
applying the write twice. A fully published replay returns the committed
receipt without another sink call. A cross-repository integration test now
composes TEMP's durable coordinator with FileVisor's actual
`LocalFileCASAddressSpace` and real `OperationLedger`.

FileVisor now provides a local reference sink with root confinement,
content-addressed strong revisions, atomic whole-file replacement, and its own
durable idempotency journal. This is not yet a remote HTTP write adapter.
The current `WriteCapability` is an explicit in-process authorization
contract, not an unforgeable security token; production issuance must be
controlled by a trusted authority and bound to the host's identity/permission
system. The sink must independently guarantee idempotency for the operation
ID. The ledger alone cannot make an arbitrary external effect exactly once.
The local adapter's lock coordinates cooperating FileVisor writers; its root
must be controlled so unrelated processes cannot bypass the CAS protocol.
The next step is to bind a real FileVisor writable address space or external
service to this contract, then use E-CPU's execution ledger for multi-step
actions whose effects and recovery span several systems.
