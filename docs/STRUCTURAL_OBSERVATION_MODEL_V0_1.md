# Structural observation model v0.1

## Source contract

This adapter accepts the modality-neutral Structural Vision Observation model: a source ID and modality, units with ID/modality/kind/features/position/provenance/metadata, and typed directed relationships. A separate SourceRef envelope binds the source ID, revision, asserted SHA-256 digest, scope and acquisition provenance.

The adapter is a contract-level bridge, not a copied dependency. It does not import Structural Vision or claim that an arbitrary external observation has been authenticated. The digest is format-checked and carried forward; the source bytes are not available here for independent digest recomputation. Source scope remains explicit.

## Tokenization

Each observation becomes a deterministic, deduplicated set of relational facts:
- source-evidence and observation-modality preserve source-level identity and scope;
- unit preserves unit identity, modality and kind;
- feature and position preserve exact finite floating-point values using Python's hexadecimal float representation (no quantization or pooling);
- origin and byte-range preserve per-unit provenance, including partial ranges;
- relationship preserves the original directed relation kind and weight;
- linked provides a type-erased directed edge for explicitly declared generic graph reachability;
- unit-metadata and observation-metadata preserve JSON-compatible metadata as canonical JSON lexemes.

All feature names, positions, metadata keys and relation endpoints remain attached to their originating unit IDs. The tokenizer does not infer hidden visual content or collapse different modalities into grayscale.

## Composed reasoning

The structural observation adapter feeds its facts into the existing relational model adapter. The example derives transitive reachability over observed relationships and binds feature descriptions to their unit kind. This demonstrates an observation-to-symbolic-reasoning path; it is not a visual classifier and does not establish real-world semantic recognition.

## Cross-repository grounding

The design follows Structural Vision's actual modality-neutral dataclasses in src/structural_vision/models.py and its accepted compose-by-contract decision. It is also informed by In-Formation-Space PIX-002, which already ran a 128×128, 24-frame chromatic synthetic scene through source-linked Structural Vision units, 736 typed relationships, GSM-004/GSM-005, V.I.P geometry and temporal operators, and intervention-aware future-observation quotients. PIX-002's synthetic results are not generalized into real-image claims here; this adapter only consumes the public observation shape.

## Evidence and limitations

Tests cover identity mismatch, malformed digests, duplicate IDs, dangling edges, non-finite values, provenance ranges, deterministic tokenization and a composed transitive-reachability task. The source digest is not verified against source bytes. Metadata must be JSON-compatible. This version does not yet implement active attention, finite future-observation quotients, image decoding, learned classification, or compression. It is a structural token bridge with explicit evidence preservation.