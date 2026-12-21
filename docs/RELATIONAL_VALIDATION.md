# Relational model validation gate

The initial relational model is a finite, function-free Horn-style rule system. It performs deterministic forward chaining over ground facts and records one derivation for each newly inferred fact.

Acceptance checks:
- Variable unification respects repeated-variable equality.
- Rule conclusions cannot contain variables absent from the premises.
- Initial facts must be ground.
- Inference is deterministic under reordered input facts.
- Fixed-point inference stops when no new facts are produced.
- The declared round limit is enforced rather than silently truncating inference.
- Tests include transitive relation composition and inherited properties.
