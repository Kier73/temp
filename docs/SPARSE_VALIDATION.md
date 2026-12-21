# Sparse model validation gate

The sparse layer representation stores only declared non-zero connections. Missing connections contribute exactly zero. The same hand-authored XOR circuit is implemented once as dense layers and once as sparse layers.

Acceptance checks:
- Dense and sparse implementations produce identical outputs on all four Boolean inputs.
- Sparse connection indices are unique and within the declared input width.
- Zero-valued sparse edges are rejected to preserve canonical representation.
- Sparse artifacts round-trip with the same model fingerprint.
- CI runs the full test suite and all model demonstrations.
