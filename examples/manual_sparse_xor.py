"""The same manually wired XOR circuit using sparse connection storage."""
from tempsynth import ManualNetwork, SparseLayer


def build_sparse_xor() -> ManualNetwork:
    hidden = SparseLayer(
        input_size=2,
        connections=(
            ((0, 1.0), (1, 1.0)),
            ((0, 1.0), (1, 1.0)),
        ),
        biases=(-0.5, -1.5),
        activation="step",
    )
    output = SparseLayer(
        input_size=2,
        connections=(((0, 1.0), (1, -2.0)),),
        biases=(-0.5,),
        activation="step",
    )
    return ManualNetwork(input_size=2, layers=(hidden, output), name="sparse-manual-xor")


if __name__ == "__main__":
    model = build_sparse_xor()
    print(f"model={model.name}")
    print(f"sha256={model.fingerprint}")
    print(f"stored_weights={model.nonzero_weight_count}")
    for pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
        print(f"{pair} -> {int(model.run(pair)[0])}")
