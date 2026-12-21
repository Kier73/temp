"""A two-layer XOR circuit whose weights are specified by hand."""
from tempsynth import Layer, ManualNetwork


def build_xor() -> ManualNetwork:
    # Hidden unit 1 computes OR(x1, x2); hidden unit 2 computes AND(x1, x2).
    hidden = Layer(
        weights=((1.0, 1.0), (1.0, 1.0)),
        biases=(-0.5, -1.5),
        activation="step",
    )
    # XOR = OR AND NOT(AND): step(OR - 2*AND - 0.5).
    output = Layer(
        weights=((1.0, -2.0),),
        biases=(-0.5,),
        activation="step",
    )
    return ManualNetwork(input_size=2, layers=(hidden, output), name="manual-xor")


if __name__ == "__main__":
    model = build_xor()
    print(f"model={model.name}")
    print(f"sha256={model.fingerprint}")
    print(f"parameters={model.parameter_count}")
    for pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
        print(f"{pair} -> {int(model.run(pair)[0])}")
