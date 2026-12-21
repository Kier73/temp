"""A tiny byte predictor with manually authored context probabilities."""
from tempsynth.sequence import ContextByteModel


def build_model() -> ContextByteModel:
    # Illustrative priors only; these are not corpus-trained probabilities.
    return ContextByteModel.from_probabilities({
        b"": {ord(" "): 0.20, ord("e"): 0.12, ord("t"): 0.09, ord("a"): 0.08},
        b" ": {ord("t"): 0.18, ord("a"): 0.12, ord("i"): 0.08},
        b"t": {ord("h"): 0.35, ord("e"): 0.12},
        b"th": {ord("e"): 0.65},
    })


if __name__ == "__main__":
    model = build_model()
    sample = b"the time"
    print(f"model=manual-byte-priors")
    print(f"sha256={model.fingerprint}")
    print(f"sample={sample!r}")
    print(f"bits_per_byte={model.bits_per_byte(sample):.4f}")
    print(f"next_after_space={model.predict_next(b' ')}")
