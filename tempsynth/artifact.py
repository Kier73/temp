"""Strict, deterministic serialization for manually specified networks."""
from __future__ import annotations

import json

from .network import Layer, ManualNetwork, NetworkError, SparseLayer


class ArtifactError(ValueError):
    """Artifact is malformed, unsupported, or fails its identity check."""


def serialize_network(model: ManualNetwork) -> bytes:
    """Serialize a network and its identity as canonical UTF-8 JSON bytes."""
    document = {
        "artifact_schema": "tempsynth.network-artifact.v1",
        "model": model.manifest(),
        "model_fingerprint": model.fingerprint,
    }
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def deserialize_network(payload: bytes) -> ManualNetwork:
    """Load only the supported schema and reject identity or shape mismatches."""
    try:
        document = json.loads(payload.decode("utf-8"))
        if set(document) != {"artifact_schema", "model", "model_fingerprint"}:
            raise ArtifactError("unexpected artifact fields")
        if document["artifact_schema"] != "tempsynth.network-artifact.v1":
            raise ArtifactError("unsupported artifact schema")
        spec = document["model"]
        if set(spec) != {"schema", "name", "input_size", "layers"}:
            raise ArtifactError("unexpected model fields")
        if spec["schema"] != "tempsynth.manual-network.v1":
            raise ArtifactError("unsupported model schema")
        layers = []
        for item in spec["layers"]:
            kind = item.get("kind", "dense")
            if kind == "sparse":
                if set(item) != {"kind", "input_size", "connections", "biases", "activation"}:
                    raise ArtifactError("unexpected sparse-layer fields")
                layers.append(
                    SparseLayer(
                        input_size=int(item["input_size"]),
                        connections=tuple(
                            tuple((int(index), float(weight)) for index, weight in row)
                            for row in item["connections"]
                        ),
                        biases=tuple(float(v) for v in item["biases"]),
                        activation=item["activation"],
                    )
                )
            elif kind == "dense":
                if set(item) != {"weights", "biases", "activation"}:
                    raise ArtifactError("unexpected dense-layer fields")
                layers.append(
                    Layer(
                        weights=tuple(tuple(float(v) for v in row) for row in item["weights"]),
                        biases=tuple(float(v) for v in item["biases"]),
                        activation=item["activation"],
                    )
                )
            else:
                raise ArtifactError(f"unsupported layer kind: {kind}")
        model = ManualNetwork(
            input_size=int(spec["input_size"]),
            layers=tuple(layers),
            name=str(spec["name"]),
        )
        if model.fingerprint != document["model_fingerprint"]:
            raise ArtifactError("model fingerprint mismatch")
        return model
    except ArtifactError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise ArtifactError(f"invalid model artifact: {exc}") from exc
