"""Versioned, provenance-bound multimodal observation packets.

Packets contain typed, deterministic features rather than raw media. Raw payloads
remain external and are referenced by SHA-256. Floating-point encoder outputs
must be quantized at the adapter boundary before entering a packet.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
import re
from typing import TypeAlias

SCHEMA = "tempsynth.multimodal-observation.v1"
EVIDENCE_STATES = frozenset({"raw", "observed", "derived", "candidate", "verified", "unknown"})
TRAINABLE_TARGET_STATES = frozenset({"observed", "verified"})
MODALITIES = frozenset({"text", "image", "audio", "video", "structure", "action"})
_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,96}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
Scalar: TypeAlias = int | str | bool


def _validate_name(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"{field_name} must be a short stable identifier")


def _validate_evidence(value: str) -> None:
    if value not in EVIDENCE_STATES:
        raise ValueError(f"unsupported evidence status: {value}")


def quantize_q16_16(value: float | int) -> int:
    """Quantize a finite scalar to signed Q16.16 using decimal half-even rounding."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Q16.16 input must be a numeric scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Q16.16 input must be finite")
    scaled = Decimal(str(value)) * Decimal(65536)
    result = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
    if not -(2**31) <= result < 2**31:
        raise ValueError("Q16.16 result exceeds signed 32-bit range")
    return result


@dataclass(frozen=True, order=True)
class Feature:
    name: str
    value: Scalar
    unit: str = "unitless"
    evidence_status: str = "observed"
    quantization: str | None = None
    uncertainty_ppm: int | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name, "feature name")
        _validate_name(self.unit, "feature unit")
        if type(self.value) not in (int, str, bool):
            raise ValueError("feature values must be integer, string or boolean; quantize floats first")
        _validate_evidence(self.evidence_status)
        if self.quantization is not None:
            _validate_name(self.quantization, "quantization")
        if self.uncertainty_ppm is not None:
            if type(self.uncertainty_ppm) is not int or not 0 <= self.uncertainty_ppm <= 1_000_000:
                raise ValueError("uncertainty_ppm must be an integer in [0, 1000000]")


@dataclass(frozen=True, order=True)
class Relation:
    source: str
    relation: str
    target: str
    evidence_status: str = "derived"

    def __post_init__(self) -> None:
        _validate_name(self.source, "relation source")
        _validate_name(self.relation, "relation type")
        _validate_name(self.target, "relation target")
        _validate_evidence(self.evidence_status)


@dataclass(frozen=True)
class ModalityPacket:
    packet_id: str
    modality: str
    source_sha256: str
    sequence_index: int
    features: tuple[Feature, ...]
    relations: tuple[Relation, ...] = ()
    evidence_status: str = "observed"
    timestamp_utc: str | None = None
    uncertainty_ppm: int | None = None
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError("unsupported modality packet schema")
        _validate_name(self.packet_id, "packet_id")
        if self.modality not in MODALITIES:
            raise ValueError(f"unsupported modality: {self.modality}")
        if not isinstance(self.source_sha256, str) or not _SHA256.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if type(self.sequence_index) is not int or self.sequence_index < 0:
            raise ValueError("sequence_index must be a non-negative integer")
        _validate_evidence(self.evidence_status)
        if self.timestamp_utc is not None:
            if not isinstance(self.timestamp_utc, str) or not self.timestamp_utc or "\n" in self.timestamp_utc:
                raise ValueError("timestamp_utc must be a non-empty single-line string")
        if self.uncertainty_ppm is not None:
            if type(self.uncertainty_ppm) is not int or not 0 <= self.uncertainty_ppm <= 1_000_000:
                raise ValueError("uncertainty_ppm must be an integer in [0, 1000000]")
        features = tuple(sorted(self.features, key=lambda item: item.name))
        if not features:
            raise ValueError("a modality packet must contain at least one feature")
        feature_names = [item.name for item in features]
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("feature names must be unique within a packet")
        relations = tuple(sorted(self.relations))
        if len(set(relations)) != len(relations):
            raise ValueError("duplicate relations are not allowed")
        names = set(feature_names)
        unknown = {
            endpoint
            for relation in relations
            for endpoint in (relation.source, relation.target)
            if endpoint not in names
        }
        if unknown:
            raise ValueError(f"relations reference unknown features: {sorted(unknown)}")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "relations", relations)

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "packet_id": self.packet_id,
            "modality": self.modality,
            "source_sha256": self.source_sha256,
            "sequence_index": self.sequence_index,
            "timestamp_utc": self.timestamp_utc,
            "evidence_status": self.evidence_status,
            "uncertainty_ppm": self.uncertainty_ppm,
            "features": [
                {
                    "name": item.name,
                    "value": item.value,
                    "unit": item.unit,
                    "evidence_status": item.evidence_status,
                    "quantization": item.quantization,
                    "uncertainty_ppm": item.uncertainty_ppm,
                }
                for item in self.features
            ],
            "relations": [
                {
                    "source": item.source,
                    "relation": item.relation,
                    "target": item.target,
                    "evidence_status": item.evidence_status,
                }
                for item in self.relations
            ],
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    def to_model_bytes(self) -> bytes:
        """Serialize predictive content while excluding identity/provenance-only fields.

        Packet ID, raw-source digest and wall-clock timestamp remain in the canonical
        packet fingerprint/receipt, but are not exposed as predictive tokens. This
        prevents models from memorizing source identifiers instead of modality features.
        """
        lines = [
            f"PACKET_SCHEMA={self.schema}",
            f"MODALITY={self.modality.upper()}",
            f"SEQUENCE_INDEX={self.sequence_index}",
            f"EVIDENCE_STATUS={self.evidence_status.upper()}",
        ]
        if self.uncertainty_ppm is not None:
            lines.append(f"PACKET_UNCERTAINTY_PPM={self.uncertainty_ppm}")
        for item in self.features:
            value = json.dumps(item.value, ensure_ascii=False, separators=(",", ":"))
            quantization = item.quantization or "none"
            uncertainty = "none" if item.uncertainty_ppm is None else str(item.uncertainty_ppm)
            lines.append("\\t".join((
                "FEATURE", item.name, value, item.unit,
                item.evidence_status.upper(), quantization, uncertainty,
            )))
        for item in self.relations:
            lines.append("\\t".join((
                "RELATION", item.source, item.relation, item.target,
                item.evidence_status.upper(),
            )))
        lines.append("END_PACKET")
        return ("\\n".join(lines) + "\\n").encode("utf-8")

    def to_token_bytes(self) -> bytes:
        """Serialize a stable, typed text stream suitable for byte sequence models."""
        lines = [
            f"PACKET_SCHEMA={self.schema}",
            f"PACKET_ID={self.packet_id}",
            f"MODALITY={self.modality.upper()}",
            f"SOURCE_SHA256={self.source_sha256}",
            f"SEQUENCE_INDEX={self.sequence_index}",
            f"EVIDENCE_STATUS={self.evidence_status.upper()}",
        ]
        if self.timestamp_utc is not None:
            lines.append(f"TIMESTAMP_UTC={json.dumps(self.timestamp_utc, ensure_ascii=False)}")
        if self.uncertainty_ppm is not None:
            lines.append(f"PACKET_UNCERTAINTY_PPM={self.uncertainty_ppm}")
        for item in self.features:
            value = json.dumps(item.value, ensure_ascii=False, separators=(",", ":"))
            quantization = item.quantization or "none"
            uncertainty = "none" if item.uncertainty_ppm is None else str(item.uncertainty_ppm)
            lines.append("\t".join((
                "FEATURE", item.name, value, item.unit,
                item.evidence_status.upper(), quantization, uncertainty,
            )))
        for item in self.relations:
            lines.append("\t".join((
                "RELATION", item.source, item.relation, item.target,
                item.evidence_status.upper(),
            )))
        lines.append("END_PACKET")
        return ("\n".join(lines) + "\n").encode("utf-8")

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json_bytes()).hexdigest()


@dataclass(frozen=True)
class TrainingExample:
    example_id: str
    task: str
    input_packet: ModalityPacket
    target_text: str
    target_source_sha256: str
    target_evidence_status: str = "verified"

    def __post_init__(self) -> None:
        _validate_name(self.example_id, "example_id")
        _validate_name(self.task, "task")
        if not isinstance(self.target_text, str) or not self.target_text:
            raise ValueError("target_text must be a non-empty string")
        if not isinstance(self.target_source_sha256, str) or not _SHA256.fullmatch(self.target_source_sha256):
            raise ValueError("target_source_sha256 must be a lowercase SHA-256 digest")
        _validate_evidence(self.target_evidence_status)

    @property
    def is_trainable(self) -> bool:
        return self.target_evidence_status in TRAINABLE_TARGET_STATES

    def to_training_bytes(self) -> bytes:
        """Place an observed/verified target after an explicit boundary."""
        if not self.is_trainable:
            raise ValueError("candidate or unknown targets cannot enter a training stream")
        task = f"TASK={self.task}\n".encode("utf-8")
        target = json.dumps(self.target_text, ensure_ascii=False, separators=(",", ":"))
        return task + self.input_packet.to_token_bytes() + (
            "TARGET_JSON=" + target + "\nEND_EXAMPLE\n"
        ).encode("utf-8")

    def to_manifest(self) -> dict:
        target_digest = hashlib.sha256(self.target_text.encode("utf-8")).hexdigest()
        return {
            "example_id": self.example_id,
            "task": self.task,
            "input_packet_fingerprint": self.input_packet.fingerprint,
            "input_modality": self.input_packet.modality,
            "target_sha256": target_digest,
            "target_source_sha256": self.target_source_sha256,
            "target_evidence_status": self.target_evidence_status,
        }
