import hashlib
import unittest

from tempsynth.external import (
    ExternalIOError, InterpreterRegistry, InterpreterSpec, SourceAddress, SourceRef,
    SourceSnapshot, WriteCapability, interpret, register_core_interpreters,
    snapshot_from_range_observation, source_address_from_descriptor,
    value_digest, write_external,
)


class _Descriptor:
    source_id = "source-1"
    revision_id = "revision-1"
    media_type = "application/octet-stream"
    revision_strength = "strong"
    size = 100


class _RangeObservation:
    def __init__(self, data, start=0, total_length=None):
        self.data = data
        self.start = start
        self.end = start + len(data) - 1
        self.total_length = total_length if total_length is not None else len(data)
        self.content_digest = hashlib.sha256(data).hexdigest()


class _CASStore:
    def __init__(self):
        self.revision = "r1"
        self.payload = b"old"
        self.operations = {}

    def write(self, locator, payload, *, expected_revision, idempotency_key):
        digest = hashlib.sha256(payload).hexdigest()
        existing = self.operations.get(idempotency_key)
        if existing is not None:
            if existing[:2] != (expected_revision, digest):
                raise RuntimeError("idempotency key reused with different write")
            return existing[2]
        if expected_revision != self.revision:
            raise RuntimeError("revision conflict")
        self.payload = payload
        self.revision = "r2"
        self.operations[idempotency_key] = (expected_revision, digest, self.revision)
        return self.revision


class ExternalInterpreterTests(unittest.TestCase):
    def snapshot(self, payload=b'{"answer":42}'):
        return SourceSnapshot(SourceRef(
            "fixture://external/object", "fixture-revision-1",
            hashlib.sha256(payload).hexdigest(), len(payload), "application/json",
        ), payload)

    def test_source_address_is_available_before_content_acquisition(self):
        address = source_address_from_descriptor(
            "https://example.org/data", _Descriptor(),
        )
        self.assertEqual(address.revision, "revision-1")
        self.assertEqual(address.object_size, 100)
        self.assertEqual(address.revision_strength, "strong")
        self.assertEqual(len(address.fingerprint), 64)

    def test_address_identity_does_not_change_when_size_metadata_is_enriched(self):
        unknown_size = SourceAddress(
            "https://example.org/data", "revision-1",
            "application/octet-stream", "unknown", None,
        )
        known_size = SourceAddress(
            "https://example.org/data", "revision-1",
            "application/octet-stream", "unknown", 100,
        )
        self.assertEqual(unknown_size.fingerprint, known_size.fingerprint)

    def test_source_ref_address_fingerprint_matches_pre_read_address(self):
        address = source_address_from_descriptor(
            "https://example.org/data", _Descriptor(),
        )
        payload = b"abc"
        source = SourceRef(
            address.locator, address.revision,
            hashlib.sha256(payload).hexdigest(), len(payload),
            address.media_type, scope="bytes:0-2/100",
            revision_strength=address.revision_strength,
            source_size=address.object_size,
        )
        self.assertEqual(source.address_fingerprint, address.fingerprint)

    def test_source_size_must_cover_observed_byte_length(self):
        payload = b"abc"
        with self.assertRaises(ExternalIOError):
            SourceRef(
                "https://example.org/data", "r1",
                hashlib.sha256(payload).hexdigest(), len(payload),
                "application/octet-stream", source_size=2,
            )

    def test_verified_range_adapter_preserves_scope_and_digest(self):
        payload = b"abc"
        snapshot = snapshot_from_range_observation(
            "https://example.org/data", "revision-7", "application/octet-stream",
            _RangeObservation(payload, start=10, total_length=100),
        )
        self.assertEqual(snapshot.payload, payload)
        self.assertEqual(snapshot.reference.scope, "bytes:10-12/100")
        self.assertEqual(snapshot.reference.sha256, hashlib.sha256(payload).hexdigest())

    def test_verified_range_adapter_rejects_digest_mismatch(self):
        observation = _RangeObservation(b"abc")
        observation.content_digest = "0" * 64
        with self.assertRaises(ExternalIOError):
            snapshot_from_range_observation(
                "https://example.org/data", "revision-7",
                "application/octet-stream", observation,
            )

    def test_content_identity_is_stable_when_unversioned_source_is_reobserved(self):
        payload = b'{"answer":42}'
        first = SourceRef(
            "https://example.org/data", "session-a",
            hashlib.sha256(payload).hexdigest(), len(payload),
            "application/json", revision_strength="unknown",
        )
        second = SourceRef(
            "https://example.org/data", "session-b",
            hashlib.sha256(payload).hexdigest(), len(payload),
            "application/json", revision_strength="unknown",
        )
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.content_fingerprint, second.content_fingerprint)

    def test_revision_strength_is_validated_and_bound_to_source_identity(self):
        payload = b"abc"
        common = (
            "https://example.org/data", "revision-1",
            hashlib.sha256(payload).hexdigest(), len(payload),
            "application/octet-stream",
        )
        strong = SourceRef(*common, revision_strength="strong")
        weak = SourceRef(*common, revision_strength="weak")
        self.assertNotEqual(strong.fingerprint, weak.fingerprint)
        self.assertEqual(strong.content_fingerprint, weak.content_fingerprint)
        with self.assertRaises(ExternalIOError):
            SourceRef(*common, revision_strength="maybe")

    def test_range_adapter_requires_observation_digest(self):
        observation = _RangeObservation(b"abc")
        observation.content_digest = None
        with self.assertRaises(ExternalIOError):
            snapshot_from_range_observation(
                "https://example.org/data", "revision-7",
                "application/octet-stream", observation,
            )

    def test_range_adapter_preserves_revision_strength(self):
        payload = b"abc"
        snapshot = snapshot_from_range_observation(
            "https://example.org/data", "revision-7", "application/octet-stream",
            _RangeObservation(payload), revision_strength="strong",
        )
        self.assertEqual(snapshot.reference.revision_strength, "strong")

    def test_source_scope_is_part_of_source_identity(self):
        full = self.snapshot().reference
        partial = SourceRef(
            full.locator, full.revision, full.sha256, full.byte_length,
            full.media_type, scope="bytes:0-10/100",
        )
        self.assertNotEqual(full.fingerprint, partial.fingerprint)

    def test_source_reference_does_not_contain_source_body(self):
        snapshot = self.snapshot()
        self.assertNotIn("answer", repr(snapshot.reference))
        self.assertEqual(snapshot.reference.sha256, hashlib.sha256(snapshot.payload).hexdigest())

    def test_typed_interpreter_chain_is_reproducible_and_source_bound(self):
        registry = InterpreterRegistry()
        register_core_interpreters(registry)
        first = interpret(self.snapshot(), (
            ("utf8.decode.strict", {}),
            ("json.parse.strict", {}),
        ), registry)
        second = interpret(self.snapshot(), (
            ("utf8.decode.strict", {}),
            ("json.parse.strict", {}),
        ), registry)
        self.assertEqual(first.value, {"answer": 42})
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.receipts), 2)
        self.assertEqual(first.receipts[0].source_fingerprint, self.snapshot().reference.fingerprint)

    def test_chain_rejects_type_mismatch(self):
        registry = InterpreterRegistry()
        register_core_interpreters(registry)
        with self.assertRaises(ExternalIOError):
            interpret(self.snapshot(), (("json.parse.strict", {}),), registry)

    def test_chain_rejects_unknown_interpreter(self):
        with self.assertRaises(ExternalIOError):
            interpret(self.snapshot(), (("missing", {}),), InterpreterRegistry())

    def test_snapshot_rejects_digest_or_length_mismatch(self):
        with self.assertRaises(ExternalIOError):
            SourceSnapshot(SourceRef(
                "fixture://x", "r1", "0" * 64, 3, "application/octet-stream"
            ), b"bad")

    def test_write_requires_capability_and_returns_source_bound_receipt(self):
        store = _CASStore()
        address = SourceAddress(
            "fixture://object", "r1", "application/octet-stream", "strong", 100,
        )
        capability = WriteCapability(
            "cap-write-1", address.fingerprint, ("write",), max_bytes=16,
        )
        receipt = write_external(
            store, address, b"new", capability=capability, idempotency_key="op-1",
        )
        self.assertEqual(receipt.new_revision, "r2")
        self.assertEqual(receipt.payload_sha256, hashlib.sha256(b"new").hexdigest())
        self.assertEqual(receipt.source_address_fingerprint, address.fingerprint)
        self.assertEqual(receipt.capability_fingerprint, capability.fingerprint)
        self.assertEqual(receipt.idempotency_key, "op-1")
        replay = write_external(
            store, address, b"new", capability=capability, idempotency_key="op-1",
        )
        self.assertEqual(replay.to_dict(), receipt.to_dict())
        self.assertEqual(len(store.operations), 1)

    def test_write_rejects_wrong_source_operation_and_size(self):
        store = _CASStore()
        address = SourceAddress(
            "fixture://object", "r1", "application/octet-stream", "strong", 100,
        )
        capability = WriteCapability(
            "cap-write-1", address.fingerprint, ("write",), max_bytes=2,
        )
        with self.assertRaises(ExternalIOError):
            write_external(
                store, address, b"new", capability=capability, idempotency_key="op-1",
            )
        wrong_address = SourceAddress(
            "fixture://other", "r1", "application/octet-stream", "strong", 100,
        )
        with self.assertRaises(ExternalIOError):
            write_external(
                store, wrong_address, b"x", capability=capability, idempotency_key="op-2",
            )
        with self.assertRaises(ExternalIOError):
            write_external(
                store, address, b"x", capability=capability,
                idempotency_key="op-3", operation="delete",
            )

    def test_write_rejects_unknown_revision_strength(self):
        store = _CASStore()
        address = SourceAddress(
            "fixture://object", "session-1", "application/octet-stream", "unknown", 100,
        )
        capability = WriteCapability(
            "cap-write-1", address.fingerprint, ("write",), max_bytes=16,
        )
        with self.assertRaises(ExternalIOError):
            write_external(
                store, address, b"x", capability=capability, idempotency_key="op-1",
            )

    def test_interpreter_config_is_explicit(self):
        registry = InterpreterRegistry()
        register_core_interpreters(registry)
        with self.assertRaises(ExternalIOError):
            interpret(self.snapshot(), (("utf8.decode.strict", {"lossy": True}),), registry)


if __name__ == "__main__":
    unittest.main()
