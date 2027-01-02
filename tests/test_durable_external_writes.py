import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_WS_ROOT = Path(__file__).resolve().parents[2]
for _cand in (
    Path(os.environ["FILEVISOR_SRC_DIR"]) if os.environ.get("FILEVISOR_SRC_DIR") else None,
    ROOT / "FileVisor" / "src",
    _WS_ROOT / "FileVisor-main" / "src",
    _WS_ROOT / "FileVisor" / "src",
):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from filevisor.contracts import ResourceBudget
from filevisor.runtime import FileVisorRuntime
from filevisor.writable import LocalFileCASAddressSpace

from tempsynth.external import (
    SourceAddress,
    WriteCapability,
    source_address_from_descriptor,
    value_digest,
)
from tempsynth.writes import DurableWriteError, write_external_durable


class IdempotentCASStore:
    def __init__(self, locator, payload, revision):
        self.locator = locator
        self.payload = payload
        self.revision = revision
        self.operations = {}
        self.apply_count = 0

    def write(self, locator, payload, *, expected_revision, idempotency_key):
        if locator != self.locator:
            raise RuntimeError("unknown address")
        payload_digest = hashlib.sha256(payload).hexdigest()
        existing = self.operations.get(idempotency_key)
        if existing is not None:
            if existing[:2] != (expected_revision, payload_digest):
                raise RuntimeError("idempotency key reused for a different effect")
            return existing[2]
        if expected_revision != self.revision:
            raise RuntimeError("compare-and-swap revision conflict")
        new_revision = value_digest({
            "previous_revision": self.revision,
            "payload_sha256": payload_digest,
        })
        self.payload = payload
        self.revision = new_revision
        self.operations[idempotency_key] = (
            expected_revision, payload_digest, new_revision,
        )
        self.apply_count += 1
        return new_revision


class FailOnceLedger:
    def __init__(self, ledger, method):
        self.ledger = ledger
        self.method = method
        self.failed = False

    def __getattr__(self, name):
        return getattr(self.ledger, name)

    def commit(self, *args, **kwargs):
        if self.method == "commit" and not self.failed:
            self.failed = True
            raise RuntimeError("simulated process loss before journal commit")
        return self.ledger.commit(*args, **kwargs)

    def publish(self, *args, **kwargs):
        if self.method == "publish" and not self.failed:
            self.failed = True
            raise RuntimeError("simulated process loss before publish acknowledgement")
        return self.ledger.publish(*args, **kwargs)


class DurableExternalWriteTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.runtime = FileVisorRuntime(Path(self.tempdir.name))
        self.address = SourceAddress(
            "fixture://external/state", "revision-0",
            "application/json", "strong", 1024,
        )
        self.capability = WriteCapability(
            "test-write-capability", self.address.fingerprint,
            ("write",), max_bytes=256,
        )
        self.store = IdempotentCASStore(
            self.address.locator, b'{"counter":0}', self.address.revision,
        )

    def tearDown(self):
        self.runtime.close()
        self.tempdir.cleanup()

    def _write(self, ledger, logical_time=1):
        return write_external_durable(
            self.store, self.address, b'{"counter":1}',
            self.capability, ledger,
            namespace="test.external.state",
            idempotency_key="increment-once",
            logical_time=logical_time,
        )

    def test_crash_after_external_effect_before_commit_recovers_without_duplicate(self):
        with self.assertRaises(DurableWriteError):
            self._write(FailOnceLedger(self.runtime.operations, "commit"), 1)
        self.assertEqual(self.store.apply_count, 1)

        receipt = self._write(self.runtime.operations, 4)
        state = self.runtime.operations.get_state(receipt.idempotency_key)
        self.assertEqual(state.status, "published")
        self.assertEqual(self.store.apply_count, 1)
        self.assertEqual(self.store.payload, b'{"counter":1}')

    def test_crash_after_commit_before_publish_replays_idempotently(self):
        with self.assertRaises(DurableWriteError):
            self._write(FailOnceLedger(self.runtime.operations, "publish"), 1)
        self.assertEqual(self.store.apply_count, 1)

        receipt = self._write(self.runtime.operations, 4)
        state = self.runtime.operations.get_state(receipt.idempotency_key)
        self.assertEqual(state.status, "published")
        self.assertEqual(self.store.apply_count, 1)
        self.assertEqual(receipt.new_revision, self.store.revision)

    def test_published_replay_returns_receipt_without_repeating_write(self):
        first = self._write(self.runtime.operations, 1)
        second = self._write(self.runtime.operations, 5)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(self.store.apply_count, 1)

    def test_filevisor_local_cas_sink_composes_with_temp_durable_writer(self):
        writable_root = Path(self.tempdir.name) / "writable-root"
        writable_root.mkdir()
        (writable_root / "state.json").write_bytes(b'{"counter":0}')
        writable = LocalFileCASAddressSpace(
            writable_root,
            budget=ResourceBudget(
                max_bytes=256, max_total_bytes=4096,
                max_requests=32, max_memory_bytes=256,
                timeout_seconds=10,
            ),
        )
        descriptor = writable.describe("state.json")
        address = source_address_from_descriptor(descriptor.locator, descriptor)
        capability = WriteCapability(
            "filevisor-local-write", address.fingerprint,
            ("write",), max_bytes=256,
        )
        payload = b'{"counter":1}'
        receipt = write_external_durable(
            writable, address, payload, capability, self.runtime.operations,
            namespace="test.filevisor.local.cas",
            idempotency_key="state-increment",
            logical_time=1,
        )
        self.assertEqual(receipt.new_revision, writable.describe("state.json").revision_id)
        self.assertEqual(writable.read(receipt.locator), payload)
        bytes_after_write = writable.bytes_transferred
        replay = write_external_durable(
            writable, address, payload, capability, self.runtime.operations,
            namespace="test.filevisor.local.cas",
            idempotency_key="state-increment",
            logical_time=5,
        )
        self.assertEqual(replay.to_dict(), receipt.to_dict())
        self.assertEqual(writable.bytes_transferred, bytes_after_write)
        self.assertEqual(
            self.runtime.operations.get_state(receipt.idempotency_key).status,
            "published",
        )

    def test_write_operation_is_bound_to_capability_and_source_revision(self):
        wrong_address = SourceAddress(
            "fixture://external/other", "revision-0",
            "application/json", "strong", 1024,
        )
        with self.assertRaises(DurableWriteError):
            write_external_durable(
                self.store, wrong_address, b'{"counter":1}',
                self.capability, self.runtime.operations,
                namespace="test.external.state",
                idempotency_key="wrong-source",
                logical_time=1,
            )


if __name__ == "__main__":
    unittest.main()
