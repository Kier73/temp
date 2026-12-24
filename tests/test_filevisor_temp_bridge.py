from __future__ import annotations

import hashlib
import itertools
import re
from types import SimpleNamespace

from filevisor.http_range import HTTPResponse, RemoteHTTPSource
from tempsynth.boolean_source import synthesize_boolean_source_adaptive


class DeterministicRangeTransport:
    """Mock HTTP wire that exercises FileVisor's real HEAD/Range parser."""

    def __init__(self, payload: bytes):
        self.payload = payload
        self.requests = []

    def request(self, method, url, headers, timeout, max_body_bytes):
        self.requests.append((method, dict(headers)))
        common = {
            "etag": '"fixture-strong-revision-1"',
            "content-type": "application/x-tbool1",
            "accept-ranges": "bytes",
        }
        if method == "HEAD":
            return HTTPResponse(
                200, {**common, "content-length": str(len(self.payload))}, b"",
            )
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"])
        assert match is not None
        start, end = map(int, match.groups())
        end = min(end, len(self.payload) - 1)
        body = self.payload[start:end + 1]
        return HTTPResponse(
            206,
            {
                **common,
                "content-length": str(len(body)),
                "content-range": f"bytes {start}-{end}/{len(self.payload)}",
            },
            body,
        )


def test_filevisor_remote_http_source_is_a_real_temp_adaptive_source():
    dimension = 2
    rows = []
    for x0, x1 in itertools.product((0, 1), repeat=dimension):
        output = (x0 & x1, (1 - x0) ^ x1)
        rows.append(output[0] | (output[1] << 1))
    payload = bytes((84, 66, 79, 79, 76, 49, 0, dimension)) + bytes(rows)
    transport = DeterministicRangeTransport(payload)

    def public_resolver(host, port, type):
        return [(None, None, None, None, ("93.184.216.34", port))]

    remote = RemoteHTTPSource(
        "https://example.test/transition.tbool",
        allowed_hosts={"example.test"},
        transport=transport,
        resolver=public_resolver,
    )
    envelope = synthesize_boolean_source_adaptive(
        remote,
        "fixture://filevisor/transition.tbool",
        grammar_ladder=(
            {"max_nodes": 3, "max_expressions": 128},
            {"max_nodes": 5, "max_expressions": 512},
        ),
    )

    assert envelope["source"]["revision_strength"] == "strong"
    assert envelope["source"]["revision"] == remote.describe().revision_id
    assert envelope["verification"]["all_domain_states_observed"]
    assert envelope["verification"]["heldout_passed"]
    assert envelope["search"]["grammar_ladder"][0]["outcome"] == "refuted"
    assert envelope["search"]["grammar_ladder"][1]["outcome"] == "identified"
    assert remote.range_read_count == 5  # one header plus four transition rows
    assert len(transport.requests) == 6  # one HEAD plus five bounded GETs
    assert all(item[0] == "GET" for item in transport.requests[1:])
    assert all("Range" in item[1] for item in transport.requests[1:])
    assert all(item[1].get("If-Match") == '"fixture-strong-revision-1"'
               for item in transport.requests[1:])
