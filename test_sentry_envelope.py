#!/usr/bin/env python3
"""Mock-transport envelope tests: exercise the real Sentry send path offline.

A capturing in-memory transport stands in for the network; no envelope here
is real Sentry evidence and none may be presented as such. Requires
sentry-sdk (requirements.txt); without it these tests report SKIP so the
zero-dependency local mode stays testable via test_agent.py.
"""
import json
import logging
import re
import tempfile
from pathlib import Path

import agent

DUMMY_DSN = "https://abcdef0123456789abcdef01234567@o0.ingest.sentry.io/0"
CONVERSATION_ID = "csv-agent-v2-mocktest"


def _require_sdk():
    if agent.sentry_sdk is None:
        raise RuntimeError("sentry-sdk not installed")


class CapturingTransport(agent.sentry_sdk.transport.Transport
                         if agent.sentry_sdk else object):
    def __init__(self):
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)


def _spans_from_envelopes(envelopes):
    raw = b""
    spans = []
    for envelope in envelopes:
        for item in envelope.items:
            payload = item.payload.get_bytes()
            raw += payload
            if item.type == "span":
                spans.extend(json.loads(payload)["items"])
    return spans, raw


def _attrs(span):
    return {k: v["value"] for k, v in span["attributes"].items()}


def test_mock_transport_envelope():
    _require_sdk()
    transport = CapturingTransport()
    agent.init_sentry(DUMMY_DSN, transport=transport)
    agent.sentry_ai.set_conversation_id(CONVERSATION_ID)
    result = agent.run_agent("v2", send_to_sentry=True)
    agent.sentry_sdk.flush(timeout=5)

    assert transport.envelopes, "no envelope captured"
    spans, raw = _spans_from_envelopes(transport.envelopes)
    assert spans, "envelope carried no spans"
    assert len(spans) == result["summary"]["span_count"], (
        len(spans), result["summary"]["span_count"])

    ops = {_attrs(s).get("sentry.op") for s in spans}
    assert {"gen_ai.invoke_agent", "gen_ai.chat",
            "gen_ai.execute_tool"} <= ops, ops

    # Late-set attributes (set after span start, copied in Tracer's finally)
    # must survive onto the wire: per-chat token usage and root totals.
    chat = [s for s in spans if _attrs(s).get("sentry.op") == "gen_ai.chat"]
    assert chat
    for span in chat:
        attrs = _attrs(span)
        assert isinstance(attrs["gen_ai.usage.input_tokens"], int), attrs
        assert isinstance(attrs["gen_ai.usage.output_tokens"], int), attrs
        assert attrs["gen_ai.usage.input_tokens"] > 0
    assert sum(_attrs(s)["gen_ai.usage.input_tokens"] for s in chat) == \
        result["summary"]["input_tokens_est"]
    assert sum(_attrs(s)["gen_ai.usage.output_tokens"] for s in chat) == \
        result["summary"]["output_tokens_est"]
    root = [s for s in spans
            if _attrs(s).get("sentry.op") == "gen_ai.invoke_agent"]
    assert len(root) == 1
    root_attrs = _attrs(root[0])
    assert root_attrs["gen_ai.usage.input_tokens"] == \
        result["summary"]["input_tokens_est"]
    assert root_attrs["gen_ai.usage.output_tokens"] == \
        result["summary"]["output_tokens_est"]
    assert root_attrs["csv_agent.tool_calls"] == \
        result["summary"]["tool_calls"]

    # Conversation ID lands as gen_ai.conversation.id on every GenAI span.
    for span in spans:
        assert _attrs(span)["gen_ai.conversation.id"] == CONVERSATION_ID

    # Tool results are shape-only summaries, never raw rows.
    tools = [s for s in spans
             if _attrs(s).get("sentry.op") == "gen_ai.execute_tool"]
    assert tools and all("gen_ai.tool.call.result" in _attrs(s)
                         for s in tools)

    # No leakage anywhere in the envelope bytes.
    text = raw.decode("utf-8", "replace")
    assert DUMMY_DSN not in text
    assert "abcdef0123456789abcdef01234567" not in text  # DSN public key
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), "email in envelope"
    assert "example.com" not in text
    assert str(Path.home()) not in text
    assert "/home/" not in text


def test_malformed_dsn_fails_loudly():
    _require_sdk()
    for bad in ("not-a-dsn", "https://@@@", "", "   "):
        try:
            agent.init_sentry(bad, transport=CapturingTransport())
        except ValueError as exc:
            assert "SENTRY_DSN" in str(exc), exc
            if bad.strip():
                assert bad not in str(exc), "error must not echo the DSN"
        else:
            raise AssertionError(f"malformed DSN {bad!r} did not fail")


def test_raising_transport_still_writes_local_trace():
    _require_sdk()

    class RaisingTransport(CapturingTransport):
        def capture_envelope(self, envelope):
            raise RuntimeError("transport boom")

    agent.init_sentry(DUMMY_DSN, transport=RaisingTransport())
    agent.sentry_ai.set_conversation_id(CONVERSATION_ID)

    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture()
    agent.logger.addHandler(handler)
    try:
        result = agent.run_agent("v2", send_to_sentry=True)
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace-v2.json"
            trace_path.write_text(json.dumps(result, indent=2),
                                  encoding="utf-8")
            agent.sentry_sdk.flush(timeout=5)
            written = json.loads(trace_path.read_text(encoding="utf-8"))
    finally:
        agent.logger.removeHandler(handler)

    assert written["summary"]["span_count"] == len(written["spans"]) > 0
    assert any("transport failed" in message for message in records), records


if __name__ == "__main__":
    if agent.sentry_sdk is None:
        print("SKIP test_sentry_envelope: sentry-sdk not installed "
              "(pip install -r requirements.txt)")
        raise SystemExit(0)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)}/{len(tests)} tests passed")
