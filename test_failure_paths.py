#!/usr/bin/env python3
"""Failure-path tests (K2 §2.2): DSN-free, no network, nothing sent.

Every misconfiguration must fail loudly instead of degrading to
"ran fine, sent nothing", and the DSN (or its public key) must never
appear in stdout, stderr, error messages, or logs. A raising transport
must not lose the agent run: it completes and the local trace is written.
Requires sentry-sdk for the transport/CLI-malformed cases; without it
those report SKIP (the SDK-missing cases still run).
"""
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import agent

HERE = Path(__file__).resolve().parent
SECRET = "supersecretkey123456"
DUMMY_DSN = f"https://{SECRET}@o0.ingest.sentry.io/0"
MALFORMED = [
    "not-a-dsn",
    f"https://{SECRET}@o0.ingest.sentry.io:notaport/0",
    f"ftp://{SECRET}@host/1",
    f"https://{SECRET}@o0.ingest.sentry.io/abc",
]


class _Skip(Exception):
    pass


def _run_cli(env_extra, out_dir, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k != "SENTRY_DSN"}
    env.update(env_extra)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(HERE / "agent.py"), "--mode", "v2",
         "--out-dir", str(out_dir)],
        capture_output=True, text=True, env=env, timeout=60)


def _assert_no_echo(text, *needles):
    for needle in needles:
        assert needle not in text, f"leaked {needle!r} in output/logs"


def test_cli_malformed_dsn_fails_loudly_no_echo_no_trace():
    if agent.sentry_sdk is None:
        raise _Skip("cli-malformed: sentry-sdk not installed")
    for bad in MALFORMED:
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_cli({"SENTRY_DSN": bad}, tmp)
            assert proc.returncode == 2, (bad, proc.returncode, proc.stdout)
            assert "malformed" in proc.stderr, proc.stderr
            _assert_no_echo(proc.stdout + proc.stderr, bad, SECRET)
            assert not (Path(tmp) / "trace-v2.json").exists(), \
                "no trace may be written when Sentry config is refused"


def test_cli_empty_or_whitespace_dsn_fails_loudly():
    # Set-but-empty is an operator error, not local-only mode. This must
    # hold with or without the SDK installed.
    for empty in ("", "   "):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_cli({"SENTRY_DSN": empty}, tmp)
            assert proc.returncode == 2, (repr(empty), proc.returncode,
                                          proc.stdout, proc.stderr)
            assert "empty" in proc.stderr, proc.stderr
            assert not (Path(tmp) / "trace-v2.json").exists()


def test_cli_sdk_missing_with_dsn_fails_loudly_no_echo():
    # Shadow sentry_sdk with a module that raises ImportError, simulating
    # an environment where the SDK is not installed.
    with tempfile.TemporaryDirectory() as stub, \
            tempfile.TemporaryDirectory() as tmp:
        Path(stub, "sentry_sdk.py").write_text(
            "raise ImportError('blocked for test')\n", encoding="utf-8")
        proc = _run_cli({"SENTRY_DSN": DUMMY_DSN}, tmp,
                        extra_env={"PYTHONPATH": stub})
        assert proc.returncode == 2, (proc.returncode, proc.stdout,
                                      proc.stderr)
        assert "sentry-sdk is not installed" in proc.stderr, proc.stderr
        _assert_no_echo(proc.stdout + proc.stderr, DUMMY_DSN, SECRET)
        assert not (Path(tmp) / "trace-v2.json").exists()


def test_cli_unset_dsn_is_local_only_and_succeeds():
    with tempfile.TemporaryDirectory() as tmp:
        proc = _run_cli({}, tmp)
        assert proc.returncode == 0, (proc.returncode, proc.stderr)
        assert "no SENTRY_DSN set" in proc.stdout, proc.stdout
        written = json.loads((Path(tmp) / "trace-v2.json")
                             .read_text(encoding="utf-8"))
        assert written["summary"]["span_count"] == len(written["spans"]) > 0


def test_init_sentry_sdk_missing_and_empty_precedence():
    saved_sdk, saved_ai = agent.sentry_sdk, agent.sentry_ai
    agent.sentry_sdk = agent.sentry_ai = None
    try:
        try:
            agent.init_sentry(DUMMY_DSN)
            raise AssertionError("SDK-missing DSN did not fail")
        except RuntimeError as exc:
            assert "sentry-sdk is not installed" in str(exc), exc
            _assert_no_echo(str(exc), DUMMY_DSN, SECRET)
        # Empty is reported as empty even when the SDK is also missing.
        try:
            agent.init_sentry("  ")
            raise AssertionError("empty DSN did not fail")
        except ValueError as exc:
            assert "empty" in str(exc), exc
        # Asking the tracer to send without an SDK is never a silent no-op.
        try:
            agent.Tracer(send_to_sentry=True)
            raise AssertionError("Tracer silently downgraded to local-only")
        except RuntimeError as exc:
            assert "silent no-op" in str(exc), exc
    finally:
        agent.sentry_sdk, agent.sentry_ai = saved_sdk, saved_ai


def test_malformed_dsn_secret_never_in_error_or_logs():
    if agent.sentry_sdk is None:
        raise _Skip("malformed-logs: sentry-sdk not installed")
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture()
    agent.logger.addHandler(handler)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        for bad in MALFORMED:
            try:
                agent.init_sentry(bad)
                raise AssertionError(f"malformed DSN accepted: {bad!r}")
            except ValueError as exc:
                assert "malformed" in str(exc), exc
                _assert_no_echo(str(exc), bad, SECRET)
    finally:
        agent.logger.removeHandler(handler)
        root.removeHandler(handler)
    _assert_no_echo("\n".join(records), SECRET)


def test_raising_transport_capture_and_flush_agent_completes():
    if agent.sentry_sdk is None:
        raise _Skip("raising-transport: sentry-sdk not installed")

    class RaisingTransport(agent.sentry_sdk.transport.Transport):
        def capture_envelope(self, envelope):
            raise RuntimeError("transport boom")

        def flush(self, timeout, callback=None):
            raise RuntimeError("flush boom")

    agent.init_sentry(DUMMY_DSN, transport=RaisingTransport())
    agent.sentry_ai.set_conversation_id("csv-agent-v2-failurepath")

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
            # Flush raising must be logged, not crash the completed run.
            agent.sentry_sdk.flush(timeout=5)
            written = json.loads(trace_path.read_text(encoding="utf-8"))
    finally:
        agent.logger.removeHandler(handler)

    s = written["summary"]
    assert s["input_rows"] == s["clean_rows"] + s["rejected_rows"] == 2022
    assert s["span_count"] == len(written["spans"]) == 22
    assert any("transport failed" in m for m in records), records
    _assert_no_echo("\n".join(records), DUMMY_DSN, SECRET)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = skipped = 0
    for test in tests:
        try:
            test()
        except _Skip as exc:
            skipped += 1
            print(f"SKIP {test.__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {test.__name__}")
    print(f"{passed}/{len(tests)} tests passed"
          + (f", {skipped} skipped" if skipped else ""))
