#!/usr/bin/env python3
"""Offline tests: span-tree shape, reconciliation, v1/v2 equivalence."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import agent


def test_reconciliation_and_counts():
    for mode in ("v1", "v2"):
        s = agent.run_agent(mode)["summary"]
        assert s["input_rows"] == s["clean_rows"] + s["rejected_rows"], s
        assert s["clean_rows"] > 0 and s["rejected_rows"] > 0, s


def test_v1_v2_identical_output():
    v1 = agent.run_agent("v1")["summary"]
    v2 = agent.run_agent("v2")["summary"]
    assert v1["clean_csv_sha256"] == v2["clean_csv_sha256"]


def test_span_tree_shape():
    result = agent.run_agent("v2")
    spans = result["spans"]
    roots = [s for s in spans if s["parent_span_id"] is None]
    assert len(roots) == 1 and roots[0]["op"] == "gen_ai.invoke_agent"
    ops = {s["op"] for s in spans}
    assert {"gen_ai.invoke_agent", "gen_ai.chat", "gen_ai.execute_tool"} <= ops
    for span in spans:
        assert span["duration_ms"] >= 0
        assert span["status"] == "ok"
    chat = [s for s in spans if s["op"] == "gen_ai.chat"]
    assert all("gen_ai.usage.input_tokens" in s["attributes"] for s in chat)


def test_v2_wastes_less():
    v1 = agent.run_agent("v1")["summary"]
    v2 = agent.run_agent("v2")["summary"]
    assert v2["input_tokens_est"] < v1["input_tokens_est"]
    assert v2["tool_calls"] < v1["tool_calls"]


def test_tools():
    assert agent.detect_delimiter("a;b;c") == ";"
    assert agent.detect_delimiter("a,b,c") == ","
    try:
        agent.validate_schema(["order_id"])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass



def test_ollama_planner_reports_real_counts():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "qwen2.5:7b"
            out = json.dumps({"response": "Decision: clean.",
                              "prompt_eval_count": 123,
                              "eval_count": 7}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        reply, in_tok, out_tok = agent.planner_ollama(
            "Clean batch 0", f"http://127.0.0.1:{server.server_port}",
            "qwen2.5:7b")
        assert reply == "Decision: clean." and (in_tok, out_tok) == (123, 7)
    finally:
        server.shutdown()


def test_schema_drift_recovers_with_error_span():
    result = agent.run_agent("v2", scenario="schema-drift")
    s = result["summary"]
    assert s["error_spans"] == 1, s
    assert s["input_rows"] == s["clean_rows"] + s["rejected_rows"], s
    # Recovery must not change the output vs the normal v2 run.
    normal = agent.run_agent("v2")["summary"]
    assert s["clean_csv_sha256"] == normal["clean_csv_sha256"]
    errors = [sp for sp in result["spans"] if sp["status"] == "error"]
    assert errors[0]["name"] == "execute_tool validate_schema"
    assert errors[0]["attributes"]["error.type"] == "ValueError"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)}/{len(tests)} tests passed")
