#!/usr/bin/env python3
"""CSV-cleaning agent with Sentry Agent Tracing instrumentation.

Honest scope (also stated in the dev.to draft):
- Default planner is a deterministic local simulation, disclosed as such.
  `--planner ollama` swaps in a real open-weight model (default qwen2.5:7b
  via local Ollama) with Ollama-reported token counts.
  There is no LLM API call and no billed token usage. Token numbers are an
  ESTIMATE from the actual prompt text (ceil(chars/4)), so stuffing raw rows
  into the prompt really does cost more in the estimate, exactly as it would
  with a real model. Latency is measured with time.perf_counter(), no sleeps.
- Tool calls are real: delimiter detection, schema validation, batch
  cleaning, duplicate rejection and reconciliation on fictional data.
- Every span is recorded locally to trace-<mode>.json. If SENTRY_DSN is set
  in the environment, the same spans are also sent to Sentry via the real
  sentry-sdk (manual GenAI instrumentation). No DSN is hard-coded.

Two modes run the exact same task and must produce identical clean output:
- v1: naive loop. Every batch re-sends the whole file preview + all previous
  tool results to the planner, and re-runs detect_delimiter/validate_schema.
- v2: what the traces showed. Planner gets header + running summary only;
  delimiter/schema are detected once and cached.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import logging
import random
import statistics
import sys
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

AGENT_NAME = "CSV Cleanup Agent"
MODEL_NAME = "simulated-local-planner"
BATCH_SIZE = 250
ROWS = 2000

try:
    import sentry_sdk
    from sentry_sdk import ai as sentry_ai
except ImportError:  # local-only mode still works with zero dependencies
    sentry_sdk = None
    sentry_ai = None


# ---------------------------------------------------------------- tracing
logger = logging.getLogger(__name__)


# Must subclass the SDK Transport: make_transport() silently discards a
# duck-typed transport and falls back to the real HTTP transport.
_TransportBase = sentry_sdk.transport.Transport if sentry_sdk else object


class _LoggingTransport(_TransportBase):
    """Delegates to a real transport; logs (never silently swallows) failures.

    The SDK catches transport exceptions internally, so without this wrapper a
    raising transport would lose spans with no trace in our own output.
    """

    def __init__(self, inner):
        self._inner = inner

    def capture_envelope(self, envelope):
        try:
            return self._inner.capture_envelope(envelope)
        except Exception:
            logger.exception("Sentry transport failed to capture envelope; "
                             "spans in it were not sent")
            raise

    def flush(self, timeout, callback=None):
        try:
            return self._inner.flush(timeout, callback)
        except Exception:
            # Agent work is already done and the local trace is written;
            # log loudly instead of crashing the completed run at exit.
            logger.exception("Sentry transport failed to flush; "
                             "queued spans may not have been sent")
            return None

    def kill(self):
        return self._inner.kill()

    def record_lost_event(self, *args, **kwargs):
        return self._inner.record_lost_event(*args, **kwargs)


def init_sentry(dsn: str, transport=None) -> None:
    """Initialise Sentry, failing loudly on a malformed DSN.

    A bad DSN must never degrade to 'ran fine, sent nothing': raise a clear
    error (without echoing the DSN) so the operator fixes or unsets it.
    """
    if not dsn or not dsn.strip():
        raise ValueError("SENTRY_DSN is set but empty; set a valid DSN or unset it")
    if sentry_sdk is None:
        raise RuntimeError(
            "SENTRY_DSN is set but sentry-sdk is not installed; "
            "install it (pip install -r requirements.txt) or unset "
            "SENTRY_DSN — refusing to run while believing traces are "
            "being sent")
    try:
        # Validate explicitly: with a custom transport the SDK skips DSN
        # parsing, so a malformed DSN would otherwise pass silently.
        sentry_sdk.utils.Dsn(dsn)
        sentry_sdk.init(
            dsn=dsn, traces_sample_rate=1.0, environment="challenge-demo",
            transport=_LoggingTransport(transport) if transport else None)
    except Exception as exc:
        # Exception type only: SDK parse errors can quote DSN fragments
        # (port, project id), and the DSN must never reach output/logs.
        raise ValueError(
            "SENTRY_DSN is malformed and Sentry refused it "
            f"({type(exc).__name__}); fix the DSN or unset it — "
            "refusing to run while believing traces are being sent") from exc


class Tracer:
    """Records spans locally; mirrors them to Sentry when a DSN is present."""

    def __init__(self, send_to_sentry: bool):
        if send_to_sentry and sentry_sdk is None:
            raise RuntimeError(
                "send_to_sentry=True but sentry-sdk is not installed; "
                "install it (pip install -r requirements.txt) or run "
                "local-only — refusing a silent no-op")
        self.spans: list[dict] = []
        self._stack: list[str] = []
        self.send_to_sentry = send_to_sentry

    @contextmanager
    def span(self, name: str, op: str, attributes: dict | None = None):
        attrs = dict(attributes or {})
        record = {
            "span_id": uuid.uuid4().hex[:16],
            "parent_span_id": self._stack[-1] if self._stack else None,
            "name": name,
            "op": op,
            # Copy, not alias: late-set attributes must be detectable as new
            # keys in `finally` so they are copied onto the Sentry span.
            "attributes": dict(attrs),
            "status": "ok",
        }
        sentry_span = None
        if self.send_to_sentry:
            sentry_span = sentry_sdk.start_span(
                name=name, attributes={"sentry.op": op, **attrs}
            )
            sentry_span.__enter__()
        self._stack.append(record["span_id"])
        start = time.perf_counter()
        try:
            yield record
        except Exception as exc:  # record, then re-raise: never swallow
            record["status"] = "error"
            record["attributes"]["error.type"] = type(exc).__name__
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            self._stack.pop()
            self.spans.append(record)
            if sentry_span is not None:
                if record["status"] == "error":
                    # Make the broken tool call visible as an error span in
                    # Sentry, not just a local record.
                    try:
                        sentry_span.status = "internal_error"  # SDK 3.x property
                    except Exception:
                        logger.exception("could not set Sentry span status")
                for key, value in record["attributes"].items():
                    if key not in attrs:
                        sentry_span.set_attribute(key, value)
                sentry_span.__exit__(None, None, None)


def summarize_tool_result(result) -> str:
    """Shape-only tool-result summary for span attributes.

    Raw results (cleaned rows) contain customer emails; span attributes are
    sent to Sentry, so only counts/types/short safe scalars may go in.
    """
    if isinstance(result, bool) or isinstance(result, (int, float)):
        return str(result)
    if isinstance(result, str):
        return result if len(result) <= 32 and "@" not in result else (
            f"str len={len(result)}")
    if isinstance(result, (list, tuple)):
        if result and all(isinstance(x, str) and len(x) <= 32 and "@" not in x
                          for x in result):
            return ",".join(result)
        inner = ",".join(summarize_tool_result(x) for x in result) \
            if isinstance(result, tuple) else f"len={len(result)}"
        return f"{type(result).__name__}({inner})"
    if isinstance(result, dict):
        return f"dict keys={sorted(result)}"
    return type(result).__name__


def estimate_tokens(text: str) -> int:
    """Rough chars/4 estimate. Labelled as an estimate everywhere it is used."""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------------------- data
def make_messy_csv(rows: int = ROWS, seed: int = 42) -> str:
    """Deterministic fictional orders file: duplicates, bad emails, blanks."""
    rng = random.Random(seed)
    out = io.StringIO()
    writer = csv.writer(out, delimiter=";")
    writer.writerow(["order_id", "customer_email", "amount", "status"])
    for i in range(1, rows + 1):
        email = f"user{i}@example.com"
        if i % 97 == 0:
            email = "not-an-email"
        amount = f"{rng.randint(1, 500)}.00"
        if i % 131 == 0:
            amount = ""
        writer.writerow([f"ORD-{i:05d}", f" {email.upper()} ", amount, "paid"])
        if i % 89 == 0:  # exact duplicate of the previous order id
            writer.writerow([f"ORD-{i:05d}", email, amount, "paid"])
    return out.getvalue()


# ------------------------------------------------------------------ tools
def detect_delimiter(header_line: str) -> str:
    counts = {d: header_line.count(d) for d in [",", ";", "\t", "|"]}
    return max(counts, key=counts.get)


def validate_schema(header: list[str]) -> list[str]:
    required = ["order_id", "customer_email", "amount", "status"]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return required


def clean_batch(rows: list[dict], seen_ids: set) -> tuple[list[dict], list[dict]]:
    clean, rejected = [], []
    for row in rows:
        order_id = (row.get("order_id") or "").strip()
        email = (row.get("customer_email") or "").strip().lower()
        amount = (row.get("amount") or "").strip()
        if not order_id:
            rejected.append({"order_id": order_id, "reason": "missing order_id"})
        elif order_id in seen_ids:
            rejected.append({"order_id": order_id, "reason": "duplicate order_id"})
        elif "@" not in email or "." not in email.split("@")[-1]:
            rejected.append({"order_id": order_id, "reason": "invalid email"})
        elif not amount:
            rejected.append({"order_id": order_id, "reason": "missing amount"})
        else:
            seen_ids.add(order_id)
            clean.append(
                {"order_id": order_id, "customer_email": email,
                 "amount": amount, "status": (row.get("status") or "").strip()}
            )
    return clean, rejected


# ------------------------------------------------------- simulated planner
def planner(prompt: str) -> str:
    """Deterministic stand-in for an LLM planning step. No network, no cost."""
    if "batch" in prompt:
        return "Decision: run clean_batch on this batch, then reconcile counts."
    return "Decision: detect delimiter, validate schema, clean in batches."


def planner_ollama(prompt: str, host: str, model: str) -> tuple[str, int, int]:
    """Real open-weight model call via a local Ollama server.

    Returns (reply, prompt_eval_count, eval_count) — token counts reported
    by Ollama itself, not estimates. Raises on any HTTP/parse error.
    """
    payload = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0, "num_predict": 64},
    }).encode()
    req = urllib.request.Request(
        host.rstrip("/") + "/api/generate", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    if data.get("error"):
        raise RuntimeError(f"Ollama error: {data['error']}")
    return (data.get("response", "").strip(),
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0))


# ------------------------------------------------------------------ agent
def run_agent(mode: str, send_to_sentry: bool = False,
              planner_kind: str = "simulated",
              ollama_host: str = "http://127.0.0.1:11434",
              ollama_model: str = "qwen2.5:7b",
              scenario: str = "normal", rows: int = ROWS) -> dict:
    model_name = ollama_model if planner_kind == "ollama" else MODEL_NAME
    token_counting = ("ollama_reported" if planner_kind == "ollama"
                      else "estimate_chars_div_4_simulated_model")
    tracer = Tracer(send_to_sentry)
    text = make_messy_csv(rows=rows)
    if scenario == "schema-drift":
        # Supplier renamed a column: amount -> total_amount. The first
        # validate_schema tool call genuinely fails; the agent must
        # recover by mapping the alias instead of crashing the run.
        text = text.replace(";amount;", ";total_amount;", 1)
    lines = text.splitlines()
    header_line, data_lines = lines[0], lines[1:]

    totals = {"input_tokens_est": 0, "output_tokens_est": 0,
              "model_calls": 0, "tool_calls": 0}
    clean_all: list[dict] = []
    rejected_all: list[dict] = []
    seen_ids: set = set()
    history: list[str] = []  # tool results fed back to the planner in v1

    def model_call(prompt: str) -> str:
        with tracer.span(
            f"chat {model_name}", "gen_ai.chat",
            {"gen_ai.operation.name": "chat",
             "gen_ai.request.model": model_name,
             "gen_ai.agent.name": AGENT_NAME,
             "csv_agent.token_counting": token_counting},
        ) as span:
            if planner_kind == "ollama":
                reply, in_tok, out_tok = planner_ollama(
                    prompt, ollama_host, ollama_model)
            else:
                reply = planner(prompt)
                in_tok, out_tok = estimate_tokens(prompt), estimate_tokens(reply)
            span["attributes"]["gen_ai.usage.input_tokens"] = in_tok
            span["attributes"]["gen_ai.usage.output_tokens"] = out_tok
            span["attributes"]["gen_ai.response.finish_reasons"] = "stop"
        totals["input_tokens_est"] += in_tok
        totals["output_tokens_est"] += out_tok
        totals["model_calls"] += 1
        return reply

    def tool_call(name: str, fn, *args):
        with tracer.span(
            f"execute_tool {name}", "gen_ai.execute_tool",
            {"gen_ai.tool.name": name, "gen_ai.agent.name": AGENT_NAME},
        ) as span:
            totals["tool_calls"] += 1  # count attempts, incl. failures
            result = fn(*args)
            span["attributes"]["gen_ai.tool.call.result"] = (
                summarize_tool_result(result))
        return result

    def validate_with_recovery(delimiter: str) -> str:
        """Validate schema; on drift, replan once with a column alias.

        Returns the (possibly rewritten) header line. The failed call is a
        real error span in the trace; recovery is a second model call plus
        a second validate_schema call, so the whole story is in Sentry.
        """
        nonlocal header_line
        try:
            tool_call("validate_schema", validate_schema,
                      header_line.split(delimiter))
        except ValueError:
            model_call(
                f"Tool validate_schema failed. Header: {header_line}. "
                "Map known aliases (total_amount -> amount) and retry.")
            header_line = header_line.replace("total_amount", "amount")
            tool_call("validate_schema", validate_schema,
                      header_line.split(delimiter))
        return header_line

    wall_start = time.perf_counter()
    with tracer.span(
        f"invoke_agent {AGENT_NAME}", "gen_ai.invoke_agent",
        {"gen_ai.operation.name": "invoke_agent",
         "gen_ai.agent.name": AGENT_NAME, "csv_agent.mode": mode},
    ) as root:
        delimiter = schema = None
        if mode == "v2":  # detect once, cache, summarise
            model_call(f"Plan cleaning. Header: {header_line}")
            delimiter = tool_call("detect_delimiter", detect_delimiter, header_line)
            header_line = validate_with_recovery(delimiter)

        batches = [data_lines[i:i + BATCH_SIZE]
                   for i in range(0, len(data_lines), BATCH_SIZE)]
        for idx, batch_lines in enumerate(batches):
            if mode == "v1":
                # Naive: whole file preview + full history in every prompt,
                # and delimiter/schema re-detected for every batch.
                prompt = (
                    f"Clean batch {idx}. Full file preview:\n{text}\n"
                    f"Previous tool results:\n" + "\n".join(history)
                )
                model_call(prompt)
                delimiter = tool_call("detect_delimiter", detect_delimiter,
                                      header_line)
                header_line = validate_with_recovery(delimiter)
            else:
                prompt = (
                    f"Clean batch {idx}. Header: {header_line}. "
                    f"So far clean={len(clean_all)} rejected={len(rejected_all)}."
                )
                model_call(prompt)

            reader = csv.DictReader(io.StringIO("\n".join([header_line, *batch_lines])),
                                    delimiter=delimiter)
            clean, rejected = tool_call(
                "clean_batch", clean_batch, list(reader), seen_ids)
            clean_all.extend(clean)
            rejected_all.extend(rejected)
            history.append(
                f"batch {idx}: clean={len(clean)} rejected={len(rejected)} "
                f"rejected_detail={rejected}")

        # Reconciliation: nothing may silently disappear.
        input_rows = len(data_lines)
        assert input_rows == len(clean_all) + len(rejected_all), (
            f"reconciliation failed: {input_rows} != "
            f"{len(clean_all)} + {len(rejected_all)}")
        root["attributes"].update({
            "gen_ai.usage.input_tokens": totals["input_tokens_est"],
            "gen_ai.usage.output_tokens": totals["output_tokens_est"],
            "csv_agent.model_calls": totals["model_calls"],
            "csv_agent.tool_calls": totals["tool_calls"],
            "csv_agent.input_rows": input_rows,
            "csv_agent.clean_rows": len(clean_all),
            "csv_agent.rejected_rows": len(rejected_all),
        })
    wall_ms = round((time.perf_counter() - wall_start) * 1000, 3)

    clean_csv = io.StringIO()
    writer = csv.DictWriter(
        clean_csv, fieldnames=["order_id", "customer_email", "amount", "status"])
    writer.writeheader()
    writer.writerows(clean_all)

    return {
        "mode": mode,
        "wall_ms": wall_ms,
        "spans": tracer.spans,
        "summary": {
            "planner": planner_kind,
            "model": model_name,
            "token_counting": token_counting,
            **totals,
            "input_rows": len(data_lines),
            "clean_rows": len(clean_all),
            "rejected_rows": len(rejected_all),
            "span_count": len(tracer.spans),
            "scenario": scenario,
            "error_spans": sum(1 for sp in tracer.spans
                               if sp["status"] == "error"),
            "clean_csv_sha256": hashlib.sha256(
                clean_csv.getvalue().encode()).hexdigest(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["v1", "v2"], default="v2")
    parser.add_argument("--benchmark", type=int, default=0,
                        help="run each mode N times, print median wall time")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--planner", choices=["simulated", "ollama"],
                        default="simulated",
                        help="simulated: deterministic, zero deps (default). "
                             "ollama: real open-weight model via local Ollama; "
                             "use with --mode v2 (v1 prompts exceed context)")
    parser.add_argument("--ollama-host",
                        default=os.environ.get("OLLAMA_HOST",
                                               "http://127.0.0.1:11434"))
    parser.add_argument("--scenario", choices=["normal", "schema-drift"],
                        default="normal",
                        help="schema-drift: supplier renamed amount -> "
                             "total_amount; first validate_schema fails "
                             "and the agent recovers via alias mapping")
    parser.add_argument("--rows", type=int, default=ROWS,
                        help="input rows to generate (scaling checks)")
    parser.add_argument("--ollama-model",
                        default=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    # "Set but empty" and "set but SDK missing" are operator errors, not
    # local-only mode: route every set value through init_sentry, which
    # fails loudly (exit 2, DSN never echoed) instead of silently sending
    # nothing. Only a genuinely unset SENTRY_DSN means local-only.
    dsn = os.environ.get("SENTRY_DSN")
    if dsn is not None:
        logging.basicConfig(level=logging.WARNING)
        try:
            init_sentry(dsn)
        except (ValueError, RuntimeError) as exc:
            print(f"Sentry: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        print("Sentry: DSN present, spans will be sent to Sentry.")
    else:
        print("Sentry: no SENTRY_DSN set; recording local trace only "
              "(set SENTRY_DSN to send the same spans to Sentry).")

    if args.benchmark:
        results = {}
        for mode in ["v1", "v2"]:
            runs = []
            for _ in range(args.benchmark):
                if dsn and sentry_ai is not None:
                    sentry_ai.set_conversation_id(f"csv-agent-{mode}-{args.scenario}-{uuid.uuid4().hex[:8]}")
                result = run_agent(mode, send_to_sentry=bool(dsn), planner_kind=args.planner, ollama_host=args.ollama_host, ollama_model=args.ollama_model, scenario=args.scenario, rows=args.rows)
                runs.append(result)
            results[mode] = runs
            median = statistics.median(r["wall_ms"] for r in runs)
            s = runs[0]["summary"]
            print(f"{mode}: median_wall_ms={median} spans={s['span_count']} "
                  f"model_calls={s['model_calls']} tool_calls={s['tool_calls']} "
                  f"input_tokens_est={s['input_tokens_est']} "
                  f"output_tokens_est={s['output_tokens_est']} "
                  f"input={s['input_rows']} clean={s['clean_rows']} "
                  f"rejected={s['rejected_rows']}")
            (out_dir / f"trace-{mode}.json").write_text(
                json.dumps(runs[0], indent=2), encoding="utf-8")
        assert (results["v1"][0]["summary"]["clean_csv_sha256"]
                == results["v2"][0]["summary"]["clean_csv_sha256"]), \
            "v1/v2 clean output differs!"
        print("v1/v2 clean output identical: OK")
    else:
        if dsn and sentry_ai is not None:
            sentry_ai.set_conversation_id(
                f"csv-agent-{args.mode}-{args.scenario}-{uuid.uuid4().hex[:8]}")
        result = run_agent(args.mode, send_to_sentry=bool(dsn), planner_kind=args.planner, ollama_host=args.ollama_host, ollama_model=args.ollama_model, scenario=args.scenario, rows=args.rows)
        (out_dir / f"trace-{args.mode}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"mode": args.mode, "wall_ms": result["wall_ms"],
                          **result["summary"]}, indent=2))

    if dsn and sentry_sdk is not None:
        sentry_sdk.flush(timeout=5)


if __name__ == "__main__":
    main()
