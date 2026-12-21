# CSV Cleanup Agent — Sentry Agent Tracing demo

Demo for the dev.to **Sentry Agent Tracing Challenge**
(deadline 27 Dec 2026, 23:59 PST). A small Python agent cleans a messy
orders CSV; its naive loop (v1) re-reads the whole file in every planner
prompt, and the span tree makes that waste obvious. v2 fixes the loop;
the clean output is byte-identical.

## Honest scope

- **Default planner** is a deterministic local simulation, disclosed in
  code and in the submission post. No LLM API call, no billed tokens.
  Token numbers are an **estimate** from the actual prompt text
  (`ceil(chars/4)`), labelled `estimate_chars_div_4_simulated_model` on
  every `gen_ai.chat` span. This makes the v1-vs-v2 comparison
  reproducible by anyone with zero API keys.
- **`--planner ollama`** swaps in a real open-weight model (default
  `qwen2.5:7b` via a local Ollama server) and records Ollama-reported
  token counts (`token_counting = ollama_reported`). Use it with
  `--mode v2`; v1's whole-file prompts exceed a small model's context,
  which is exactly the bug the traces expose.
- Tool calls, span timings (`time.perf_counter()`, no sleeps), duplicate
  rejection and reconciliation (`input = clean + rejected`) are real, on
  deterministic fictional data (seed 42, semicolon-delimited orders).
- Without a DSN, the exact span tree is recorded to `trace-v1.json` /
  `trace-v2.json`. With `SENTRY_DSN` set, the same spans are mirrored to
  Sentry via `sentry-sdk==3.1.0` manual GenAI instrumentation
  (`gen_ai.invoke_agent` / `gen_ai.chat` / `gen_ai.execute_tool`,
  `sentry.op` attribute, `sentry_sdk.ai.set_conversation_id` per run).
  The DSN is read from the environment only; it is never in the code.

## Run

```bash
python3 agent.py --mode v1            # naive loop, local trace
python3 agent.py --mode v2            # fixed loop, local trace
python3 agent.py --benchmark 51       # both modes, median wall time
python3 agent.py --mode v2 --scenario schema-drift  # broken tool call + recovery
python3 agent.py --mode v1 --rows 8000  # v1 token cost grows quadratically
python3 test_agent.py                 # 7 offline tests, zero dependencies
python3 test_sentry_envelope.py       # 3 mock-transport envelope tests (needs sentry-sdk; no network, not real Sentry evidence)
python3 test_failure_paths.py         # 7 failure-path tests: malformed/empty DSN and missing SDK fail loudly (DSN never echoed), raising transport still writes the local trace

# Real open-weight model (needs Ollama serving qwen2.5:7b):
python3 agent.py --mode v2 --planner ollama

# Send the same spans to Sentry (needs a Sentry project DSN):
pip install -r requirements.txt       # sentry-sdk==3.1.0
SENTRY_DSN=<dsn-from-your-sentry-project> python3 agent.py --benchmark 1
```

## Measured locally (re-verified 2026-12-20, simulated planner, benchmark 51, 5 repeats)

| Metric | v1 (naive) | v2 (fixed) |
|---|---|---|
| Input rows / clean / rejected | 2022 / 1965 / 57 | 2022 / 1965 / 57 |
| Spans | 37 | 22 |
| Model calls | 9 | 10 |
| Tool calls | 27 (detect_delimiter ×9, validate_schema ×9, clean_batch ×9) | 11 (×1, ×1, ×9) |
| Estimated input tokens | 209,345 | 221 (−99.89%) |
| Estimated output tokens | 144 | 160 |
| Median wall time | ≈7 ms (51-run medians 7.15–7.56 ms over 5 repeats) | ≈7 ms (6.59–6.91 ms) |

Clean output is byte-identical between modes (SHA-256
`5e7e327f393a4eed8df0b20416eb5f1398e848abded2a6b770cba4994c294a6c`,
asserted in tests and benchmark). Local wall time barely moves because
the simulated planner does not actually process the prompt — with a real
model, the 209k→221 estimated input-token cut is where latency and cost
would drop. That limit is stated in the post, not hidden.

## Real-model verification (2026-12-19, qwen2.5:7b via Ollama, CPU)

One `--mode v2 --planner ollama` run: 10 model calls, 11 tool calls,
22 spans, **565 input / 640 output tokens as reported by Ollama**,
wall time 88.3 s on CPU (output capped at 64 tokens/call), same
2022/1965/57 rows and the same clean-output SHA-256 as above. This
verifies the same span tree carries real model calls and real token
counts; the deterministic simulation remains the basis for the
v1-vs-v2 token comparison because v1's prompts do not fit the small
model's context.

Tests: `7/7 passed` with system Python 3.12, zero dependencies
(includes a mock-Ollama test for the reported-token parsing). The SDK
mirroring path was executed locally with `dsn=None` (spans created by
the SDK, dropped locally, nothing sent).

## Schema-drift scenario (broken tool call)

`--scenario schema-drift` renames `amount` to `total_amount`, as a
supplier might. The first `validate_schema` tool call fails for real
(error span, `ValueError`), the agent replans, maps the alias,
re-validates and finishes with byte-identical output: 24 spans, 1 error
span, 11 model calls, 12 tool-call attempts, 257 estimated input tokens.

## License

MIT — see `LICENSE`. Sample data is fictional. AI-assisted,
human-checked.
