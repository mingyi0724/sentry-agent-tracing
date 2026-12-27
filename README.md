# Agent Tracing Demo: finding the token leak with Sentry

A tiny tool-using agent (plan -> tools -> summarize) instrumented with
Sentry Agent Tracing. It ships in two modes so the trace tells a story:

- `--buggy`: the agent re-asks the LLM after every tool result, feeding
  the whole growing history back in, and never caches tool results.
  The same weather lookup runs twice; token usage climbs each round.
- `--fixed`: tool results are cached, and the LLM is called exactly
  twice (plan + summarize).

## Run it

```bash
pip install -r requirements.txt
export SENTRY_DSN="https://...@....ingest.sentry.io/..."
python agent.py            # runs buggy, then fixed
python agent.py --buggy    # only the before
python agent.py --fixed    # only the after
```

Without `SENTRY_DSN` the spans print locally, so you can see the shape
of the trace offline.

## What shows up in Sentry

- One `gen_ai.invoke_agent` root span per run, tagged with mode,
  LLM call count, and total input/output tokens.
- One `gen_ai.chat` span per LLM call with model name and per-call
  token usage.
- One `gen_ai.tool` span per tool call, including cache hits.

Comparing the two traces makes the leak obvious: the buggy run has
6 LLM calls and a duplicate weather call; the fixed run has 2 LLM
calls and a cache hit. Same answer, a fraction of the tokens.

## Tests

```bash
python -m pytest tests/
```
