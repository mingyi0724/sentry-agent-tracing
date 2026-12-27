"""A tiny tool-using agent, fully traced with Sentry Agent Tracing.

The agent answers a question by planning, calling tools, and summarizing.
Every step is a Sentry span: the agent run, each (mock) LLM call with
token usage, and each tool call with its result size. Two modes:

  --buggy   the agent re-asks the LLM for every tool result and never
            caches, so token usage and latency blow up (the "before").
  --fixed   tool results are cached and the LLM is called once to plan
            and once to summarize (the "after").

Run with SENTRY_DSN set to send traces to Sentry; without it, spans are
printed locally so the demo works offline.
"""

import argparse
import json
import os
import time

try:
    import sentry_sdk
    from sentry_sdk import start_span

    HAS_SENTRY = True
except ImportError:  # pragma: no cover
    HAS_SENTRY = False


# ---------------------------------------------------------------- mock LLM
class MockLLM:
    """Deterministic stand-in for a chat model, with token accounting."""

    model = "mock-llm-1"

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, prompt: str, purpose: str) -> str:
        self.calls += 1
        in_tok = max(1, len(prompt) // 4)
        time.sleep(0.05)  # pretend network latency
        if purpose == "plan":
            text = json.dumps(
                ["weather:Yiwu", "calc:4000/31", "weather:Yiwu", "calc:18*2.5"]
            )
        elif purpose == "observe":
            text = "ok, continue"
        else:
            text = (
                "Yiwu is mild today. Daily wage works out to about 129 yuan, "
                "and 2.5 overtime hours add 45 yuan."
            )
        out_tok = max(1, len(text) // 4)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        return text


# ------------------------------------------------------------------- tools
def tool_weather(city: str) -> str:
    time.sleep(0.03)
    return f"{city}: 12C, light rain in the evening, wind 3 m/s"


def tool_calc(expr: str) -> str:
    time.sleep(0.01)
    # Only digits and arithmetic operators reach eval.
    if any(c not in "0123456789.+-*/() " for c in expr):
        raise ValueError(f"unsafe expression: {expr}")
    return str(round(eval(expr), 2))  # noqa: S307 - sanitized above


TOOLS = {"weather": tool_weather, "calc": tool_calc}


# ------------------------------------------------------------------ tracing
class LocalSpan:
    """Fallback span that prints instead of sending to Sentry."""

    def __init__(self, op, name):
        self.op, self.name, self.data = op, name, {}
        self.start = time.time()

    def set_data(self, key, value):
        self.data[key] = value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        ms = (time.time() - self.start) * 1000
        print(f"  span {self.op:18s} {self.name:28s} {ms:6.1f}ms {self.data}")


class SentrySpan:
    """Adapt sentry-sdk 3.x start_span(name, attributes) to set_data()."""

    def __init__(self, op, name):
        self._span = start_span(name=name, attributes={"sentry.op": op})

    def set_data(self, key, value):
        self._span.set_attribute(key, value)

    def __enter__(self):
        self._span.__enter__()
        return self

    def __exit__(self, *exc):
        return self._span.__exit__(*exc)


def span(op, name):
    if HAS_SENTRY and os.environ.get("SENTRY_DSN"):
        return SentrySpan(op, name)
    return LocalSpan(op, name)


def traced_llm(llm: MockLLM, prompt: str, purpose: str) -> str:
    with span("gen_ai.chat", f"llm.{purpose}") as s:
        before_in, before_out = llm.input_tokens, llm.output_tokens
        text = llm.complete(prompt, purpose)
        s.set_data("gen_ai.request.model", llm.model)
        s.set_data("gen_ai.usage.input_tokens", llm.input_tokens - before_in)
        s.set_data("gen_ai.usage.output_tokens", llm.output_tokens - before_out)
        s.set_data("agent.purpose", purpose)
        return text


def traced_tool(call: str, cache: dict | None) -> str:
    name, _, arg = call.partition(":")
    with span("gen_ai.tool", f"tool.{name}") as s:
        s.set_data("agent.tool.arg", arg)
        if cache is not None and call in cache:
            s.set_data("agent.tool.cache_hit", True)
            return cache[call]
        s.set_data("agent.tool.cache_hit", False)
        result = TOOLS[name](arg)
        s.set_data("agent.tool.result_chars", len(result))
        if cache is not None:
            cache[call] = result
        return result


# -------------------------------------------------------------------- agent
def run_agent(question: str, fixed: bool) -> dict:
    llm = MockLLM()
    cache = {} if fixed else None
    started = time.time()
    with span("gen_ai.invoke_agent", "agent.run") as root:
        root.set_data("agent.mode", "fixed" if fixed else "buggy")
        root.set_data("agent.question_chars", len(question))
        plan = json.loads(traced_llm(llm, f"Plan steps for: {question}", "plan"))
        observations = []
        for call in plan:
            result = traced_tool(call, cache)
            observations.append(f"{call} -> {result}")
            if not fixed:
                # The bug: re-ask the LLM after every tool result, feeding
                # the whole growing history back in each time.
                history = "\n".join(observations)
                traced_llm(llm, f"History so far:\n{history}\nContinue?", "observe")
        answer = traced_llm(
            llm, "Summarize:\n" + "\n".join(observations), "summarize"
        )
        root.set_data("agent.llm_calls", llm.calls)
        root.set_data("agent.total_input_tokens", llm.input_tokens)
        root.set_data("agent.total_output_tokens", llm.output_tokens)
    return {
        "answer": answer,
        "llm_calls": llm.calls,
        "input_tokens": llm.input_tokens,
        "output_tokens": llm.output_tokens,
        "seconds": round(time.time() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--buggy", action="store_true", help="before: no cache, LLM per tool")
    group.add_argument("--fixed", action="store_true", help="after: cache + two LLM calls")
    args = parser.parse_args()

    dsn = os.environ.get("SENTRY_DSN")
    if HAS_SENTRY and dsn:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0)
        print("Sentry tracing on")
    else:
        print("No SENTRY_DSN: printing spans locally")

    question = "Weather in Yiwu, daily wage for 4000/month, and 2.5h overtime at 18/h?"
    for label, fixed in [("BUGGY", False), ("FIXED", True)]:
        if args.buggy and fixed or args.fixed and not fixed:
            continue
        print(f"\n== {label} ==")
        stats = run_agent(question, fixed=fixed)
        print(json.dumps(stats, indent=2))
    if HAS_SENTRY and dsn:
        sentry_sdk.flush(timeout=5)


if __name__ == "__main__":
    main()
