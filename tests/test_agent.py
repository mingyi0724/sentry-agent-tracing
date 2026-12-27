import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import run_agent, tool_calc


def test_fixed_uses_fewer_llm_calls_and_tokens():
    buggy = run_agent("q", fixed=False)
    fixed = run_agent("q", fixed=True)
    assert fixed["llm_calls"] == 2
    assert buggy["llm_calls"] > fixed["llm_calls"]
    assert fixed["input_tokens"] < buggy["input_tokens"]


def test_answer_mentions_wage():
    stats = run_agent("q", fixed=True)
    assert "129" in stats["answer"]


def test_calc_rejects_unsafe():
    try:
        tool_calc("__import__('os')")
    except ValueError:
        return
    raise AssertionError("unsafe expression was not rejected")
