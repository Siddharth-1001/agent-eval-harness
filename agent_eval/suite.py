"""Test suites for agents: cases with expected results, baselines and a pass/fail gate.

A *case* is an input plus what must be true afterwards. A *report* is the outcome of
running every case, and can be saved and used later as the *baseline* that a new
report is gated against::

    cases = load_cases("cases.json")
    report = await run_suite(my_agent, cases, model="my-model", repeats=3)
    report.save("current.json")

    # In CI: agent-eval gate baseline.json current.json

The agent is any async callable that takes a :class:`Case` and returns an
:class:`AgentResult`, so a suite does not depend on a framework or an LLM provider.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_eval.tracer.schema import Trace
from agent_eval.tracer.writer import _load_pricing


class Expectation(BaseModel):
    """What must hold after a case ran. Every field that is set is checked."""

    # A misspelt check must fail loudly instead of silently passing.
    model_config = ConfigDict(extra="forbid")

    answer_contains: list[str] = Field(default_factory=list)
    answer_contains_any: list[str] = Field(default_factory=list)
    answer_excludes: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    tools_not_called: list[str] = Field(default_factory=list)
    max_tool_calls: int | None = None
    state: dict[str, Any] = Field(default_factory=dict)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    expect: Expectation
    meta: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """What the agent under test returns.

    ``state`` describes the world after the run (rows created, emails sent), so a case
    can check what the agent *did* and not only what it said.
    """

    answer: str
    trace: Trace
    state: dict[str, Any] = Field(default_factory=dict)


class CaseReport(BaseModel):
    id: str
    runs: int
    passed: int
    failures: list[str] = Field(default_factory=list)
    mean_latency_ms: int = 0
    cost_usd: float | None = None

    @property
    def pass_rate(self) -> float:
        return self.passed / self.runs if self.runs else 0.0


class SuiteReport(BaseModel):
    model: str
    cases: list[CaseReport]

    @property
    def pass_rate(self) -> float:
        runs = sum(c.runs for c in self.cases)
        return sum(c.passed for c in self.cases) / runs if runs else 0.0

    @property
    def cost_usd(self) -> float | None:
        """Total cost, or ``None`` when the price of the model is not known."""
        costs = [c.cost_usd for c in self.cases]
        if not costs or any(c is None for c in costs):
            return None
        return sum(c for c in costs if c is not None)

    @property
    def cost_per_passed_run(self) -> float | None:
        """Total cost divided by successful runs. Failed runs still cost money."""
        passed = sum(c.passed for c in self.cases)
        if self.cost_usd is None or passed == 0:
            return None
        return self.cost_usd / passed

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SuiteReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


Agent = Callable[[Case], Awaitable[AgentResult]]


def load_cases(path: str | Path) -> list[Case]:
    """Load a JSON list of cases. Raises ``ValueError`` on duplicate ids."""
    cases = [Case.model_validate(c) for c in json.loads(Path(path).read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate case ids: {', '.join(duplicates)}")
    return cases


def check(expect: Expectation, result: AgentResult) -> list[str]:
    """Return one message per broken expectation; an empty list means the run passed."""
    answer = result.answer.casefold()
    called = [tc.tool_name for turn in result.trace.turns for tc in turn.tool_calls]
    failures = [
        f"answer does not contain {text!r}"
        for text in expect.answer_contains
        if text.casefold() not in answer
    ]
    if expect.answer_contains_any and not any(
        text.casefold() in answer for text in expect.answer_contains_any
    ):
        failures.append(f"answer contains none of {expect.answer_contains_any}")
    failures += [
        f"answer contains {text!r}" for text in expect.answer_excludes if text.casefold() in answer
    ]
    failures += [f"tool {t!r} was not called" for t in expect.tools_called if t not in called]
    failures += [f"tool {t!r} was called" for t in expect.tools_not_called if t in called]
    if expect.max_tool_calls is not None and len(called) > expect.max_tool_calls:
        failures.append(f"{len(called)} tool calls, limit is {expect.max_tool_calls}")
    for key, want in expect.state.items():
        got = result.state.get(key)
        if got != want:
            failures.append(f"state {key!r} is {got!r}, expected {want!r}")
    return failures


def trace_cost(trace: Trace, prices: dict[str, dict[str, float]] | None = None) -> float | None:
    """Cost of a trace in USD, or ``None`` if the model has no known price."""
    table = {**_load_pricing().get("models", {}), **(prices or {})}
    price = table.get(trace.model)
    if price is None:
        return None
    tokens_in = sum(t.tokens.prompt_tokens for t in trace.turns)
    tokens_out = sum(t.tokens.completion_tokens for t in trace.turns)
    return (tokens_in * price["input_per_1m"] + tokens_out * price["output_per_1m"]) / 1_000_000


async def run_suite(
    agent: Agent,
    cases: list[Case],
    *,
    model: str,
    repeats: int = 1,
    prices: dict[str, dict[str, float]] | None = None,
) -> SuiteReport:
    """Run every case ``repeats`` times, one after another.

    An exception from the agent fails that run, and the rest of the suite continues.
    Its cost is then unknown, so the case reports no cost instead of one that is too low.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    reports = []
    for case in cases:
        passed, failures, latencies = 0, [], []
        costs: list[float | None] = []
        for _ in range(repeats):
            started = time.monotonic()
            try:
                result = await agent(case)
            except Exception as exc:
                problems = [f"agent raised {type(exc).__name__}: {exc}"]
                costs.append(None)
            else:
                problems = check(case.expect, result)
                costs.append(trace_cost(result.trace, prices))
            latencies.append(int((time.monotonic() - started) * 1000))
            passed += not problems
            failures += [p for p in problems if p not in failures]
        known = [c for c in costs if c is not None]
        reports.append(
            CaseReport(
                id=case.id,
                runs=repeats,
                passed=passed,
                failures=failures,
                mean_latency_ms=sum(latencies) // repeats,
                cost_usd=sum(known) if len(known) == len(costs) else None,
            )
        )
    return SuiteReport(model=model, cases=reports)


def find_regressions(
    baseline: SuiteReport, current: SuiteReport, *, tolerance: float = 0.0
) -> list[str]:
    """List the cases that got worse than the baseline.

    ``tolerance`` is the drop in a case's pass rate that is still accepted, for agents
    that are not deterministic. A case that disappeared counts as a regression, because
    deleting a failing case must not turn a build green.
    """
    now = {c.id: c for c in current.cases}
    problems = []
    for old in baseline.cases:
        new = now.get(old.id)
        if new is None:
            problems.append(f"{old.id}: missing from the current report")
        elif old.pass_rate - new.pass_rate > tolerance + 1e-9:
            reason = f" ({'; '.join(new.failures)})" if new.failures else ""
            problems.append(
                f"{old.id}: pass rate {old.pass_rate:.0%} -> {new.pass_rate:.0%}{reason}"
            )
    return problems
