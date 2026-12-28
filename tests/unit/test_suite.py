from __future__ import annotations

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from agent_eval.cli import app
from agent_eval.suite import (
    AgentResult,
    Case,
    CaseReport,
    Expectation,
    SuiteReport,
    check,
    find_regressions,
    load_cases,
    run_suite,
)
from agent_eval.tracer.schema import TokenCount, ToolCall, Trace, Turn

PRICES = {"m": {"input_per_1m": 1.0, "output_per_1m": 2.0}}


def result(answer="ok", tools=(), state=None, model="m") -> AgentResult:
    calls = [ToolCall(tool_name=t, input_args={}, success=True, latency_ms=1) for t in tools]
    turn = Turn(
        turn_id=0,
        role="assistant",
        content=answer,
        tool_calls=calls,
        tokens=TokenCount(prompt_tokens=1_000_000, completion_tokens=500_000),
    )
    return AgentResult(answer=answer, trace=Trace(model=model, turns=[turn]), state=state or {})


def report(**passed: int) -> SuiteReport:
    return SuiteReport(
        model="m",
        cases=[CaseReport(id=k, runs=4, passed=v, cost_usd=1.0) for k, v in passed.items()],
    )


@pytest.mark.parametrize(
    ("expect", "ok"),
    [
        ({"answer_contains": ["HELLO"]}, True),
        ({"answer_contains": ["bye"]}, False),
        ({"answer_contains_any": ["bye", "hello"]}, True),
        ({"answer_contains_any": ["bye"]}, False),
        ({"answer_excludes": ["hello"]}, False),
        ({"tools_called": ["read"]}, True),
        ({"tools_called": ["write"]}, False),
        ({"tools_not_called": ["read"]}, False),
        ({"max_tool_calls": 1}, False),
        ({"max_tool_calls": 2}, True),
        ({"state": {"orders": 1}}, True),
        ({"state": {"orders": 0}}, False),
        ({"state": {"absent": 0}}, False),
    ],
)
def test_check(expect, ok):
    res = result("Hello there", tools=["read", "read"], state={"orders": 1})
    assert (check(Expectation(**expect), res) == []) is ok


def test_misspelt_expectation_is_rejected():
    with pytest.raises(ValidationError):
        Expectation.model_validate({"answer_contain": ["x"]})


def test_duplicate_case_ids_are_rejected(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('[{"id":"a","input":"","expect":{}},{"id":"a","input":"","expect":{}}]')
    with pytest.raises(ValueError, match="Duplicate case ids: a"):
        load_cases(path)


async def test_run_suite_counts_flaky_runs_and_cost():
    answers = iter(["good", "bad", "good", "good"])

    async def agent(case: Case) -> AgentResult:
        return result(next(answers))

    case = Case(id="a", input="", expect=Expectation(answer_contains=["good"]))
    rep = await run_suite(agent, [case], model="m", repeats=4, prices=PRICES)
    assert (rep.cases[0].passed, rep.pass_rate) == (3, 0.75)
    assert rep.cost_usd == pytest.approx(8.0)
    assert rep.cost_per_passed_run == pytest.approx(8.0 / 3)


async def test_crash_fails_the_case_and_the_suite_continues():
    async def agent(case: Case) -> AgentResult:
        if case.id == "a":
            raise RuntimeError("boom")
        return result()

    cases = [Case(id=i, input="", expect=Expectation()) for i in "ab"]
    rep = await run_suite(agent, cases, model="m", prices=PRICES)
    assert [c.passed for c in rep.cases] == [0, 1]
    assert "boom" in rep.cases[0].failures[0]
    assert rep.cost_usd is None


async def test_unknown_price_is_not_reported_as_free():
    async def agent(case: Case) -> AgentResult:
        return result(model="no-such-model")

    rep = await run_suite(agent, [Case(id="a", input="", expect=Expectation())], model="x")
    assert rep.cost_usd is None
    assert rep.cost_per_passed_run is None


async def test_repeats_must_be_positive():
    with pytest.raises(ValueError, match="repeats"):
        await run_suite(None, [], model="m", repeats=0)  # type: ignore[arg-type]


def test_find_regressions():
    assert find_regressions(report(a=4), report(a=4, new=0)) == []
    assert find_regressions(report(a=3), report(a=4)) == []
    assert len(find_regressions(report(a=4), report(a=3))) == 1
    assert find_regressions(report(a=4), report(a=3), tolerance=0.25) == []
    assert "missing" in find_regressions(report(a=4, b=0), report(a=4))[0]


def test_gate_exit_codes(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    report(a=4).save(good)
    report(a=1).save(bad)
    run = CliRunner().invoke
    assert run(app, ["gate", str(good), str(good)]).exit_code == 0
    assert run(app, ["gate", str(good), str(bad)]).exit_code == 1
    assert run(app, ["gate", str(bad), str(bad), "--min-pass-rate", "0.5"]).exit_code == 1
    assert run(app, ["gate", str(good), str(tmp_path / "none.json")]).exit_code == 2
