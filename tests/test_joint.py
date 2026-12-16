from types import SimpleNamespace

import pytest

from orchify.harness import (
    HarnessOptions,
    JointPolicy,
    ProviderCalibration,
    Session,
    TaskSpec,
)
from orchify.harness import (
    VerificationResult as V,
)
from orchify.harness.joint import JointRun
from orchify.testing import FakeLLM, final


def llm(*answers):
    script = []
    for answer in answers:
        v = final(answer)
        v["final"].update(
            finish_reason="stop",
            prompt_tokens=60,
            completion_tokens=10,
            total_tokens=70,
            cache_read_tokens=30,
        )
        script.append([v])

    class Recorder(FakeLLM):
        async def _core_request(self, **kwargs):
            self.params.append(kwargs)
            async for event in super()._core_request(**kwargs):
                yield event

    model = Recorder(script)
    model.params = []
    return model


@pytest.mark.parametrize(
    "issue,stage",
    [
        ("format", "reformat"),
        ("evidence", "explore"),
        ("calculation", "calculate"),
        ("context", "context_repair"),
        ("tool", "tool_repair"),
    ],
)
def test_route(tmp_path, issue, stage):
    model = llm("bad", "ok")
    opts = HarnessOptions(joint=JointPolicy("test"))
    with Session(
        tmp_path,
        model,
        model="x",
        harness_effort="low",
        harness_options=opts,
        verifier=lambda c: (
            V.passed() if c.result.answer == "ok" else V.failed(issue=issue)
        ),
    ) as s:
        r = s.ask("work", max_tokens=1536)
        assert r.answer == "ok"
        assert r.effort_trace["ledger"]["entries"][1]["stage"] == stage
        assert model.params[1]["thinking"] == (
            "enabled" if issue == "calculation" else "disabled"
        )


def test_delta(tmp_path):
    model = llm("STALE", "CURRENT", "ok")
    with Session(
        tmp_path,
        model,
        harness_effort="high",
        harness_options=HarnessOptions(joint=JointPolicy("test")),
        verifier=lambda c: (
            V.passed() if c.result.answer == "ok" else V.failed(issue="format")
        ),
    ) as s:
        r = s.ask("work", max_tokens=1536)
        assert "STALE" not in str(model.calls[2]) and "CURRENT" in str(model.calls[2])
        assert r.answer == "ok"


def test_calibration(tmp_path):
    profile = ProviderCalibration.fit("test", "x", True, [(100, 200)] * 5)
    model = llm("ok", "ok")
    with Session(
        tmp_path,
        model,
        model="x",
        harness_effort="low",
        harness_options=HarnessOptions(
            joint=JointPolicy("test", profiles=(profile,), min_thinking_tokens=200)
        ),
    ) as s:
        s.ask("sum 1 2 3 4 5 6 7 8", max_tokens=1500)
        assert (
            model.params[0]["max_tokens"] == 750
            and model.params[0]["thinking"] == "enabled"
        )
        s.ask("sum 1 2 3 4 5 6 7 8", max_tokens=1500, thinking="disabled")
        assert model.params[1]["thinking"] == "disabled"


def test_cache_gain_and_overrun():
    for read, expected in [(None, False), (0, False), (900, True)]:
        run = JointRun(JointPolicy("test", tokens_per_fix=1300), TaskSpec("test"))
        run.observe(
            {"input": 1000, "read": read, "output": 120, "output_cap": 60}, "x", False
        )
        assert run.repair("content", "", SimpleNamespace()) is expected
        assert run.factor("x", False) == 2 and run.factor("y", False) == 1
        assert run.factor("x", True) == 1


def test_stop(tmp_path):
    model = llm("bad")
    with Session(
        tmp_path,
        model,
        harness_effort="high",
        harness_options=HarnessOptions(joint=JointPolicy("test", tokens_per_fix=1)),
        verifier=lambda c: V.failed(issue="format"),
    ) as s:
        r = s.ask("work")
        assert r.effort_trace["reason"] == "low_expected_gain" and len(model.calls) == 1


def test_remaining_budget():
    profile = ProviderCalibration.fit("gw", "x", True, [(100, 600)] * 10)
    run = JointRun(
        JointPolicy(
            "gw",
            profiles=(profile,),
            calibration_basis="remaining",
            min_thinking_tokens=256,
        ),
        TaskSpec("sum 1 2 3 4 5 6 7 8"),
    )
    req = {"max_tokens": 1536}
    run.configure(req, "x", "initial", 4608)
    assert req == {"max_tokens": 768, "thinking": "enabled"}
    req = {"max_tokens": 800}
    run.configure(req, "x", "reason", 900)
    assert req == {"max_tokens": 800, "thinking": "disabled"}


def test_preserve_pairs():
    run = JointRun(JointPolicy("test"), TaskSpec("work"))
    original = [{"role": "user", "content": "task"}]
    run.project(original, "initial")
    pair = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "evidence"},
    ]
    drafts = [{"role": "assistant", "content": t} for t in ["old", "new"]]
    assert (
        run.project(original + pair + drafts, "calculate")
        == original + pair + drafts[-1:]
    )
