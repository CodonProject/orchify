import asyncio
import pytest
from orchify.harness import (
    Session,
    TaskSpec,
    HarnessOptions,
    Skill,
    ReviewBenefit,
    ReasoningBudget,
    VerificationResult as V,
)
from orchify.testing import FakeLLM, final, tool_call


def fake(*responses):
    script = []
    for value in responses:
        if isinstance(value, str):
            value = final(value)
        status = value["final"]
        status.setdefault(
            "finish_reason", "tool_calls" if status.get("tool_calls") else "stop"
        )
        status.update(
            prompt_tokens=30, completion_tokens=10, total_tokens=40, cache_read_tokens=0
        )
        script.append([value])
    return FakeLLM(script)


def lookup():
    return final("", [tool_call("read_file", '{"path":"data.txt"}')])


def test_catalog_keeps_dependencies_and_review(tmp_path):
    (tmp_path / "data.txt").write_text("83")
    llm = fake('["read_file"]', lookup(), "KEEP", "83")
    opts = HarnessOptions(
        tools="progressive",
        catalog_min=2,
        required_tools=("grep",),
        requests=4,
        review_tools=True,
        stable_prefix=True,
        context="adaptive",
    )
    with Session(
        tmp_path,
        llm,
        model="x",
        permission="read_only",
        harness_options=opts,
        harness_effort="low",
        max_tool_calls=1,
        self_verify=True,
    ) as s:
        r = s.ask("check", max_tokens=200)
        assert r.answer == "83" and r.tool_budget["used"] == 1
        assert r.effort_trace["self_reviews"] == 1
        ledger = r.effort_trace["ledger"]
        assert (
            ledger["output"] == 40
            and ledger["input"] == 120
            and ledger["cache_reported"] == 4
        )
        assert [x["tools"] for x in ledger["entries"]] == [0, 2, 2, 0]
        assert [x["stage"] for x in ledger["entries"]] == [
            "catalog",
            "initial",
            "tool_review",
            "initial",
        ]
        assert s.compaction_plugin.snapshot()["requests"] == 4


def test_cancel_has_no_side_effect(tmp_path):
    llm = fake(
        final("", [tool_call("write_file", '{"path":"out.txt","content":"bad"}')]),
        "CANCEL",
    )
    with Session(
        tmp_path,
        llm,
        permission="workspace_write",
        harness_options=HarnessOptions(review_tools=True),
        self_verify=True,
        max_tool_calls=1,
    ) as s:
        r = s.ask("write")
        assert not (tmp_path / "out.txt").exists() and r.tool_budget["used"] == 0
        assert r.answer == "CANCEL"


def test_ceiling_and_scope(tmp_path):
    llm = fake("A", "B", "C")
    opts = HarnessOptions(
        skills=(Skill("labels", "report", "Use these labels."),),
        prompt="protocol",
        requests=1,
        tools="progressive",
        catalog_min=2,
    )
    with Session(
        tmp_path,
        llm,
        permission="read_only",
        harness_options=opts,
        harness_effort="high",
        verifier=lambda ctx: V.failed(issue="content"),
    ) as s:
        r = s.ask(TaskSpec("work", metadata={"family": "report", "decomposable": True}))
        assert r.steps == 1 and r.effort_trace["reason"] == "request_budget"
        assert "Use these labels." in str(llm.calls[0])
        assert "without commentary" in str(llm.calls[0])
        s.ask("new", harness_effort="off", harness_options=HarnessOptions())
        assert "Use these labels." not in str(llm.calls[1])


def test_escalation_and_truncation(tmp_path):
    cut = final("partial")
    cut["final"]["finish_reason"] = "length"
    llm = fake("bad", "bad again", "ok", cut, "ok")

    def verify(ctx):
        return (
            V.passed()
            if ctx.result.answer == "ok"
            else V.failed(issue="format", recovery="recoverable")
        )

    with Session(
        tmp_path, llm, verifier=verify, harness_effort="adaptive", thinking="disabled"
    ) as s:
        r = s.ask("resolve")
        assert r.effort_trace["active_level"] == "high" and r.answer == "ok"
        assert r.effort_trace["ledger"]["entries"][1]["prompt"] == "protocol"
        second = s.ask("again")
        assert second.answer == "ok" and second.effort_trace["repairs"] == 1
        assert second.effort_trace["ledger"]["entries"][1]["stage"] == "recover"


def test_catalog_blocks_unlisted_and_overflow(tmp_path):
    llm = fake('["glob"]', lookup())
    with Session(
        tmp_path,
        llm,
        permission="read_only",
        harness_options=HarnessOptions(tools="progressive", catalog_min=2),
    ) as s:
        r = s.ask("work")
        assert r.stop_reason == "unavailable_tool"
    llm = fake("never")
    with Session(
        tmp_path,
        llm,
        harness_options=HarnessOptions(context="fixed"),
        max_prompt_tokens=2000,
    ) as s:
        r = s.ask("work", max_tokens=2500)
        assert r.stop_reason == "context_budget" and not llm.calls


def test_review_gate_and_manual_override(tmp_path):
    llm = fake("first", "second", "third")
    options = HarnessOptions(review_profile=ReviewBenefit("x", "facts", 30, 4, 1, 500))
    with Session(
        tmp_path,
        llm,
        model="x",
        harness_options=options,
        verifier=lambda c: V.unverified(),
    ) as s:
        task = TaskSpec("check", metadata={"family": "facts"})
        assert s.ask(task).answer == "second"
        assert s.ask(task, self_verify=False).answer == "third"


def test_transport_retry_and_limit(tmp_path):
    from orchify._meter import note_retry

    llm = fake("ok")

    async def retry(data, nxt):
        note_retry()
        async for event in nxt(data):
            yield event

    llm.use(retry)
    with Session(tmp_path, llm, harness_options=HarnessOptions(requests=2)) as s:
        r = s.ask("try")
        assert r.effort_trace["ledger"]["requests"] == 2
        assert r.effort_trace["ledger"]["entries"][0]["status"] == "transport_error"
        r = s.ask("again", harness_options=HarnessOptions(requests=1))
        assert r.stop_reason == "request_budget" and len(llm.calls) == 1


def test_review_scope(tmp_path):
    task = TaskSpec("check", metadata={"family": "facts"})
    for protocol, limit in [("answer", 1), ("tool", 2)]:
        opts = HarnessOptions(
            review_profile=ReviewBenefit(
                "x", "facts", 30, 4, 1, 1, protocol=protocol, request_limit=limit
            ),
            requests=2,
        )
        with Session(
            tmp_path,
            fake("draft"),
            model="x",
            harness_options=opts,
            verifier=lambda c: V.unverified(),
        ) as s:
            r = s.ask(task)
            assert r.answer == "draft" and not r.effort_trace["self_reviews"]


def test_single_compaction(tmp_path):
    from orchify.harness.request_policy import RequestPolicy

    policy = RequestPolicy(10, 5)
    llm = fake("ok")
    llm.use(policy)
    with Session(tmp_path, llm, harness_effort="adaptive") as s:
        assert s.ask("Question").answer == "ok"
        assert not policy.ledger and s.compaction_plugin.snapshot()["requests"] == 1


def test_summary_settles_once():
    from orchify.harness.ledger import RunLedger

    ledger = RunLedger(HarnessOptions(), 5000, 512, "facts", None)
    ledger.begin("initial")
    parent = ledger.active

    async def run():
        async for _ in ledger.summary(
            fake("short"), messages=[dict(role="user", content="summarize")], model="x"
        ):
            pass

    asyncio.run(run())
    assert ledger.active is parent and ledger.attempts == 2
    from collections import Counter

    usage = Counter()
    ledger.settle_summaries(usage)
    ledger.settle_summaries(usage)
    assert usage["completion_tokens"] == 10 and usage["prompt_tokens"] == 30
    ledger.close()


def test_invalid_options():
    with pytest.raises(ValueError):
        HarnessOptions(requests=True)
    with pytest.raises(ValueError):
        HarnessOptions(tools="everything")


@pytest.mark.parametrize(
    "finish,reason", [("length", "length"), ("stop", "empty_review")]
)
def test_incomplete_review_never_executes(tmp_path, finish, reason):
    reply = final("")
    reply["final"]["finish_reason"] = finish
    llm = fake(
        final("", [tool_call("write_file", '{"path":"out","content":"bad"}')]), reply
    )
    opts = HarnessOptions(review_tools=True, budget=ReasoningBudget(700, 450))
    with Session(
        tmp_path,
        llm,
        permission="workspace_write",
        harness_options=opts,
        self_verify=True,
        max_tool_calls=1,
    ) as s:
        r = s.ask("write", max_tokens=512)
        assert r.stop_reason == reason and not (tmp_path / "out").exists()
        assert r.effort_trace["ledger"]["entries"][1]["output_cap"] == 240
        assert r.tool_budget["used"] == 0


def test_repair_cannot_replay_cancelled_write(tmp_path):
    write = final("", [tool_call("write_file", '{"path":"out","content":"bad"}')])
    llm = fake(write, "CANCEL", write)
    with Session(
        tmp_path,
        llm,
        permission="workspace_write",
        harness_effort="adaptive",
        self_verify=True,
        harness_options=HarnessOptions(review_tools=True),
        verifier=lambda c: V.failed(issue="format"),
        max_tool_calls=1,
    ) as s:
        r = s.ask("write")
        assert r.stop_reason == "unavailable_tool" and r.tool_budget["used"] == 0
        assert not (tmp_path / "out").exists()
        assert r.effort_trace["ledger"]["entries"][-1]["tools"] == 0
