from orchify.harness import EffortPolicy, Session, VerificationResult
from orchify.testing import FakeLLM, final, tool_call
import pytest


def check(ctx):
    if ctx.result.answer == 'done':
        return VerificationResult.passed()
    return VerificationResult.failed(feedback='check the version')


def test_update_and_repair(tmp_path):
    llm = FakeLLM([[final('read status')], [final('', [tool_call('glob','{"pattern":"*"}')])],
                   [final('check current')], [final('wrong')], [final('done')]])
    with Session(tmp_path, llm, verifier=check, max_tool_calls=2,
                 harness_effort=EffortPolicy(2, 2, True)) as s:
        r = s.ask('resolve')
        assert r.answer == 'done' and r.steps == 5
        assert r.effort_trace['plans'] == ['read status', 'check current']
        assert r.effort_trace['checks'] == ['failed','passed']
        assert 'check the version' in str(llm.calls[4])
        assert 'check current' in str(llm.calls[3])
        assert r.tool_budget['used'] == 1
        assert r.verification.status == 'passed'
        assert s.eval_record(r).metadata['effort_trace']['reason'] == 'verified'


@pytest.mark.parametrize('adaptive,steps,reason',[(True,2,'no_progress'),(False,4,'revision_limit')])
def test_stall(tmp_path,adaptive,steps,reason):
    llm = FakeLLM([[final('wrong')]])
    with Session(tmp_path,llm,verifier=check) as s:
        r=s.ask('resolve',harness_effort=EffortPolicy(0,3,adaptive))
        assert r.steps==steps and r.effort_trace['reason']==reason
        assert r.verification.status=='failed'
        assert s.ask('default').effort_trace is None


def test_step_limit_and_unknown(tmp_path):
    with Session(tmp_path,FakeLLM([[final('wrong')]]),verifier=check) as s:
        r=s.ask('resolve',max_steps=1,harness_effort=EffortPolicy(3,3,True))
        assert r.effort_trace['reason']=='step_limit' and not r.effort_trace['plans']
    with Session(tmp_path,FakeLLM([[final('wrong')]]),
                 verifier=lambda ctx: VerificationResult.unknown('offline')) as s:
        r=s.ask('test',harness_effort=EffortPolicy(revisions=2))
        assert r.steps==1 and r.verification.status=='unknown'


def test_plan_cannot_write(tmp_path):
    llm=FakeLLM([[final('',[tool_call('write_file','{"path":"bad","content":"x"}')])],
                 [final('done')]])
    with Session(tmp_path,llm,verifier=check) as s:
        r=s.ask('test',harness_effort=EffortPolicy(1,1,True))
        assert not (tmp_path/'bad').exists()
        assert r.steps==2 and r.verification.status=='passed'


def test_unverified_review_does_not_claim_success(tmp_path):
    llm = FakeLLM([[final('draft')], [final('revised')]])
    with Session(tmp_path, llm, verifier=lambda ctx: VerificationResult.unverified()) as s:
        r = s.ask('test', harness_effort=EffortPolicy(revisions=1))
        assert r.answer == 'revised'
        assert r.verification.status == 'unverified'
        assert r.effort_trace['checks'] == ['unverified', 'unverified']


def test_adaptive_zero_budget_and_per_ask_override(tmp_path):
    llm = FakeLLM([[final('done')], [final('done')]])
    with Session(tmp_path, llm, max_tool_calls=0, verifier=check,
                 harness_effort=EffortPolicy(2, 2, True)) as s:
        r = s.ask('resolve')
        assert not r.effort_trace['plans'] and r.steps == 1
        assert 'No tool slots' in str(llm.calls[0])
        s.ask('again', harness_effort=EffortPolicy())
        assert 'No tool slots' not in str(llm.calls[1])


def test_planning_consumes_budget(tmp_path):
    plan = final('plan')
    plan['final']['total_tokens'] = 50
    with Session(tmp_path, FakeLLM([[plan], [final('done')]]), budget_tokens=10) as s:
        r = s.ask('test', harness_effort=EffortPolicy(2, 2, True))
        assert r.stop_reason == 'budget'
        assert r.answer != 'plan' and r.usage['total_tokens'] == 50
