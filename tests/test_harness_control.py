"""Policy regression tests, including independent review and evidence readiness."""
import pytest
from orchify.harness import (EffortController, EffortPolicy, ReasoningBudget,
                             Session, TaskSpec, VerificationResult as V)
from orchify.testing import FakeLLM, final


class Recorder(FakeLLM):
    def __init__(self, *texts):
        super().__init__([[final(t)] for t in texts])
        self.params = []

    async def _core_request(self, **kwargs):
        self.params.append(kwargs)
        async for part in super()._core_request(**kwargs):
            yield part


def test_self_verify_standalone_override(tmp_path):
    model = Recorder('draft', 'checked', 'direct')
    with Session(tmp_path, model, verifier=lambda ctx: V.unverified(), self_verify=True) as s:
        first = s.ask('question')
        assert first.answer == 'checked'
        assert first.effort_trace['self_reviews'] == 1
        assert first.verification.status == 'unverified'
        second = s.ask('next', self_verify=False)
        assert second.answer == 'direct' and second.steps == 1


def test_auto_routing_and_parser(tmp_path):
    model = Recorder('explanation\nAB','CD')
    observed = []
    def verify(ctx):
        observed.append(ctx.result.answer)
        return V.passed() if ctx.result.answer=='CD' else V.failed(issue='content')
    with Session(tmp_path, model, thinking='disabled', verifier=verify,
                 harness_effort=EffortPolicy.auto()) as s:
        r = s.ask('best pair',answer_normalizer=lambda text:text.splitlines()[-1])
    assert observed == ['AB','CD']
    assert r.effort_trace['normalized']==1
    assert [k['thinking'] for k in model.params]==['disabled','enabled']
    assert r.effort_trace['self_reviews']==0
    assert r.verification.status=='passed'


@pytest.mark.parametrize('kind,expected',[('format','disabled'),('constraint','enabled')])
def test_routing(tmp_path,kind,expected):
    model = Recorder('bad','fixed')
    with Session(tmp_path,model,verifier=lambda c: V.failed(issue=kind)) as s:
        s.ask('case',harness_effort=EffortPolicy.auto(revisions=1))
    assert model.params[1]['thinking']==expected


def test_recovery_pending(tmp_path):
    outcomes=iter([V.failed(recovery='pending',retry_after=0.001)]*3+
                  [V.failed(issue='evidence',recovery='recoverable'),V.passed()])
    with Session(tmp_path,Recorder('UNKNOWN','1234'),verifier=lambda c: next(outcomes)) as s:
        r=s.ask('test',harness_effort=EffortPolicy.auto(plan_updates=0))
        assert r.steps==2 and r.effort_trace['polls']==3
        assert r.verification.status=='passed'


@pytest.mark.parametrize('state,count,reason',[
    ('terminal',1,'terminal'),('pending',1,'poll_limit'),('recoverable',4,'revision_limit')])
def test_recovery_bounded(tmp_path,state,count,reason):
    with Session(tmp_path,Recorder('UNKNOWN'),verifier=lambda c: V.failed(recovery=state)) as s:
        r=s.ask('test',harness_effort=EffortPolicy.auto())
        assert r.steps==count and r.effort_trace['reason']==reason
        assert r.verification.status=='failed'


def test_reserve_and_no_implicit_splitting(tmp_path):
    model=Recorder('plan','answer')
    model.script[0][0]['final']['completion_tokens']=100
    with Session(tmp_path,model,harness_effort=EffortPolicy.auto(output_tokens=700)) as s:
        r=s.ask(TaskSpec('test',metadata={'decomposable':True}))
    assert [p['max_tokens'] for p in model.params]==[188,600]
    assert r.effort_trace['plans']==['plan']
    ctl=EffortController(EffortPolicy.auto(answer_reserve=768),True)
    assert ctl.allocate(1024,256)==[768]
    assert ctl.allocate(2048,256)==[768,768]
    assert EffortController(EffortPolicy.auto()).allocate(2048,256)==[1792]


def test_budget_no_increase(tmp_path):
    model=Recorder('bad','next')
    model.script[0][0]['final']['completion_tokens']=20
    with Session(tmp_path,model,verifier=lambda ctx: V.failed(issue='content')) as s:
        r=s.ask('test',max_tokens=20,harness_effort=EffortPolicy.auto(output_tokens=20,answer_reserve=10))
    assert len(model.params)==1 and r.stop_reason=='output_budget'
    assert r.verification.status=='failed'
    with pytest.raises(ValueError):
        ReasoningBudget(5,10)


def test_calibration_scoped_and_paired(tmp_path):
    from orchify.harness import CapabilityProfile, Trial
    trials = [Trial(str(i), flag, False, True, flag, 100) for flag in (False, True)
              for i in range(4)]
    profile = CapabilityProfile.calibrate('test-model', 'logic', 1024, trials)
    assert profile.thinking and profile.samples == 4
    with pytest.raises(ValueError):
        CapabilityProfile.calibrate('test-model','logic',1024,trials[:-1])
    with pytest.raises(ValueError):
        CapabilityProfile.calibrate('test-model','logic',1024,trials+trials[:1])
    policy = EffortPolicy.auto(output_tokens=1024, capability=profile)
    llm=Recorder('ok')
    with Session(tmp_path,llm,model='test-model',harness_effort=policy) as session:
        for family,override,expected in [('logic','auto','enabled'),('other','auto','auto'),
                                          ('logic','disabled','disabled')]:
            session.ask(TaskSpec('task',metadata={'family':family}),thinking=override)
            assert llm.params[-1]['thinking']==expected
    assert EffortController(policy,True,model='other',family='logic').strategy(1024,256)==('auto',[768])
    with pytest.raises(ValueError):
        EffortController(EffortPolicy()).strategy(10,20)


def test_external_pass_prevents_review(tmp_path):
    llm=Recorder('ok')
    with Session(tmp_path,llm,self_verify=True,verifier=lambda ctx: V.passed()) as s:
        result=s.ask('test')
    assert len(llm.calls)==1
    assert result.effort_trace['self_reviews']==0


def test_budget_precedence(tmp_path):
    llm=Recorder('ok')
    with Session(tmp_path,llm,extra_data={'max_tokens':5000}) as s:
        s.ask('test',harness_effort=EffortPolicy.auto(output_tokens=600),max_tokens=400)
    assert llm.params[0]['max_tokens']==400
    assert 'max_tokens' not in llm.params[0]['extra_data']
