"""General effort presets are independent of the model reasoning control."""
import pytest
from orchify.harness import Session, TaskSpec, VerificationResult as V
from orchify.testing import FakeLLM, final


@pytest.mark.parametrize('level,repairs', [('off',0),('low',1),('medium',2),('high',3)])
def test_named_repair_limits(tmp_path,level,repairs):
    llm=FakeLLM([[final(str(i))] for i in range(4)])
    def verify(ctx):
        return V.failed(issue='content',recovery='recoverable')
    with Session(tmp_path,llm,thinking='disabled',verifier=verify,harness_effort=level) as s:
        r=s.ask('estimate')
        assert r.steps==1+repairs and r.effort_trace['repairs']==repairs
        assert all(e['thinking']=='disabled' for e in r.effort_trace['decisions'])
        assert s.eval_record(r).metadata['effort_trace']['level']['resolved']==level


def test_adaptive_per_task_and_zero_tools(tmp_path):
    llm=FakeLLM([[final('ok')]])
    with Session(tmp_path,llm,harness_effort='adaptive',max_tool_calls=0,
                 verifier=lambda ctx: V.passed()) as s:
        assert s.ask('simple').effort_trace['level']['resolved']=='low'
        t=TaskSpec('compose',metadata={'decomposable':True})
        r=s.ask(t)
        assert r.effort_trace['level']['resolved']=='medium'
        assert r.effort_trace['plans']==['ok'] and r.tool_budget['used']==0
        complex_task=TaskSpec('compose',metadata={'decomposable':True},acceptance=('a','b'))
        assert s.ask(complex_task).effort_trace['level']['resolved']=='high'
        assert s.ask(complex_task,max_steps=1).effort_trace['level']['resolved']=='low'
        assert s.ask(complex_task,harness_effort='off').steps==1
        assert s.ask('next').effort_trace['level']['requested']=='adaptive'


def test_review_independent(tmp_path):
    llm=FakeLLM([[final('ok')]])
    with Session(tmp_path,llm,harness_effort='high',verifier=lambda ctx: V.unverified()) as s:
        assert s.ask('simple').steps==1
        assert s.ask('simple',harness_effort='off',self_verify=True).steps==2
        with pytest.raises(ValueError):
            s.ask('simple',harness_effort='extreme')
        assert s.ask('simple').steps==1


def test_bad_level(tmp_path):
    with pytest.raises(ValueError):
        Session(tmp_path,FakeLLM([]),harness_effort='invalid')
