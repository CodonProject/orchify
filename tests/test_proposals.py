import asyncio
import pytest
from orchify.testing import FakeLLM, final, tool_call
from orchify.harness import ProposalHarness, ProposalPolicy, StabilityProfile

TOOLS=[{'type':'function','function':{'name':k,'description':k}} for k in ('a','b')]
DRAFT=final('',[tool_call('a','{}')])


def invoke(steps,**kwargs):
    llm=FakeLLM([[{'final':dict(s['final'],finish_reason='tool_calls' if s['final'].get('tool_calls') else 'stop')}] for s in steps])
    h=ProposalHarness(llm,'model',ProposalPolicy(**kwargs))
    return asyncio.run(h.propose([dict(role='user',content='task')],TOOLS,
        family='f',profile=StabilityProfile('model','f',20,2)))


def test_stability_scope_and_manual_override():
    p=StabilityProfile('m','f',20,2)
    assert p.review('m','f') and not p.review('other','f') and not p.review('m','g')
    assert not StabilityProfile('m','f',10,9).review('m','f')
    assert invoke([DRAFT],stability=True,self_verify=False)['review']=='off'
    assert invoke([DRAFT,DRAFT],self_verify=True)['review_transition']=='same_calls'


def test_catalog_and_caps():
    selector=final('',[tool_call('load_schemas','{"names":["a"]}')])
    r=invoke([selector,DRAFT],progressive=True,stability=True,max_requests=2)
    assert r['offers']==['a'] and r['review']=='budget'
    assert [s['stage'] for s in r['ledger']]==['catalog','draft']
    r=invoke([DRAFT],progressive=True,stability=True,max_requests=1)
    assert r['offers']==['a','b'] and r['review']=='budget'
    bad=final('',[tool_call('load_schemas','{"names":["bad"]}')])
    assert invoke([bad,DRAFT],progressive=True)['selection']=='fallback'


@pytest.mark.parametrize('text,kind',[('','empty'),('not applicable','text_only')])
def test_no_silent_reactivation(text,kind):
    r=invoke([DRAFT,final(text)],stability=True)
    assert not r['final']['calls'] and r['review_transition']==kind


def test_unavailable_revision():
    r=invoke([DRAFT,final('',[tool_call('no_such_tool','{}')])],stability=True)
    assert r['final']==r['draft'] and r['review_transition']=='invalid_review'



def test_explicit_protocol_controls():
    kept=invoke([DRAFT,final('KEEP')],self_verify=True,explicit_review=True)
    assert kept['review_transition']=='explicit_keep'
    assert kept['final']==kept['draft']
    cancelled=invoke([DRAFT,final('CANCEL')],self_verify=True,explicit_review=True)
    assert cancelled['review_transition']=='explicit_cancel'
    assert not cancelled['final']['calls']
    ambiguous=invoke([DRAFT,final('KEEP?')],self_verify=True,explicit_review=True)
    assert not ambiguous['final']['calls']


def test_benefit_policy():
    from orchify.harness import ReviewBenefit
    gate=ProposalPolicy(benefit=True)
    p=ReviewBenefit('m','f',20,3,2,49999)
    assert gate.needs_review('m','f',p)
    assert not gate.needs_review('m','g',p)
    assert not gate.needs_review('m','f',ReviewBenefit('m','f',20,3,2,50000))
    assert not gate.needs_review('m','f',ReviewBenefit('m','f',19,3,2,1))
    assert not ProposalPolicy(benefit=True,self_verify=False).needs_review('m','f',p)
    assert not ProposalPolicy(stability=True).needs_review('m','f',p)
    with pytest.raises(ValueError):
        ReviewBenefit('m','f',1,1,1,0)


def test_reused_proposal_validation():
    llm=FakeLLM([])
    h=ProposalHarness(llm,'model',ProposalPolicy(self_verify=True,explicit_review=True))
    with pytest.raises(ValueError):
        asyncio.run(h.propose([],TOOLS,prior_draft={'finish':'tool_calls','calls':[{'unknown':{}}]}))
    assert llm.calls==[]
