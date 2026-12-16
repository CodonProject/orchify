import asyncio
import json

import pytest
from orchify.harness.request_policy import RequestPolicy
from orchify.harness import Session
from orchify.llm import anthropic
from orchify.llm.base import LLMInterface, Response, FinalStatus
from research.bats.visibility import audit


def test_visibility():
    rows = list(audit())
    assert len(rows) == 48
    for row in rows:
        if row['arm'] in 'ACF' or row['location']==5:
            assert row['visible']
        if row['arm'] in 'CDEF':
            assert len({r['tools_hash'] for r in row['ledger']}) == 1


def test_window_guard():
    p = RequestPolicy(150, 40)
    with pytest.raises(ValueError, match='Estimated'):
        p.prepare(dict(messages=[dict(role='user',content='abc '*500)]))
    assert p.ledger[-1]['status']=='overflow'


def test_session(tmp_path):
    class Fake(LLMInterface):
        async def _core_request(self, **kwargs):
            assert 'without commentary' in kwargs['messages'][0]['content']
            yield Response(current_chunk=None, final_status=FinalStatus(
                content='ok',reasoning='',finish_reason='stop',cache_read_tokens=0),is_final=True)
    llm=Fake()
    policy=RequestPolicy(8192,512,prompt='protocol',stable=True,context='adaptive')
    llm.use(policy)
    with Session(tmp_path,llm,model='mock',compaction=False,permission='read_only') as s:
        assert s.ask('test',max_tokens=256).answer=='ok'
    assert policy.ledger[0]['read']==0 and policy.ledger[0]['write'] is None


def test_anthropic_usage(monkeypatch):
    async def stream(*args, **kwargs):
        usage=dict(input_tokens=30,cache_read_input_tokens=0,cache_creation_input_tokens=7)
        yield 'data: '+json.dumps(dict(type='message_start',message=dict(usage=usage)))
        yield 'data: '+json.dumps(dict(type='message_delta',delta=dict(stop_reason='end_turn'),
                                      usage=dict(output_tokens=2)))
    monkeypatch.setattr(anthropic,'stream_sse',stream)
    async def collect():
        llm=anthropic.AnthropicLLM(api_key='k')
        return [r async for r in llm._core_request(messages=[dict(role='user',content='hi')],model='mock')]
    f=asyncio.run(collect())[-1].final_status
    assert (f.prompt_tokens,f.cache_read_tokens,f.cache_write_tokens)==(37,0,7)
