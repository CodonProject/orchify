from types import SimpleNamespace
import pytest
from orchify.harness import ToolProfile, EffortPolicy, Session, TaskSpec
from orchify.testing import FakeLLM, final


def test_paired_tool_profile():
    trials=[(str(i), arm, True, int(not arm), 100) for i in range(4) for arm in (True,False)]
    p=ToolProfile.calibrate('m','lookup',1,('read_file',),trials)
    assert p.focused and p.pairs==4
    assert EffortPolicy.auto(tool_profile=p).tool_profile==p
    trials[0]=('0',True,False,0,50)
    assert not ToolProfile.calibrate('m','lookup',1,(),trials).focused
    with pytest.raises(ValueError):
        ToolProfile.calibrate('m','lookup',1,(),trials[:-1])
    with pytest.raises(ValueError):
        ToolProfile.calibrate('m','lookup',1,(),trials+trials)


def test_never_add_tools_or_change_scope():
    p=ToolProfile('m','file',1,('read_file',),True)
    tools=[dict(function=dict(name='grep'))]
    budget=SimpleNamespace(limit=1)
    assert p.select(tools,'m','file',budget) is None
    assert p.select(None,'m','file',budget) is None
    assert p.select(tools,'other','file',budget)==tools
    assert p.select(tools,'m','other',budget)==tools
    assert p.select(tools,'m','file',SimpleNamespace(limit=2))==tools


def test_session_scope_reset(tmp_path):
    llm=FakeLLM([[final('ok')],[final('ok')]])
    seen=[]
    async def capture(data,downstream):
        seen.append([t['function']['name'] for t in data.get('tools') or []])
        async for event in downstream(data):
            yield event
    llm.use(capture)
    policy=EffortPolicy(tool_profile=ToolProfile('mock','inline',1,(),True))
    with Session(tmp_path,llm,permission='read_only',model='mock',max_tool_calls=1,
                 harness_effort=policy) as s:
        s.ask(TaskSpec('first',metadata={'family':'inline'}))
        s.ask(TaskSpec('second',metadata={'family':'file'}))
    assert seen[0]==[] and 'read_file' in seen[1]
