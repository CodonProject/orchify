import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify import Tool
from orchify.harness import (
    PermissionPolicy,
    PermissionRule,
    Session,
    SessionBusy,
    SessionClosed,
    SessionError,
)
from orchify.workspace import Workspace
from orchify.testing import FakeLLM, final, tool_call


def _root(tmp_path):
    '''Create a fresh workspace root.'''
    root = tmp_path / 'repo'
    root.mkdir()
    return root


def _session(tmp_path, llm, **kwargs):
    '''Build a session whose state lives outside the workspace.'''
    defaults = {
        'state_dir': tmp_path / 'state',
        'compaction': False,
        'prompt_cache': False,
    }
    defaults.update(kwargs)
    return Session(tmp_path / 'repo', llm, **defaults)


def test_session_ask_persists_checkpoints_and_events(tmp_path):
    '''One ask returns a structured result and writes run state.'''
    root = _root(tmp_path)
    llm = FakeLLM([[final('hello')]])
    with _session(tmp_path, llm, session_id='simple') as session:
        result = session.ask('say hello')
        assert result.answer == 'hello'
        assert str(result) == 'hello'
        assert result.stop_reason == 'answer'
        assert result.steps >= 1
        assert result.run_id
        assert result.as_dict()['status'] == 'ok'
        run_id = result.run_id
        assert run_id in session.checkpoint_store.runs()
        assert session.last_result is result
    assert (tmp_path / 'state' / 'runs').is_dir()
    assert any((tmp_path / 'state' / 'runs').glob('*.jsonl'))
    assert (tmp_path / 'state' / 'checkpoints').is_dir()


def test_session_permission_presets_filter_exposed_tools(tmp_path):
    '''Presets and allow_tools only expose tools the policy may allow.'''
    _root(tmp_path)
    extra = Tool(func=lambda text: f'extra:{text}', name='extra',
                 description='Extra test tool')

    llm = FakeLLM([[final('ok')]])
    with _session(tmp_path, llm, session_id='readonly',
                  permission='read_only') as session:
        assert set(session.tool_names) == {'read_file', 'glob', 'grep'}
        assert not session.permission_policy.may_use('write_file')
        assert 'extra' not in session.tool_names

    with _session(tmp_path, llm, session_id='extras', permission='read_only',
                  extra_tools=[extra], allow_tools=['extra']) as session:
        assert 'extra' in session.tool_names
        assert 'run_command' not in session.tool_names

    with _session(tmp_path, llm, session_id='write',
                  permission='workspace_write') as session:
        assert {'read_file', 'write_file', 'edit_file', 'glob', 'grep'} <= set(session.tool_names)
        assert 'run_command' not in session.tool_names

    with _session(tmp_path, llm, session_id='full',
                  permission='full_access') as session:
        assert 'run_command' in session.tool_names
        assert 'extra' not in session.tool_names  # not attached to this session

    with pytest.raises(SessionError):
        _session(tmp_path, llm, session_id='bad', permission='read_only',
                 allow_tools=['run_command'])


def test_session_tool_call_compaction_pins_and_custom_policy(tmp_path):
    '''The Agent executes harness tools and the compaction plugin is attached.'''
    root = _root(tmp_path)
    llm = FakeLLM([
        [final('', [tool_call('write_file', '{"path": "note.txt", "content": "hello"}')])],
        [final('done')],
    ])
    with _session(tmp_path, llm, session_id='tools', permission='workspace_write',
                  compaction=True, max_prompt_tokens=200000,
                  keep_recent=1, model='gpt-4o') as session:
        result = session.ask('write the note')
        assert result.answer == 'done'
        assert (root / 'note.txt').read_text(encoding='utf-8') == 'hello'
        assert result.steps == 2
        assert any(message.get('role') == 'tool' for message in llm.calls[1]['messages'])
        pin = 'write the note'
        plugin = session.compaction_plugin
        assert plugin is not None
        assert plugin.pins['task'] == pin
        assert 'permissions' in plugin.pins
        assert plugin.id in session.agent.enabled_plugins
        assert plugin.scope == f'agent:{session.agent_name}'

    ws = Workspace(root)
    policy = PermissionPolicy(
        ws,
        [
            PermissionRule(['read_file', 'glob'], 'allow'),
            PermissionRule(['write_file'], 'deny', reason='no writes'),
        ],
        default='deny',
    )
    llm2 = FakeLLM([[final('ok')]])
    with Session(root, llm2, state_dir=tmp_path / 'state-custom',
                 permission_policy=policy, compaction=False,
                 prompt_cache=False, session_id='custom') as session:
        assert session.permission == 'custom'
        assert set(session.tool_names) == {'read_file', 'glob'}
        assert session.ask('read').answer == 'ok'


def test_session_approval_requires_handler_and_honours_approver(tmp_path):
    '''Ask decisions reject without an approver and run when approved.'''
    root = _root(tmp_path)
    (root / 'a.txt').write_text('alpha\n', encoding='utf-8')
    workspace = Workspace(root)
    policy = PermissionPolicy(
        workspace,
        [PermissionRule(['read_file'], 'ask', reason='reading requires approval')],
        default='deny',
    )
    script = [
        [final('', [tool_call('read_file', '{"path": "a.txt"}')])],
        [final('done')],
    ]

    llm = FakeLLM(script)
    with Session(root, llm, state_dir=tmp_path / 'state-deny',
                 permission_policy=policy, compaction=False,
                 prompt_cache=False, session_id='deny') as session:
        result = session.ask('read it', timeout=5.0)
        assert result.answer == 'done'
        results = [m.get('content', '') for m in llm.calls[1]['messages']
                   if m.get('role') == 'tool']
        assert any('approval denied' in str(text) for text in results), results

    captured = []

    def approve(request):
        captured.append(request)
        return True

    llm2 = FakeLLM(script)
    with Session(root, llm2, state_dir=tmp_path / 'state-allow',
                 permission_policy=policy, compaction=False,
                 prompt_cache=False, session_id='allow', approver=approve) as session:
        result = session.ask('read it', timeout=5.0)
        assert result.answer == 'done'
        assert captured and captured[0].tool_name == 'read_file'
        assert not captured[0].is_question
        results = [m.get('content', '') for m in llm2.calls[1]['messages']
                   if m.get('role') == 'tool']
        assert any('alpha' in str(text) for text in results), results


def test_session_resume_restores_completed_messages(tmp_path):
    '''Resume restores the newest completed-step checkpoint and keeps prompt current.'''
    root = _root(tmp_path)
    state = tmp_path / 'state-resume'
    llm = FakeLLM([
        [final('', [tool_call('write_file', '{"path": "r.txt", "content": "saved"}')])],
        [final('first answer')],
    ])
    with Session(root, llm, state_dir=state, compaction=False,
                 prompt_cache=False, session_id='resume') as session:
        assert session.ask('first task', timeout=5.0).answer == 'first answer'
        first_system = session.system_prompt
    assert (root / 'r.txt').read_text(encoding='utf-8') == 'saved'

    llm2 = FakeLLM([[final('second answer')]])
    with Session(root, llm2, state_dir=state, compaction=False,
                 prompt_cache=False, session_id='resume', resume=True) as session:
        assert session.ask('second task', timeout=5.0).answer == 'second answer'
        messages = llm2.calls[0]['messages']
        assert any(m.get('role') == 'system' and m.get('content') == session.system_prompt
                   for m in messages)
        assert session.system_prompt == first_system
        assert any(m.get('role') == 'tool' and 'Wrote 5 characters' in str(m.get('content'))
                   for m in messages)
        assert any(m.get('role') == 'assistant' and 'first answer' in str(m.get('content'))
                   for m in messages)

    with pytest.raises(SessionError):
        Session(root, FakeLLM(), state_dir=tmp_path / 'empty-state', compaction=False,
                session_id='missing-resume', resume=True)


def test_session_busy_closed_and_state_dir_protection(tmp_path):
    '''Lifecycle errors are explicit and a state dir inside the workspace is blocked.'''
    root = _root(tmp_path)
    workspace = Workspace(root)
    with pytest.raises(SessionError, match='inside the workspace'):
        Session(workspace, FakeLLM(), state_dir=root / '.state', compaction=False)
    with pytest.raises(ValueError):
        Session(root, FakeLLM(), state_dir=tmp_path / 'state',
                resume=True, checkpoints=False)

    llm = FakeLLM([[{'content': 'slow', 'delay': 0.5}, final('done')]])
    session = _session(tmp_path, llm, session_id='busy')
    errors = []

    def run():
        try:
            session.ask('slow', timeout=5.0)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.1)
    try:
        with pytest.raises(SessionBusy):
            session.ask('overlap')
    finally:
        thread.join(timeout=10.0)
        session.close()
    assert thread.is_alive() is False
    assert not errors
    with pytest.raises(SessionClosed):
        session.ask('after close')
    session.close()


def test_session_tool_owner_is_not_exposed_under_lower_permissions(tmp_path):
    '''A Tool whose calls are always denied is filtered out at session creation.'''
    root = _root(tmp_path)
    forbidden = Tool(func=lambda x: x, name='forbidden', description='Never allowed')
    ws = Workspace(root)
    policy = PermissionPolicy(ws, [PermissionRule(['forbidden'], 'deny')])
    llm = FakeLLM([[final('ok')]])
    with Session(root, llm, state_dir=tmp_path / 'state-filter',
                 permission_policy=policy, extra_tools=[forbidden],
                 compaction=False, prompt_cache=False, session_id='filter') as session:
        assert session.tool_names == []
        assert session.ask('x').answer == 'ok'


def test_session_tool_budget_parallel_reset_and_override(tmp_path):
    root = _root(tmp_path)
    calls = [tool_call('write_file', '{"path":"%s","content":"ok"}' % name, name)
             for name in ('first', 'second')]
    llm = FakeLLM([[final('', calls)], [final('done')],
                   [final('', calls[1:])], [final('blocked')],
                   [final('', calls[1:])], [final('reset')]])
    offered = []

    async def capture_tools(data, downstream):
        offered.append(data.get('tools'))
        async for event in downstream(data):
            yield event

    llm.use(capture_tools)
    with _session(tmp_path, llm, max_tool_calls=1, show_tool_budget=True) as s:
        result = s.ask('write twice')
        assert (root / 'first').exists() and not (root / 'second').exists()
        assert result.tool_budget == dict(limit=1, used=1, remaining=0, rejected=1, notify=True)
        assert s.eval_record(result).metadata['tool_budget'] == result.tool_budget
        assert 'remaining: 1 of 1' in str(llm.calls[0])
        assert 'remaining: 0 of 1' in str(llm.calls[1])
        assert 'budget exhausted' in str(llm.calls[1])
        blocked = s.ask('skip', max_tool_calls=0, show_tool_budget=False)
        assert blocked.tool_budget['rejected'] == 1
        assert offered[0]
        assert offered[1] is None
        assert offered[2] is None
        assert 'Tool calls remaining:' not in str(llm.calls[2])
        assert not (root / 'second').exists()
        assert s.ask('again').tool_budget['used'] == 1
        assert (root / 'second').exists()


@pytest.mark.parametrize('limit', [-1, True, 1.5])
def test_invalid_tool_budget(tmp_path, limit):
    _root(tmp_path)
    with _session(tmp_path, FakeLLM([[final('ok')]])) as s:
        with pytest.raises(ValueError, match='max_tool_calls'):
            s.ask('bad', max_tool_calls=limit)
        assert s.ask('default').tool_budget is None
