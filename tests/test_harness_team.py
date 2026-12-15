import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness import Role, Team, TeamClosed, TeamError, WorkerResult
from orchify.testing import FakeLLM, final, tool_call


def _repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'readme.txt').write_text('hello\n', encoding='utf-8')
    return root


def test_team_lead_exposes_delegate_and_roles(tmp_path):
    llm = FakeLLM([[final('unused')]])
    team = Team(
        _repo(tmp_path),
        llm,
        team_id='team-a',
        state_dir=str(tmp_path / 'state'),
        roles=[Role('reviewer', description='Review code', max_steps=5)],
    )
    try:
        assert 'delegate' in team.lead.tool_names
        assert team.lead.agent.name.startswith('team-')
        assert 'reviewer' in team.lead.system_prompt
        assert team.role_map['reviewer'].max_steps == 5
    finally:
        team.close()


def test_team_worker_is_read_only(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'x.txt', 'content': 'nope'}),
        )])],
        [final('worker done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-ro',
        state_dir=str(tmp_path / 'state'),
        roles=[Role('worker', instructions='Only read the repository.')],
    )
    try:
        result = team.delegate('worker', 'inspect readme.txt')
        assert isinstance(result, WorkerResult)
        assert result.status == 'ok'
        assert result.answer == 'worker done'
        assert result.run_id
        assert not (repo / 'x.txt').exists()
        assert len(llm.calls) == 2
        assert 'read-only worker role' in llm.calls[0]['messages'][0]['content']
        second_messages = llm.calls[1]['messages']
        assert any(
            '[policy denied]' in str(message.get('content', ''))
            for message in second_messages
        )
        assert len(team.results) == 1
    finally:
        team.close()


def test_team_lead_can_delegate_end_to_end(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'delegate',
            json.dumps({'role': 'worker', 'task': 'inspect readme.txt'}),
            call_id='del-1',
        )])],
        [final('worker answer')],
        [final('lead answer')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-e2e',
        state_dir=str(tmp_path / 'team-state'),
    )
    try:
        result = team.ask('ask a worker to inspect the repository')
        assert result.answer == 'lead answer'
        assert result.stop_reason == 'answer'
        assert len(team.results) == 1
        assert team.results[0].answer == 'worker answer'
        assert len(llm.calls) == 3
        assert any(
            'worker answer' in str(message.get('content', ''))
            for message in llm.calls[2]['messages']
        )
        assert team.usage['total_tokens'] == 0
    finally:
        team.close()


def test_team_validation_and_limits(tmp_path):
    llm = FakeLLM([[final('ok')]])
    team = Team(
        _repo(tmp_path),
        llm,
        team_id='team-limits',
        state_dir=str(tmp_path / 'state'),
        max_worker_calls=1,
    )
    try:
        with pytest.raises(TeamError):
            team.delegate('missing', 'task')
        with pytest.raises(TeamError):
            team.delegate('worker', '   ')
        first = team.delegate('worker', 'first')
        assert first.status == 'ok'
        second = team.delegate('worker', 'second')
        assert second.status == 'limit'
    finally:
        team.close()

    with pytest.raises(TeamClosed):
        team.ask('after close')
    with pytest.raises(TeamClosed):
        team.delegate('worker', 'after close')


def test_team_budget_accounting(tmp_path):
    usage = {'total_tokens': 10, 'prompt_tokens': 6, 'completion_tokens': 4}
    llm = FakeLLM([
        [{'final': {'content': 'ok', 'reasoning': '', 'tool_calls': [], **usage}}],
    ])
    team = Team(
        _repo(tmp_path),
        llm,
        team_id='team-budget',
        state_dir=str(tmp_path / 'state'),
        budget_tokens=1000,
    )
    try:
        result = team.delegate('worker', 'inspect')
        assert result.status == 'ok'
        assert result.usage['total_tokens'] == 10
        assert team.usage['total_tokens'] == 10
        assert team.usage['limits']['tokens'] == 1000
    finally:
        team.close()
