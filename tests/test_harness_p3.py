import json
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness import (
    Provenance,
    ResearchWorkflow,
    Team,
    TeamError,
    VerificationResult,
    WorkspaceArtifactStore,
)
from orchify.workspace import Workspace
from orchify.harness.isolation import (
    MergeConflict,
    copy_isolated_workspace,
    merge_isolated_workspace,
    remove_worktree_isolated_workspace,
    snapshot_workspace,
    worktree_isolated_workspace,
)
from orchify.harness.profiles import ResearchProfile
from orchify.testing import FakeLLM, final, tool_call


class _FakeSearch:
    def search(self, query, *, limit):
        return []


class _FakeFetch:
    def fetch(self, url, *, timeout=None):
        raise AssertionError('the test should not fetch a URL')


def _repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir(parents=True)
    (root / 'readme.txt').write_text('hello\n', encoding='utf-8')
    return root


def _git_repo(tmp_path, name='git-repo'):
    if shutil.which('git') is None:
        pytest.skip('git is not installed')
    root = tmp_path / name
    root.mkdir(parents=True)
    (root / 'readme.txt').write_text('hello\n', encoding='utf-8')
    for args in (
        ['init', '-q'],
        ['-c', 'user.email=test@example.invalid',
         '-c', 'user.name=Orchify Test',
         '-c', 'commit.gpgsign=false', 'add', 'readme.txt'],
        ['-c', 'user.email=test@example.invalid',
         '-c', 'user.name=Orchify Test',
         '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'initial'],
    ):
        result = subprocess.run(
            ['git', '-C', str(root), *args],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr or result.stdout
    return root


def _git_worktrees(root):
    result = subprocess.run(
        ['git', '-C', str(root), 'worktree', 'list', '--porcelain'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return [
        line[len('worktree '):]
        for line in result.stdout.splitlines()
        if line.startswith('worktree ')
    ]


def test_isolation_merge_and_conflict(tmp_path):
    root = tmp_path / 'iso'
    root.mkdir()
    (root / 'a.txt').write_text('one', encoding='utf-8')
    (root / 'b.txt').write_text('old', encoding='utf-8')
    workspace = Workspace(str(root))
    baseline = snapshot_workspace(workspace)

    worker = copy_isolated_workspace(workspace, tmp_path / 'isolated')
    worker.write_text('a.txt', 'two')
    worker.write_text('sub/new.txt', 'new')
    changed = merge_isolated_workspace(workspace, baseline, worker)

    assert changed == ['a.txt', 'sub/new.txt']
    assert (root / 'a.txt').read_text(encoding='utf-8') == 'two'
    assert (root / 'sub' / 'new.txt').read_text(encoding='utf-8') == 'new'

    root2 = tmp_path / 'iso-conflict'
    root2.mkdir()
    (root2 / 'a.txt').write_text('one', encoding='utf-8')
    (root2 / 'b.txt').write_text('old', encoding='utf-8')
    workspace2 = Workspace(str(root2))
    baseline2 = snapshot_workspace(workspace2)
    worker2 = copy_isolated_workspace(workspace2, tmp_path / 'isolated-conflict')
    worker2.write_text('a.txt', 'worker-a')
    worker2.write_text('b.txt', 'worker-b')
    (root2 / 'b.txt').write_text('lead-b', encoding='utf-8')

    with pytest.raises(MergeConflict) as info:
        merge_isolated_workspace(workspace2, baseline2, worker2)
    assert info.value.paths == ['b.txt']
    assert (root2 / 'a.txt').read_text(encoding='utf-8') == 'one'
    assert (root2 / 'b.txt').read_text(encoding='utf-8') == 'lead-b'


def test_team_copy_isolation_merges_worker_changes(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'delegate',
            json.dumps({'role': 'worker', 'task': 'write worker.txt'}),
            call_id='del-1',
        )])],
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'worker.txt', 'content': 'from worker\n'}),
        )])],
        [final('worker done')],
        [final('lead done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-write',
        state_dir=str(tmp_path / 'state'),
        isolation='copy',
        worker_permission='workspace_write',
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        result = team.ask('have a worker write worker.txt')
        assert result.answer == 'lead done'
        assert (repo / 'worker.txt').read_text(encoding='utf-8') == 'from worker\n'
        assert len(team.results) == 1
        assert team.results[0].status == 'ok'
        assert team.results[0].changed_paths == ['worker.txt']
    finally:
        team.close()


def test_team_merge_verifier_records_and_passes(tmp_path):
    repo = _repo(tmp_path)
    seen = []

    def merge_verifier(context):
        seen.append(context)
        return VerificationResult.passed(verifier='merge-check')

    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'delegate',
            json.dumps({'role': 'worker', 'task': 'write worker.txt'}),
            call_id='del-merge',
        )])],
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'worker.txt', 'content': 'from worker\n'}),
        )])],
        [final('worker done')],
        [final('lead done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-merge-verify',
        state_dir=str(tmp_path / 'state'),
        isolation='copy',
        worker_permission='workspace_write',
        max_workers=1,
        compaction=False,
        prompt_cache=False,
        merge_verifier=merge_verifier,
        require_merge_verification=True,
    )
    try:
        result = team.ask('have a worker write worker.txt')
        assert result.answer == 'lead done'
        worker = team.results[0]
        assert worker.status == 'ok'
        assert worker.changed_paths == ['worker.txt']
        assert worker.merge_verification is not None
        assert worker.merge_verification.status == 'passed'
        assert seen[0].metadata['phase'] == 'merge'
        assert seen[0].metadata['role'] == 'worker'
        assert seen[0].metadata['changed_paths'] == ['worker.txt']
        assert seen[0].workspace.root == repo.resolve()
        record = team.eval_record()
        assert record.merge_verification is not None
        assert record.merge_verification['status'] == 'passed'
        assert record.merge_verification['verifier'] == 'merge-check'
    finally:
        team.close()


def test_team_merge_verifier_failure_marks_worker(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'delegate',
            json.dumps({'role': 'worker', 'task': 'write worker.txt'}),
            call_id='del-merge-fail',
        )])],
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'worker.txt', 'content': 'from worker\n'}),
        )])],
        [final('worker done')],
        [final('lead done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-merge-fail',
        state_dir=str(tmp_path / 'state'),
        isolation='copy',
        worker_permission='workspace_write',
        max_workers=1,
        compaction=False,
        prompt_cache=False,
        merge_verifier=lambda _context: VerificationResult.failed(
            verifier='merge-check',
            feedback='merged changes do not pass the checks',
        ),
        require_merge_verification=True,
    )
    try:
        team.ask('have a worker write worker.txt')
        worker = team.results[0]
        assert worker.status == 'merge_verification_failed'
        assert worker.changed_paths == ['worker.txt']
        assert worker.merge_verification is not None
        assert worker.merge_verification.status == 'failed'
        assert 'merged changes do not pass the checks' in worker.error
        assert (repo / 'worker.txt').exists()
    finally:
        team.close()


def test_worktree_isolation_mirrors_workspace_and_cleans_up(tmp_path):
    root = _git_repo(tmp_path)
    (root / 'readme.txt').write_text('dirty\n', encoding='utf-8')
    (root / 'notes.txt').write_text('untracked\n', encoding='utf-8')
    workspace = Workspace(str(root))
    baseline = snapshot_workspace(workspace)
    destination = tmp_path / 'wt-worker'
    worker = worktree_isolated_workspace(workspace, destination)
    try:
        assert (destination / '.git').is_file()
        assert worker.read_text('readme.txt') == 'dirty\n'
        assert worker.read_text('notes.txt') == 'untracked\n'
        worker.write_text('readme.txt', 'worker\n')
        worker.write_text('new.txt', 'new\n')
        changed = merge_isolated_workspace(workspace, baseline, worker)
        assert changed == ['new.txt', 'readme.txt']
        assert (root / 'readme.txt').read_text(encoding='utf-8') == 'worker\n'
        assert (root / 'new.txt').read_text(encoding='utf-8') == 'new\n'
    finally:
        remove_worktree_isolated_workspace(workspace, worker.root)
    assert not destination.exists()
    assert len(_git_worktrees(root)) == 1


def test_team_worktree_isolation_merges_worker_changes(tmp_path):
    repo = _git_repo(tmp_path, 'team-wt')
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'delegate',
            json.dumps({'role': 'worker', 'task': 'write worker.txt'}),
            call_id='del-wt',
        )])],
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'worker.txt', 'content': 'from worktree\n'}),
        )])],
        [final('worker done')],
        [final('lead done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-wt',
        state_dir=str(tmp_path / 'state-wt'),
        isolation='worktree',
        worker_permission='workspace_write',
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        result = team.ask('have a worker write worker.txt')
        assert result.answer == 'lead done'
        assert (repo / 'worker.txt').read_text(encoding='utf-8') == 'from worktree\n'
        assert len(team.results) == 1
        assert team.results[0].status == 'ok'
        assert team.results[0].changed_paths == ['worker.txt']
    finally:
        team.close()
    assert len(_git_worktrees(repo)) == 1


def test_research_team_worker_has_no_report_tool(tmp_path):
    repo = _repo(tmp_path)
    search = _FakeSearch()
    fetch = _FakeFetch()
    lead_profile = ResearchProfile(search, fetch)
    worker_profile = ResearchProfile(search, fetch, include_reports=False)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'save_report',
            json.dumps({'title': 'not allowed', 'content': 'no'}),
        )])],
        [final('worker done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-research',
        state_dir=str(tmp_path / 'state'),
        profile=lead_profile,
        permission=None,
        worker_profile=worker_profile,
        worker_permission=None,
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        result = team.delegate('worker', 'research something')
        assert result.status == 'ok'
        assert result.answer == 'worker done'
        assert len(llm.calls) == 2
        worker_messages = llm.calls[1]['messages']
        assert any(
            '[policy denied]' in str(message.get('content', ''))
            for message in worker_messages
        )
        assert 'save_report' not in str(worker_messages[0].get('content', ''))
        assert team.lead.artifacts.list('report') == []
    finally:
        team.close()


def _source_and_report(tmp_path):
    root = _repo(tmp_path)
    workspace = Workspace(str(root))
    artifacts = WorkspaceArtifactStore(workspace)
    source = artifacts.put(
        'source',
        'Alpha evidence.',
        provenance=Provenance(
            source='test',
            url='https://example.test/alpha',
            metadata={'title': 'Alpha'},
        ),
    )
    report = (
        '# Report\n\n## Summary\n'
        f'Alpha evidence [src:{source.id}].\n\n## Sources\n- [src:{source.id}]\n'
    )
    return workspace, source, report


def test_research_workflow_explicit_sections(tmp_path):
    workspace, source, report = _source_and_report(tmp_path)
    search = _FakeSearch()
    fetch = _FakeFetch()
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'save_note',
            json.dumps({'title': 'Note one', 'content': 'Alpha note'}),
        )])],
        [final('worker one done')],
        [final('', tool_calls=[tool_call(
            'save_note',
            json.dumps({'title': 'Note two', 'content': 'Alpha note two'}),
        )])],
        [final('worker two done')],
        [final('', tool_calls=[tool_call(
            'save_report',
            json.dumps({'title': 'Final report', 'content': report}),
        )])],
        [final('editor done')],
    ])
    with ResearchWorkflow(
        workspace,
        llm,
        search_provider=search,
        fetch_provider=fetch,
        max_workers=1,
        team_id='wf-test',
        state_dir=str(tmp_path / 'state'),
        compaction=False,
        prompt_cache=False,
    ) as workflow:
        result = workflow.run(
            'what is alpha?',
            sections=[
                {'title': 'One', 'brief': 'find alpha'},
                {'title': 'Two', 'brief': 'find more alpha'},
            ],
        )
        assert result.result.answer == 'editor done'
        assert result.plan_result is None
        assert result.sections == [
            {'title': 'One', 'brief': 'find alpha'},
            {'title': 'Two', 'brief': 'find more alpha'},
        ]
        assert [item.status for item in result.worker_results] == ['ok', 'ok']
        assert len(result.notes) == 2
        assert result.draft is not None
        assert result.report is not None
        assert result.report.provenance is not None
        assert (
            result.report.provenance.metadata.get('session_id')
            == workflow.team.lead.session_id
        )
        assert result.result.verification is not None
        assert result.result.verification.status == 'passed'
        assert len(workflow.artifacts.list('note')) == 2
        assert len(workflow.artifacts.list('report')) == 1
        payload = result.as_dict()
        assert payload['report']['id'] == result.report.id
        assert len(payload['worker_results']) == 2


def test_research_workflow_planner_and_missing_report(tmp_path):
    workspace, source, report = _source_and_report(tmp_path)
    search = _FakeSearch()
    fetch = _FakeFetch()

    plan_llm = FakeLLM([
        [final(json.dumps({
            'sections': [{'title': 'Alpha', 'brief': 'Find alpha evidence'}],
        }))],
        [final('', tool_calls=[tool_call(
            'save_note',
            json.dumps({'title': 'Alpha note', 'content': 'Alpha evidence'}),
        )])],
        [final('worker done')],
        [final('', tool_calls=[tool_call(
            'save_report',
            json.dumps({'title': 'Alpha report', 'content': report}),
        )])],
        [final('editor done')],
    ])
    with ResearchWorkflow(
        workspace,
        plan_llm,
        search_provider=search,
        fetch_provider=fetch,
        max_workers=1,
        team_id='wf-plan',
        state_dir=str(tmp_path / 'state-plan'),
        compaction=False,
        prompt_cache=False,
    ) as workflow:
        result = workflow.run('what is alpha?')
        assert result.plan_result is not None
        assert result.sections == [
            {'title': 'Alpha', 'brief': 'Find alpha evidence'},
        ]
        assert result.result.verification is not None
        assert result.result.verification.status == 'passed'
        assert result.report is not None

    missing_llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'save_note',
            json.dumps({'title': 'Alpha note', 'content': 'Alpha evidence'}),
        )])],
        [final('worker done')],
        [final('editor forgot the report')],
    ])
    workspace2, _, _ = _source_and_report(tmp_path / 'missing')
    with ResearchWorkflow(
        workspace2,
        missing_llm,
        search_provider=search,
        fetch_provider=fetch,
        max_workers=1,
        team_id='wf-missing',
        state_dir=str(tmp_path / 'state-missing'),
        compaction=False,
        prompt_cache=False,
    ) as workflow:
        result = workflow.run(
            'what is alpha?',
            sections=[{'title': 'Alpha', 'brief': 'Find alpha evidence'}],
        )
        assert result.report is None
        assert result.result.verification is not None
        assert result.result.verification.status == 'failed'
        assert {
            check.name for check in result.result.verification.checks
        } == {'workflow_report'}


def test_team_validation_for_isolation_and_permissions(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([[final('unused')]])
    with pytest.raises(TeamError):
        Team(repo, llm, worker_permission='workspace_write', isolation='none')
    with pytest.raises(TeamError):
        Team(repo, llm, isolation='invalid')
