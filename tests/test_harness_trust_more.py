import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness import (
    Claim,
    CompositeVerifier,
    EvalRecord,
    FunctionVerifier,
    Provenance,
    ResearchWorkflow,
    ResearchWorkflowError,
    ResultEnvelope,
    TaskSpec,
    Team,
    TeamError,
    VerificationContext,
    VerificationRecord,
    VerificationResult,
    WorkerSpec,
    WorkspaceArtifactStore,
    calibrate_verifiers,
    merge_envelopes,
    schedule_verifications,
)
from orchify.workspace import Workspace
from orchify.harness.profiles import CodingProfile
from orchify.testing import FakeLLM, final, tool_call


def _context(tmp_path):
    root = tmp_path / 'context'
    root.mkdir()
    workspace = Workspace(str(root))
    return VerificationContext(
        task=TaskSpec('verify this'),
        workspace=workspace,
        artifacts=WorkspaceArtifactStore(workspace),
    )


def test_composite_verifier_is_conservative(tmp_path):
    context = _context(tmp_path)

    def ok(_context):
        return VerificationResult.passed(verifier='ok')

    def bad(_context):
        return VerificationResult.failed(verifier='bad')

    def boom(_context):
        raise RuntimeError('boom')

    def invalid(_context):
        return 'not a verification result'

    passed = FunctionVerifier(ok, name='ok')
    failed = FunctionVerifier(bad, name='bad')
    broken = FunctionVerifier(boom, name='broken')
    malformed = FunctionVerifier(invalid, name='malformed')

    assert CompositeVerifier([passed, failed]).verify(context).status == 'failed'
    assert (
        CompositeVerifier([passed, failed], mode='any').verify(context).status
        == 'passed'
    )
    assert CompositeVerifier([passed, broken]).verify(context).status == 'unknown'
    assert (
        CompositeVerifier([passed, broken], mode='any').verify(context).status
        == 'passed'
    )
    malformed_result = CompositeVerifier([malformed]).verify(context)
    assert malformed_result.status == 'unknown'
    assert 'invalid result' in malformed_result.feedback
    with pytest.raises(ValueError):
        CompositeVerifier([])
    with pytest.raises(ValueError):
        CompositeVerifier([passed], mode='majority')


def test_merge_envelopes_preserves_disagreement_without_majority(tmp_path):
    verified = ResultEnvelope(
        claims=(Claim('The sky is blue', id='claim-a', status='verified'),),
        verifications=(
            VerificationRecord(
                claim_id='claim-a',
                verifier='test-verifier',
                status='passed',
            ),
        ),
    )
    failed_one = ResultEnvelope(
        claims=(
            Claim('the  sky IS blue', id='claim-b', status='failed'),
        ),
    )
    failed_two = ResultEnvelope(
        claims=(
            Claim('The sky is blue', id='claim-c', status='failed'),
        ),
    )
    merged = merge_envelopes(
        [verified, failed_one, failed_two],
        answer='merged answer',
    )
    assert merged.answer == 'merged answer'
    assert {claim.status for claim in merged.claims} == {'contested'}
    conflicts = [
        item for item in merged.conflicts if item.kind == 'verification-status'
    ]
    assert len(conflicts) == 1
    assert set(conflicts[0].claim_ids) == {'claim-a', 'claim-b', 'claim-c'}
    assert merged.claim_counts()['contested'] == 3

    with pytest.raises(ValueError, match='claim id collision'):
        merge_envelopes([
            ResultEnvelope(claims=(Claim('one', id='dup'),)),
            ResultEnvelope(claims=(Claim('two', id='dup'),)),
        ])


def _repo(tmp_path, name='repo'):
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    return root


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
        f'Alpha evidence [src:{source.id}].\n\n'
        f'## Sources\n- [src:{source.id}]\n'
    )
    return workspace, source, report


class _FakeSearch:
    def search(self, query, *, limit):
        return []


class _FakeFetch:
    def fetch(self, url, *, timeout=None):
        raise AssertionError('the test should not fetch a URL')


def test_research_workflow_requires_section_notes(tmp_path):
    workspace, _source, _report = _source_and_report(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'save_note',
            json.dumps({'title': 'Alpha note', 'content': 'Alpha evidence'}),
        )])],
        [final('worker one done')],
        [final('worker two skipped its note')],
    ])
    with ResearchWorkflow(
        workspace,
        llm,
        search_provider=_FakeSearch(),
        fetch_provider=_FakeFetch(),
        max_workers=1,
        team_id='wf-gate',
        state_dir=str(tmp_path / 'state-gate'),
        compaction=False,
        prompt_cache=False,
    ) as workflow:
        with pytest.raises(ResearchWorkflowError, match='no note artifacts') as info:
            workflow.run(
                'what is alpha?',
                sections=[
                    {'title': 'Alpha', 'brief': 'find alpha'},
                    {'title': 'Beta', 'brief': 'find beta'},
                ],
            )
        assert 'Beta' in str(info.value)


def test_research_workflow_merges_envelopes(tmp_path):
    workspace, _source, report = _source_and_report(tmp_path)
    llm = FakeLLM([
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
        llm,
        search_provider=_FakeSearch(),
        fetch_provider=_FakeFetch(),
        max_workers=1,
        team_id='wf-envelope',
        state_dir=str(tmp_path / 'state-envelope'),
        compaction=False,
        prompt_cache=False,
    ) as workflow:
        result = workflow.run(
            'what is alpha?',
            sections=[{'title': 'Alpha', 'brief': 'find alpha'}],
        )
        assert result.envelope is not None
        assert result.envelope.answer == 'editor done'
        assert result.envelope.claim_counts()['verified'] >= 1
        assert result.as_dict()['envelope']['answer'] == 'editor done'
        result.envelope.validate()


def test_team_worker_spec_override_and_validation(tmp_path):
    repo = _repo(tmp_path)
    llm = FakeLLM([
        [final('', tool_calls=[tool_call(
            'write_file',
            json.dumps({'path': 'spec.txt', 'content': 'from spec\n'}),
        )])],
        [final('worker done')],
    ])
    team = Team(
        repo,
        llm,
        team_id='team-spec',
        state_dir=str(tmp_path / 'state-spec'),
        worker_specs={
            'worker': WorkerSpec(
                permission='workspace_write',
                isolation='copy',
                instructions='Keep it short.',
            ),
        },
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        result = team.delegate('worker', 'write spec.txt')
        assert result.status == 'ok'
        assert result.changed_paths == ['spec.txt']
    finally:
        team.close()
    assert (repo / 'spec.txt').read_text(encoding='utf-8') == 'from spec\n'

    with pytest.raises(TeamError):
        Team(
            repo,
            llm,
            worker_specs={
                'worker': WorkerSpec(permission='workspace_write'),
            },
        )


def test_team_verification_gate_and_eval_record(tmp_path):
    root = _repo(tmp_path)
    llm = FakeLLM([[final('checked')]])
    team = Team(
        root,
        llm,
        state_dir=str(tmp_path / 'state-unverified'),
        require_worker_verification=True,
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        result = team.delegate('worker', 'inspect')
        assert result.status == 'unverified'
        assert 'not verified' in result.error
        envelope = team.envelope
        assert envelope is not None
        assert envelope.answer == 'checked'
        assert envelope.claim_counts()['unverified'] >= 1
        record = team.eval_record()
        assert record is not None
        assert record.profile == 'team'
        assert record.claim_counts['unverified'] >= 1
        assert record.metadata['team_id'] == team.team_id
        assert team.cancel() is False
    finally:
        team.close()

    failing = CodingProfile(
        verifier=FunctionVerifier(
            lambda _context: VerificationResult.failed(
                'verification failed',
                verifier='bad-verifier',
            ),
            name='bad-verifier',
        )
    )
    fail_llm = FakeLLM([[final('checked')]])
    failed_team = Team(
        root,
        fail_llm,
        worker_profile=failing,
        state_dir=str(tmp_path / 'state-failed'),
        require_worker_verification=True,
        max_workers=1,
        compaction=False,
        prompt_cache=False,
    )
    try:
        failed = failed_team.delegate('worker', 'inspect')
        assert failed.status == 'verification_failed'
        assert failed.verification is not None
        assert failed.verification.status == 'failed'
    finally:
        failed_team.close()


def test_verifier_calibration_and_risk_cost_schedule():
    records = [
        EvalRecord(
            verification={'verifier': 'check', 'status': 'passed'},
            cost_usd=0.1,
        ),
        EvalRecord(
            verification={'verifier': 'check', 'status': 'failed'},
            cost_usd=0.3,
        ),
        EvalRecord(
            verification={'verifier': 'check', 'status': 'unknown'},
            cost_usd=0.2,
        ),
        EvalRecord(
            verification={'verifier': 'check', 'status': 'unverified'},
            cost_usd=1.0,
        ),
        EvalRecord(verification={'verifier': 'other', 'status': 'passed'}),
    ]
    calibration = calibrate_verifiers(records)
    check = calibration['check']
    assert check.samples == 4
    assert check.passed == 1
    assert check.failed == 1
    assert check.unknown == 1
    assert check.pass_rate == pytest.approx(0.25)
    assert check.avg_cost_usd == pytest.approx(0.4)
    assert calibration['other'].pass_rate == pytest.approx(1.0)

    claims = [
        Claim('High risk', id='claim-high', metadata={'risk': 0.9}),
        Claim('Low risk', id='claim-low', status='unknown',
              metadata={'risk': 'low'}),
        Claim('Already verified', id='claim-verified', status='verified'),
        Claim('Already failed', id='claim-failed', status='failed'),
    ]
    schedule = schedule_verifications(
        claims,
        verifier='check',
        cost_per_check=0.2,
        max_checks=2,
    )
    assert [item.claim_id for item in schedule.selected] == [
        'claim-high',
        'claim-low',
    ]
    assert schedule.selected[0].risk == pytest.approx(0.9)
    assert schedule.selected[1].risk == pytest.approx(0.3)

    budgeted = schedule_verifications(
        claims,
        verifier='check',
        cost_per_check=0.2,
        budget=0.15,
    )
    assert budgeted.selected == ()
    assert {item.claim_id for item in budgeted.skipped} == {
        'claim-high',
        'claim-low',
    }
    assert {item.reason for item in budgeted.skipped} == {'budget reached'}

    calibrated = schedule_verifications(
        claims,
        verifier='check',
        calibration=calibration,
    )
    assert calibrated.selected
    assert calibrated.selected[0].cost == pytest.approx(0.4)
