'''Opt-in live checks for the general harness using the project .env.

This talks to the provider configured by API_KEY / BASE_URL / MODEL_ID in
the project .env file.  It is intentionally not named ``test_*.py`` so the
offline pytest suite does not make network calls.

Run with:

    python tests/smoke_live_harness.py
'''

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchify.env import req_model, req_url
from orchify.harness import (
    CheckResult,
    FunctionVerifier,
    Role,
    Session,
    TaskSpec,
    Team,
    VerificationContext,
    VerificationResult,
)
from orchify.harness.profiles import CodingProfile


MODEL = req_model('gpt-4o')
EXPECTED_SESSION = 'LIVE_SESSION_OK'
EXPECTED_TEAM = 'LIVE_TEAM_OK'


def file_verifier(target: str, expected: str) -> FunctionVerifier:
    '''Build a deterministic check on one workspace file.'''

    def verify(context: VerificationContext) -> VerificationResult:
        try:
            content = context.workspace.read_text(target)
        except Exception as exc:
            return VerificationResult.failed(
                checks=(
                    CheckResult(
                        name='target-content',
                        status='failed',
                        detail=f'{type(exc).__name__}: {exc}',
                    ),
                ),
                verifier='live-file-check',
            )
        actual = content.strip()
        if actual == expected:
            return VerificationResult.passed(
                checks=(
                    CheckResult(
                        name='target-content',
                        status='passed',
                        detail=f'{target} contains {expected}',
                    ),
                ),
                verifier='live-file-check',
            )
        return VerificationResult.failed(
            checks=(
                CheckResult(
                    name='target-content',
                    status='failed',
                    detail=f'expected {expected!r}, got {actual!r}',
                ),
            ),
            verifier='live-file-check',
        )

    return FunctionVerifier(verify, name='live-file-check')


def print_result(label: str, result, elapsed: float) -> None:
    '''Print a compact result line without leaking credentials.'''
    verification = getattr(result, 'verification', None)
    status = verification.status if verification is not None else 'none'
    envelope = getattr(result, 'envelope', None)
    counts = envelope.claim_counts() if envelope is not None else {}
    usage = getattr(result, 'usage', {}) or {}
    print(f'  {label}: stop={getattr(result, "stop_reason", "")!r} '
          f'steps={getattr(result, "steps", 0)} verification={status} '
          f'tokens={usage.get("total_tokens", 0)} elapsed={elapsed:.1f}s '
          f'claims={counts}')
    print(f'  {label} answer: {getattr(result, "answer", "")[:160]!r}')


def test_session(workspace: Path) -> None:
    '''A real model edits one file through the coding Session.'''
    print('[1/2] single-agent Session')
    target = workspace / 'target.txt'
    target.write_text('before\n', encoding='utf-8')
    verifier = file_verifier('target.txt', EXPECTED_SESSION)
    prompt = (
        'Use the write_file tool to set the entire content of target.txt to '
        f'{EXPECTED_SESSION}. Then reply DONE.'
    )
    started = time.monotonic()
    with Session(
        workspace,
        model=MODEL,
        profile=CodingProfile(verifier=verifier),
        permission='workspace_write',
        max_steps=8,
    ) as session:
        result = session.ask(
            TaskSpec(goal=prompt, deliverable=f'target.txt contains {EXPECTED_SESSION}'),
            max_steps=8,
            timeout=120,
        )
    elapsed = time.monotonic() - started
    print_result('session', result, elapsed)
    actual = target.read_text(encoding='utf-8').strip()
    assert actual == EXPECTED_SESSION, f'file content is {actual!r}'
    assert result.verification is not None, 'session result has no verification'
    assert result.verification.status == 'passed', result.verification.as_dict()
    assert result.envelope is not None, 'session result has no envelope'
    print('  ok: file changed and deterministic verifier passed')


def test_team(workspace: Path) -> None:
    '''A real lead delegates an isolated write worker and verifies the merge.'''
    print('[2/2] Team with isolated write worker')
    target = workspace / 'target.txt'
    target.write_text('before\n', encoding='utf-8')
    verifier = file_verifier('target.txt', EXPECTED_TEAM)
    role = Role(
        'writer',
        description='Writes requested file changes in an isolated workspace.',
        instructions=(
            'You edit files in the isolated workspace. Follow the task '
            'exactly and reply DONE when finished.'
        ),
        max_steps=8,
    )
    lead_prompt = (
        "Call the delegate tool with role 'writer' and this task: "
        "'Use the write_file tool to set the entire content of target.txt to "
        f"{EXPECTED_TEAM}. Then reply DONE.'\n"
        'You have no write tools; the worker must make the change. After the '
        'worker returns, reply DONE.'
    )
    started = time.monotonic()
    with Team(
        workspace,
        model=MODEL,
        profile=CodingProfile(verifier=verifier),
        worker_profile=CodingProfile(verifier=verifier),
        permission='read_only',
        worker_permission='workspace_write',
        isolation='copy',
        require_worker_verification=True,
        merge_verifier=verifier,
        require_merge_verification=True,
        roles=[role],
        max_workers=1,
        max_steps=8,
        worker_timeout=120.0,
        instructions=(
            'You are the team lead. You have read-only tools. You cannot '
            'write or edit files yourself. You MUST delegate file edits to '
            "the 'writer' role with the delegate tool."
        ),
        name='live-team',
    ) as team:
        result = team.ask(lead_prompt, max_steps=8, timeout=120)
    elapsed = time.monotonic() - started
    print_result('lead', result, elapsed)
    workers = team.results
    for worker in workers:
        print(
            f'  worker: role={worker.role} status={worker.status} '
            f'changed={worker.changed_paths} '
            f'verification={worker.verification.status if worker.verification else None} '
            f'merge={worker.merge_verification.status if worker.merge_verification else None} '
            f'tokens={worker.usage.get("total_tokens", 0)}'
        )
    print(f'  team usage: {team.usage}')
    actual = target.read_text(encoding='utf-8').strip()
    assert workers, 'lead did not delegate to a worker'
    worker = workers[-1]
    assert worker.status == 'ok', worker.as_dict()
    assert worker.changed_paths == ['target.txt'], worker.changed_paths
    assert worker.verification is not None and worker.verification.status == 'passed'
    assert worker.merge_verification is not None and worker.merge_verification.status == 'passed'
    assert actual == EXPECTED_TEAM, f'file content is {actual!r}'
    assert result.verification is not None and result.verification.status == 'passed'
    assert result.envelope is not None
    print('  ok: worker verification, isolated merge, merge verification passed')


def main() -> int:
    '''Run the live harness checks and clean up temporary state.'''
    root = Path(tempfile.mkdtemp(prefix='orchify-live-harness-'))
    old_state = os.environ.get('ORCHIFY_HARNESS_STATE')
    os.environ['ORCHIFY_HARNESS_STATE'] = str(root / 'state')
    try:
        print(f'model={MODEL} base_url={req_url("(unset)")}')
        session_dir = root / 'session'
        session_dir.mkdir()
        test_session(session_dir)
        team_dir = root / 'team'
        team_dir.mkdir()
        test_team(team_dir)
    finally:
        if old_state is None:
            os.environ.pop('ORCHIFY_HARNESS_STATE', None)
        else:
            os.environ['ORCHIFY_HARNESS_STATE'] = old_state
        shutil.rmtree(root, ignore_errors=True)
    print('\nall live harness checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
