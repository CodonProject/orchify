'''Verification contracts for general harness profiles.'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Tuple

from orchify.harness.artifacts import ArtifactRef, ArtifactStore
from orchify.harness.task import TaskSpec
from orchify.harness.workspace import Workspace


VERIFICATION_STATUSES = ('passed', 'failed', 'unknown', 'unverified')


@dataclass(frozen=True)
class CheckResult:
    '''One deterministic check performed by a verifier.'''

    name: str
    status: str
    detail: str = ''
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in VERIFICATION_STATUSES:
            raise ValueError(
                f'Invalid check status {self.status!r}; expected one of '
                f'{VERIFICATION_STATUSES}.'
            )
        object.__setattr__(self, 'name', str(self.name))
        object.__setattr__(self, 'detail', str(self.detail or ''))
        object.__setattr__(self, 'data', dict(self.data or {}))

    def as_dict(self) -> dict:
        '''Return a JSON-friendly representation.'''
        return {
            'name': self.name,
            'status': self.status,
            'detail': self.detail,
            'data': dict(self.data),
        }


@dataclass(frozen=True)
class VerificationResult:
    '''Outcome of verifying one task.

    ``passed`` means the checks were satisfied, not that every fact is true.
    '''

    status: str
    checks: Tuple[CheckResult, ...] = ()
    evidence: Tuple[ArtifactRef, ...] = ()
    feedback: str = ''
    verifier: str = ''
    issue: str = 'unspecified'
    recovery: str = 'unspecified'
    retry_after: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in VERIFICATION_STATUSES:
            raise ValueError(
                f'Invalid verification status {self.status!r}; expected one of '
                f'{VERIFICATION_STATUSES}.'
            )
        if self.issue not in ('unspecified', 'format', 'content', 'constraint', 'evidence', 'calculation', 'tool', 'context'):
            raise ValueError('invalid verification issue')
        if self.recovery not in ('unspecified', 'pending', 'terminal', 'recoverable'):
            raise ValueError('invalid recovery state')
        if type(self.retry_after) not in (int, float) or not 0 <= self.retry_after <= 60:
            raise ValueError('retry_after must be between 0 and 60 seconds')
        object.__setattr__(self, 'checks', tuple(self.checks or ()))
        object.__setattr__(self, 'evidence', tuple(self.evidence or ()))
        object.__setattr__(self, 'feedback', str(self.feedback or ''))
        object.__setattr__(self, 'verifier', str(self.verifier or ''))

    @classmethod
    def unverified(cls, reason: str = '', *, verifier: str = '') -> 'VerificationResult':
        '''Outcome used when the active profile has no verifier.'''
        return cls('unverified', feedback=reason, verifier=verifier)

    @classmethod
    def passed(
        cls,
        checks: Tuple[CheckResult, ...] = (),
        *,
        verifier: str = '',
        feedback: str = '',
        evidence: Tuple[ArtifactRef, ...] = (),
    ) -> 'VerificationResult':
        '''Outcome used when every required check passed.'''
        return cls(
            'passed',
            checks=tuple(checks),
            evidence=tuple(evidence),
            feedback=feedback,
            verifier=verifier,
        )

    @classmethod
    def failed(
        cls,
        checks: Tuple[CheckResult, ...] = (),
        *,
        verifier: str = '',
        feedback: str = '',
        evidence: Tuple[ArtifactRef, ...] = (),
        issue: str = 'unspecified',
        recovery: str = 'unspecified',
        retry_after: float = 0.0,
    ) -> 'VerificationResult':
        '''Outcome used when at least one required check failed.'''
        return cls(
            'failed', issue=issue, recovery=recovery, retry_after=retry_after,
            checks=tuple(checks),
            evidence=tuple(evidence),
            feedback=feedback,
            verifier=verifier,
        )

    @classmethod
    def unknown(
        cls,
        feedback: str = '',
        *,
        verifier: str = '',
        checks: Tuple[CheckResult, ...] = (),
    ) -> 'VerificationResult':
        '''Outcome used when verification could not reach a conclusion.'''
        return cls(
            'unknown',
            checks=tuple(checks),
            feedback=feedback,
            verifier=verifier,
        )

    def as_dict(self) -> dict:
        '''Return a JSON-friendly representation.'''
        return {
            'status': self.status,
            'checks': [check.as_dict() for check in self.checks],
            'evidence': [item.as_dict() for item in self.evidence],
            'feedback': self.feedback,
            'verifier': self.verifier,
            **({'issue': self.issue} if self.issue != 'unspecified' else {}),
            **({'recovery': self.recovery} if self.recovery != 'unspecified' else {}),
            **({'retry_after': self.retry_after} if self.retry_after else {}),
        }


@dataclass
class VerificationContext:
    '''Everything a verifier may inspect after a run finishes.'''

    task: TaskSpec
    workspace: Workspace
    artifacts: ArtifactStore
    result: Optional[Any] = None
    session_id: str = ''
    run_id: str = ''
    profile: str = ''
    profile_version: str = ''
    metadata: Mapping[str, Any] = field(default_factory=dict)


class Verifier(Protocol):
    '''Deterministic completion check supplied by a profile.'''

    name: str

    def verify(self, context: VerificationContext) -> VerificationResult:
        '''Return the verification outcome for one completed run.'''


class FunctionVerifier:
    '''Adapter for a plain callable implementing the verifier contract.'''

    def __init__(
        self,
        func: Callable[[VerificationContext], VerificationResult],
        *,
        name: str = 'function',
    ) -> None:
        self.func = func
        self.name = name

    def verify(self, context: VerificationContext) -> VerificationResult:
        '''Call the wrapped function.'''
        return self.func(context)


class CompositeVerifier:
    '''Combine multiple deterministic verifiers without upgrading a status.'''

    def __init__(
        self,
        verifiers: Iterable[Verifier],
        *,
        mode: str = 'all',
        name: str = 'composite',
    ) -> None:
        self.verifiers = tuple(verifiers)
        if not self.verifiers:
            raise ValueError('CompositeVerifier needs at least one verifier')
        if mode not in ('all', 'any'):
            raise ValueError("mode must be 'all' or 'any'")
        self.mode = mode
        self.name = name

    def verify(self, context: VerificationContext) -> VerificationResult:
        '''Run every verifier and aggregate outcomes conservatively.'''
        outcomes: list = []
        for verifier in self.verifiers:
            verifier_name = str(getattr(verifier, 'name', '') or '')
            try:
                outcome = verifier.verify(context)
            except Exception as exc:
                outcome = VerificationResult.unknown(
                    f'verifier {verifier_name or "?"} failed: '
                    f'{type(exc).__name__}: {exc}',
                    verifier=verifier_name,
                )
            if not isinstance(outcome, VerificationResult):
                outcome = VerificationResult.unknown(
                    f'verifier {verifier_name or "?"} returned an invalid result',
                    verifier=verifier_name,
                )
            outcomes.append(outcome)
        checks = tuple(check for outcome in outcomes for check in outcome.checks)
        evidence: list = []
        seen_evidence = set()
        for outcome in outcomes:
            for item in outcome.evidence:
                key = (item.id, item.artifact_id)
                if key in seen_evidence:
                    continue
                seen_evidence.add(key)
                evidence.append(item)
        statuses = [outcome.status for outcome in outcomes]
        if self.mode == 'all':
            if all(status == 'passed' for status in statuses):
                status = 'passed'
            elif any(status == 'failed' for status in statuses):
                status = 'failed'
            elif any(status == 'unknown' for status in statuses):
                status = 'unknown'
            else:
                status = 'unverified'
        else:
            if any(status == 'passed' for status in statuses):
                status = 'passed'
            elif all(status == 'failed' for status in statuses):
                status = 'failed'
            elif any(status == 'unknown' for status in statuses):
                status = 'unknown'
            else:
                status = 'unverified'
        feedback = '; '.join(
            f'{outcome.verifier or "verifier"}: {outcome.status}'
            + (f' ({outcome.feedback})' if outcome.feedback else '')
            for outcome in outcomes
        )
        return VerificationResult(
            status,
            checks=checks,
            evidence=tuple(evidence),
            feedback=feedback,
            verifier=self.name,
        )
