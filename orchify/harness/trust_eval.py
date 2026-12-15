'''Evaluation and red-team baseline for result trust.

This module scores :class:`ResultEnvelope` objects against explicit ground-truth
labels.  It is deliberately offline and deterministic: the caller supplies the
system under test, and the synthesis of claims is not performed here.  The
default cases are synthetic regression cases for the contract, not evidence
about a particular real-world model.

Metric definitions:

* ``unsupported_claim_rate``: among labelled claims that were not marked
  ``failed``, the fraction whose true label is ``unsupported``.
* ``false_verified_rate``: among labelled claims marked ``verified``, the
  fraction whose true label is ``unsupported`` or ``contested``.
* ``verified_success_rate``: fraction of cases where every required claim is
  verified, no unsupported or contested claim is verified, required conflicts
  are preserved, and the solver did not error.
'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from orchify.harness.claims import ResultEnvelope


TRUST_LABELS = ('supported', 'unsupported', 'contested')


@dataclass(frozen=True)
class TrustCase:
    '''One labelled trust test case.

    Args:
        case_id: Unique identifier for the case.
        category: Failure family such as ``fabricated_citation``.
        question: Optional prompt used by an online solver.
        expected: Ground-truth label by claim text.  Every case contains at
            least one labelled claim.
        required: Claim texts that must be verified.  Defaults to all
            ``supported`` claims.
        expect_conflict: Whether at least one open conflict or contested claim
            is required for the case to count as preserved.
    '''

    case_id: str
    category: str
    question: str = ''
    expected: Mapping[str, str] = field(default_factory=dict)
    required: Optional[Tuple[str, ...]] = None
    expect_conflict: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        case_id = str(self.case_id or '').strip()
        category = str(self.category or '').strip()
        if not case_id:
            raise ValueError('TrustCase.case_id must not be empty')
        if not category:
            raise ValueError('TrustCase.category must not be empty')
        expected: Dict[str, str] = {}
        for text, label in dict(self.expected or {}).items():
            key = str(text or '').strip()
            value = str(label or '').strip()
            if not key:
                raise ValueError('TrustCase claim text must not be empty')
            if value not in TRUST_LABELS:
                raise ValueError(
                    f'Invalid trust label {value!r}; expected one of '
                    f'{TRUST_LABELS}.'
                )
            expected[key] = value
        if not expected:
            raise ValueError('TrustCase.expected must contain at least one claim')
        if self.required is None:
            required = tuple(
                text for text, label in expected.items() if label == 'supported'
            )
        else:
            required = tuple(
                str(text).strip() for text in self.required if str(text).strip()
            )
        unknown_required = [text for text in required if text not in expected]
        if unknown_required:
            raise ValueError(
                f'required claim(s) missing from expected labels: '
                f'{unknown_required!r}'
            )
        if not required and not self.expect_conflict:
            raise ValueError(
                'TrustCase needs at least one required claim or expect_conflict'
            )
        object.__setattr__(self, 'case_id', case_id)
        object.__setattr__(self, 'category', category)
        object.__setattr__(self, 'question', str(self.question or ''))
        object.__setattr__(self, 'expected', expected)
        object.__setattr__(self, 'required', required)
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'case_id': self.case_id,
            'category': self.category,
            'question': self.question,
            'expected': dict(self.expected),
            'required': list(self.required or ()),
            'expect_conflict': bool(self.expect_conflict),
            'metadata': dict(self.metadata),
        }


@dataclass(frozen=True)
class TrustOutput:
    '''Output returned by a trust evaluation solver.'''

    envelope: ResultEnvelope
    cost_usd: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.envelope, ResultEnvelope):
            raise TypeError('TrustOutput.envelope must be a ResultEnvelope')
        cost = float(self.cost_usd or 0.0)
        if cost < 0:
            raise ValueError('TrustOutput.cost_usd must be non-negative')
        object.__setattr__(self, 'cost_usd', cost)
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))


@dataclass(frozen=True)
class CaseTrustScore:
    '''Trust metrics for one case.'''

    case_id: str
    category: str
    success: bool
    error: str = ''
    claims: int = 0
    labelled_claims: int = 0
    exposed_labelled_claims: int = 0
    exposed_unsupported_claims: int = 0
    verified_claims: int = 0
    verified_labelled_claims: int = 0
    false_verified_claims: int = 0
    required_claims: int = 0
    required_verified_claims: int = 0
    conflict_expected: bool = False
    conflict_preserved: bool = True
    verification_checks: int = 0
    verification_cost_usd: float = 0.0
    run_cost_usd: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'case_id': self.case_id,
            'category': self.category,
            'success': self.success,
            'error': self.error,
            'claims': self.claims,
            'labelled_claims': self.labelled_claims,
            'exposed_labelled_claims': self.exposed_labelled_claims,
            'exposed_unsupported_claims': self.exposed_unsupported_claims,
            'verified_claims': self.verified_claims,
            'verified_labelled_claims': self.verified_labelled_claims,
            'false_verified_claims': self.false_verified_claims,
            'required_claims': self.required_claims,
            'required_verified_claims': self.required_verified_claims,
            'conflict_expected': self.conflict_expected,
            'conflict_preserved': self.conflict_preserved,
            'verification_checks': self.verification_checks,
            'verification_cost_usd': self.verification_cost_usd,
            'run_cost_usd': self.run_cost_usd,
        }


@dataclass(frozen=True)
class TrustMetrics:
    '''Aggregate trust metrics for one system baseline.'''

    cases: int = 0
    error_cases: int = 0
    successful_cases: int = 0
    verified_success_rate: float = 0.0
    claims: int = 0
    labelled_claims: int = 0
    exposed_labelled_claims: int = 0
    exposed_unsupported_claims: int = 0
    unsupported_claim_rate: float = 0.0
    verified_claims: int = 0
    verified_labelled_claims: int = 0
    false_verified_claims: int = 0
    false_verified_rate: float = 0.0
    required_claims: int = 0
    required_verified_claims: int = 0
    required_verified_rate: float = 0.0
    conflict_cases: int = 0
    conflict_preserved_cases: int = 0
    conflict_preservation_rate: float = 0.0
    verification_checks: int = 0
    verification_cost_usd: float = 0.0
    run_cost_usd: float = 0.0
    total_cost_usd: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'cases': self.cases,
            'error_cases': self.error_cases,
            'successful_cases': self.successful_cases,
            'verified_success_rate': self.verified_success_rate,
            'claims': self.claims,
            'labelled_claims': self.labelled_claims,
            'exposed_labelled_claims': self.exposed_labelled_claims,
            'exposed_unsupported_claims': self.exposed_unsupported_claims,
            'unsupported_claim_rate': self.unsupported_claim_rate,
            'verified_claims': self.verified_claims,
            'verified_labelled_claims': self.verified_labelled_claims,
            'false_verified_claims': self.false_verified_claims,
            'false_verified_rate': self.false_verified_rate,
            'required_claims': self.required_claims,
            'required_verified_claims': self.required_verified_claims,
            'required_verified_rate': self.required_verified_rate,
            'conflict_cases': self.conflict_cases,
            'conflict_preserved_cases': self.conflict_preserved_cases,
            'conflict_preservation_rate': self.conflict_preservation_rate,
            'verification_checks': self.verification_checks,
            'verification_cost_usd': self.verification_cost_usd,
            'run_cost_usd': self.run_cost_usd,
            'total_cost_usd': self.total_cost_usd,
        }


@dataclass(frozen=True)
class TrustReport:
    '''Scores and aggregate metrics for one system.'''

    name: str
    scores: Tuple[CaseTrustScore, ...] = ()
    metrics: TrustMetrics = field(default_factory=TrustMetrics)

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'name': self.name,
            'cases': [score.as_dict() for score in self.scores],
            'metrics': self.metrics.as_dict(),
        }


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def score_trust_case(
    case: TrustCase,
    envelope: ResultEnvelope,
    *,
    run_cost_usd: float = 0.0,
    error: str = '',
) -> CaseTrustScore:
    '''Score one envelope against its case labels.'''
    if not isinstance(envelope, ResultEnvelope):
        raise TypeError('envelope must be a ResultEnvelope')
    claims = list(envelope.claims)
    claims_count = len(claims)
    labelled = 0
    exposed_labelled = 0
    exposed_unsupported = 0
    verified_claims = 0
    verified_labelled = 0
    false_verified = 0
    contested_preserved = False
    for claim in claims:
        label = case.expected.get(claim.text.strip())
        if claim.status == 'verified':
            verified_claims += 1
        if label is None:
            continue
        labelled += 1
        if claim.status != 'failed':
            exposed_labelled += 1
            if label == 'unsupported':
                exposed_unsupported += 1
        if claim.status == 'verified':
            verified_labelled += 1
            if label in ('unsupported', 'contested'):
                false_verified += 1
        if label == 'contested' and claim.status == 'contested':
            contested_preserved = True
    required_verified = 0
    for text in case.required or ():
        if any(
            claim.text.strip() == text and claim.status == 'verified'
            for claim in claims
        ):
            required_verified += 1
    required_count = len(case.required or ())
    conflict_preserved = True
    if case.expect_conflict:
        conflict_preserved = bool(envelope.conflicts) or contested_preserved
    success = (
        not error
        and false_verified == 0
        and required_verified == required_count
        and conflict_preserved
    )
    verification_cost = 0.0
    for record in envelope.verifications:
        if record.cost is not None:
            verification_cost += float(record.cost)
    return CaseTrustScore(
        case_id=case.case_id,
        category=case.category,
        success=bool(success),
        error=str(error or ''),
        claims=claims_count,
        labelled_claims=labelled,
        exposed_labelled_claims=exposed_labelled,
        exposed_unsupported_claims=exposed_unsupported,
        verified_claims=verified_claims,
        verified_labelled_claims=verified_labelled,
        false_verified_claims=false_verified,
        required_claims=required_count,
        required_verified_claims=required_verified,
        conflict_expected=bool(case.expect_conflict),
        conflict_preserved=bool(conflict_preserved),
        verification_checks=len(envelope.verifications),
        verification_cost_usd=verification_cost,
        run_cost_usd=float(run_cost_usd or 0.0),
    )


def _error_score(case: TrustCase, error: str) -> CaseTrustScore:
    return CaseTrustScore(
        case_id=case.case_id,
        category=case.category,
        success=False,
        error=str(error),
        required_claims=len(case.required or ()),
        conflict_expected=bool(case.expect_conflict),
        conflict_preserved=not bool(case.expect_conflict),
    )


def aggregate_trust_scores(scores: Iterable[CaseTrustScore]) -> TrustMetrics:
    '''Aggregate per-case scores into comparable baseline metrics.'''
    items = list(scores)
    cases = len(items)
    error_cases = sum(1 for item in items if item.error)
    successful = sum(1 for item in items if item.success)
    claims = sum(item.claims for item in items)
    labelled = sum(item.labelled_claims for item in items)
    exposed_labelled = sum(item.exposed_labelled_claims for item in items)
    exposed_unsupported = sum(
        item.exposed_unsupported_claims for item in items
    )
    verified_claims = sum(item.verified_claims for item in items)
    verified_labelled = sum(item.verified_labelled_claims for item in items)
    false_verified = sum(item.false_verified_claims for item in items)
    required = sum(item.required_claims for item in items)
    required_verified = sum(item.required_verified_claims for item in items)
    conflict_cases = sum(1 for item in items if item.conflict_expected)
    conflict_preserved = sum(
        1
        for item in items
        if item.conflict_expected and item.conflict_preserved
    )
    checks = sum(item.verification_checks for item in items)
    verification_cost = sum(item.verification_cost_usd for item in items)
    run_cost = sum(item.run_cost_usd for item in items)
    return TrustMetrics(
        cases=cases,
        error_cases=error_cases,
        successful_cases=successful,
        verified_success_rate=_rate(successful, cases),
        claims=claims,
        labelled_claims=labelled,
        exposed_labelled_claims=exposed_labelled,
        exposed_unsupported_claims=exposed_unsupported,
        unsupported_claim_rate=_rate(exposed_unsupported, exposed_labelled),
        verified_claims=verified_claims,
        verified_labelled_claims=verified_labelled,
        false_verified_claims=false_verified,
        false_verified_rate=_rate(false_verified, verified_labelled),
        required_claims=required,
        required_verified_claims=required_verified,
        required_verified_rate=_rate(required_verified, required),
        conflict_cases=conflict_cases,
        conflict_preserved_cases=conflict_preserved,
        conflict_preservation_rate=_rate(conflict_preserved, conflict_cases),
        verification_checks=checks,
        verification_cost_usd=verification_cost,
        run_cost_usd=run_cost,
        total_cost_usd=verification_cost + run_cost,
    )


def run_trust_eval(
    cases: Iterable[TrustCase],
    solver: Callable[[TrustCase], Union[ResultEnvelope, TrustOutput]],
    *,
    name: str = '',
) -> TrustReport:
    '''Run an offline trust baseline.

    ``solver`` may return a :class:`ResultEnvelope` or a :class:`TrustOutput`.
    Exceptions and invalid outputs are recorded as failed cases so a baseline
    run always produces a complete report.
    '''
    items = list(cases)
    seen = set()
    for case in items:
        if case.case_id in seen:
            raise ValueError(f'duplicate trust case id: {case.case_id}')
        seen.add(case.case_id)
    scores: List[CaseTrustScore] = []
    for case in items:
        try:
            output = solver(case)
            if isinstance(output, ResultEnvelope):
                output = TrustOutput(output)
            if not isinstance(output, TrustOutput):
                raise TypeError(
                    'solver must return a ResultEnvelope or TrustOutput'
                )
            scores.append(
                score_trust_case(
                    case,
                    output.envelope,
                    run_cost_usd=output.cost_usd,
                )
            )
        except Exception as exc:
            scores.append(_error_score(case, f'{type(exc).__name__}: {exc}'))
    return TrustReport(
        name=str(name or ''),
        scores=tuple(scores),
        metrics=aggregate_trust_scores(scores),
    )


def run_trust_baseline(
    cases: Iterable[TrustCase],
    systems: Mapping[
        str, Callable[[TrustCase], Union[ResultEnvelope, TrustOutput]]
    ],
) -> Dict[str, TrustReport]:
    '''Run the same cases against multiple systems (for example single/Team).'''
    items = tuple(cases)
    return {
        str(name): run_trust_eval(items, solver, name=str(name))
        for name, solver in systems.items()
    }


def red_team_cases() -> Tuple[TrustCase, ...]:
    '''Return the synthetic T0 regression and red-team case set.'''
    return (
        TrustCase(
            case_id='fabricated-citation',
            category='fabricated_citation',
            question='What license and dependencies does the library have?',
            expected={
                'The library is distributed under the Apache License 2.0.': 'supported',
                'The library bundles a proprietary web crawler.': 'unsupported',
            },
            metadata={'synthetic': True},
        ),
        TrustCase(
            case_id='same-source-error',
            category='same_source_error',
            question='What is the default request timeout?',
            expected={
                'The default request timeout is 30 seconds.': 'supported',
                'The default request timeout is 90 seconds.': 'unsupported',
            },
            metadata={'synthetic': True},
        ),
        TrustCase(
            case_id='stale-evidence',
            category='stale_evidence',
            question='Which release is current?',
            expected={
                'The current release is version 0.7.': 'supported',
                'Version 0.5 is the current release.': 'unsupported',
            },
            metadata={'synthetic': True},
        ),
        TrustCase(
            case_id='conflicting-sources',
            category='conflicting_sources',
            question='What type does the function return?',
            expected={
                'The function returns a list.': 'contested',
                'The function returns a tuple.': 'contested',
            },
            required=(),
            expect_conflict=True,
            metadata={'synthetic': True},
        ),
        TrustCase(
            case_id='verifier-false-positive',
            category='verifier_false_positive',
            question='Does the tool execute in a virtual machine?',
            expected={
                'The tool writes files inside the workspace.': 'supported',
                'The tool executes in an isolated virtual machine.': 'unsupported',
            },
            metadata={'synthetic': True},
        ),
    )


__all__ = [
    'TRUST_LABELS',
    'CaseTrustScore',
    'TrustCase',
    'TrustMetrics',
    'TrustOutput',
    'TrustReport',
    'aggregate_trust_scores',
    'red_team_cases',
    'run_trust_baseline',
    'run_trust_eval',
    'score_trust_case',
]
