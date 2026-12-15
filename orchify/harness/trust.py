'''Risk/cost-aware verification scheduling and lightweight calibration.'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from orchify.harness.claims import Claim
from orchify.harness.eval import EvalRecord


_RISK_WORDS = {
    'low': 0.3,
    'medium': 0.6,
    'high': 1.0,
    'critical': 1.0,
}


@dataclass(frozen=True)
class VerifierCalibration:
    '''Observed outcomes for one verifier, derived from evaluation records.'''

    verifier: str
    samples: int = 0
    passed: int = 0
    failed: int = 0
    unknown: int = 0
    total_cost_usd: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.samples if self.samples else 0.0

    @property
    def avg_cost_usd(self) -> float:
        return self.total_cost_usd / self.samples if self.samples else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            'verifier': self.verifier,
            'samples': self.samples,
            'passed': self.passed,
            'failed': self.failed,
            'unknown': self.unknown,
            'pass_rate': self.pass_rate,
            'avg_cost_usd': self.avg_cost_usd,
        }


def calibrate_verifiers(
    records: Iterable[EvalRecord],
) -> Dict[str, VerifierCalibration]:
    '''Summarize observed verifier outcomes from evaluation records.

    This is passive calibration, not agent reputation: it only records how a
    named verifier behaved in prior runs.  A verifier with no samples stays
    absent from the returned mapping.
    '''
    counts: Dict[str, Dict[str, Any]] = {}
    for record in records:
        verification = record.verification or {}
        if not isinstance(verification, Mapping):
            continue
        verifier = str(verification.get('verifier') or '').strip()
        status = str(verification.get('status') or '').strip()
        if not verifier or status not in ('passed', 'failed', 'unknown', 'unverified'):
            continue
        bucket = counts.setdefault(
            verifier,
            {'samples': 0, 'passed': 0, 'failed': 0, 'unknown': 0, 'cost': 0.0},
        )
        bucket['samples'] += 1
        if status in ('passed', 'failed', 'unknown'):
            bucket[status] += 1
        if record.cost_usd is not None:
            try:
                bucket['cost'] += float(record.cost_usd)
            except (TypeError, ValueError):
                pass
    return {
        name: VerifierCalibration(
            verifier=name,
            samples=int(bucket['samples']),
            passed=int(bucket['passed']),
            failed=int(bucket['failed']),
            unknown=int(bucket['unknown']),
            total_cost_usd=float(bucket['cost']),
        )
        for name, bucket in counts.items()
    }


def claim_risk(claim: Claim) -> float:
    '''Derive a bounded 0..1 risk score from claim metadata and kind.'''
    raw = claim.metadata.get('risk', claim.metadata.get('importance'))
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, min(1.0, float(raw)))
    if isinstance(raw, str):
        value = _RISK_WORDS.get(raw.strip().lower())
        if value is not None:
            return value
    return 0.5


@dataclass(frozen=True)
class ScheduledVerification:
    '''One claim selected (or skipped) for verification.'''

    claim_id: str
    verifier: str
    risk: float
    cost: float
    priority: float
    reason: str = ''

    def as_dict(self) -> Dict[str, Any]:
        return {
            'claim_id': self.claim_id,
            'verifier': self.verifier,
            'risk': self.risk,
            'cost': self.cost,
            'priority': self.priority,
            'reason': self.reason,
        }


@dataclass(frozen=True)
class VerificationSchedule:
    '''Deterministic selection of claims to verify next.'''

    selected: Tuple[ScheduledVerification, ...] = ()
    skipped: Tuple[ScheduledVerification, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            'selected': [item.as_dict() for item in self.selected],
            'skipped': [item.as_dict() for item in self.skipped],
        }


def schedule_verifications(
    claims: Iterable[Claim],
    *,
    verifier: str,
    cost_per_check: Optional[float] = None,
    calibration: Optional[Mapping[str, VerifierCalibration]] = None,
    max_checks: Optional[int] = None,
    budget: Optional[float] = None,
    min_priority: float = 0.0,
) -> VerificationSchedule:
    '''Select unverified/unknown/contested claims by risk/cost priority.

    Claims already marked verified or failed are skipped.  If no explicit
    ``cost_per_check`` is given, observed average cost for the verifier is used
    when calibration is supplied.  All inputs are deterministic; no model or
    reputation score participates.
    '''
    if max_checks is not None and max_checks < 1:
        raise ValueError('max_checks must be positive when supplied')
    if budget is not None and budget < 0:
        raise ValueError('budget must be non-negative when supplied')
    observed = None
    if calibration:
        observed = calibration.get(verifier)
    cost = cost_per_check
    if cost is None:
        cost = observed.avg_cost_usd if observed is not None else 0.0
    cost = max(0.0, float(cost))
    candidates = []
    skipped = []
    for claim in claims:
        if claim.status in ('verified', 'failed'):
            continue
        risk = claim_risk(claim)
        priority = risk if cost <= 0 else risk / max(cost, 1e-9)
        item = ScheduledVerification(
            claim_id=claim.id,
            verifier=verifier,
            risk=risk,
            cost=cost,
            priority=priority,
        )
        candidates.append(item)
    candidates.sort(key=lambda item: (-item.priority, item.claim_id))
    selected = []
    spent = 0.0
    for item in candidates:
        reason = ''
        if item.priority < min_priority:
            reason = 'below min_priority'
        elif max_checks is not None and len(selected) >= max_checks:
            reason = 'max_checks reached'
        elif budget is not None and spent + item.cost > budget + 1e-12:
            reason = 'budget reached'
        if reason:
            skipped.append(
                ScheduledVerification(
                    claim_id=item.claim_id,
                    verifier=item.verifier,
                    risk=item.risk,
                    cost=item.cost,
                    priority=item.priority,
                    reason=reason,
                )
            )
            continue
        selected.append(item)
        spent += item.cost
    return VerificationSchedule(tuple(selected), tuple(skipped))


__all__ = [
    'ScheduledVerification',
    'VerificationSchedule',
    'VerifierCalibration',
    'calibrate_verifiers',
    'claim_risk',
    'schedule_verifications',
]
