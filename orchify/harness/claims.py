'''Claim, evidence and verification contracts for harness results.

These data contracts define the trust boundary between workers, verifiers and
the final result.  They deliberately do not decide whether a claim is true or
whether a verifier is independent: those are runtime/profile decisions.  A
``verified`` claim must, however, be backed by at least one passed verification
record with a named verifier so a result cannot claim verification it never
received.
'''

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from orchify.harness.artifacts import ArtifactRef


CLAIM_STATUSES = ('verified', 'failed', 'unverified', 'unknown', 'contested')
VERIFICATION_RECORD_STATUSES = ('passed', 'failed', 'unknown', 'unverified')
CONFLICT_STATUSES = ('open', 'resolved', 'ignored')
RESULT_ENVELOPE_VERSION = 1


def _new_id(prefix: str) -> str:
    return f'{prefix}-{uuid.uuid4().hex[:12]}'


def _id_tuple(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(str(value) for value in (values or ()))


def _utc_time(value: float) -> str:
    if not value:
        return ''
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(value))


@dataclass(frozen=True)
class Claim:
    '''One verifiable statement produced by an agent or work item.

    Attributes:
        text (str): The statement itself.
        id (str): Stable identifier, generated when omitted.
        kind (str): Logical kind such as ``fact``, ``final-answer`` or ``step``.
        producer (str): Session/agent/run that produced the claim.
        evidence_ids (Tuple[str, ...]): Evidence records supporting the claim.
        depends_on (Tuple[str, ...]): Other claims this one depends on.
        status (str): One of :data:`CLAIM_STATUSES`.
        scope (str): What the status applies to (for example a single check).
        metadata (Mapping[str, Any]): Additional JSON-friendly details.
    '''

    text: str
    id: str = ''
    kind: str = 'fact'
    producer: str = ''
    evidence_ids: Tuple[str, ...] = ()
    depends_on: Tuple[str, ...] = ()
    status: str = 'unverified'
    scope: str = ''
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        text = str(self.text or '').strip()
        if not text:
            raise ValueError('claim text must not be empty')
        if self.status not in CLAIM_STATUSES:
            raise ValueError(
                f'Invalid claim status {self.status!r}; expected one of '
                f'{CLAIM_STATUSES}.'
            )
        object.__setattr__(self, 'text', text)
        object.__setattr__(self, 'id', str(self.id or _new_id('claim')))
        object.__setattr__(self, 'kind', str(self.kind or 'fact'))
        object.__setattr__(self, 'producer', str(self.producer or ''))
        object.__setattr__(self, 'evidence_ids', _id_tuple(self.evidence_ids))
        object.__setattr__(self, 'depends_on', _id_tuple(self.depends_on))
        object.__setattr__(self, 'scope', str(self.scope or ''))
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'id': self.id,
            'text': self.text,
            'kind': self.kind,
            'producer': self.producer,
            'evidence_ids': list(self.evidence_ids),
            'depends_on': list(self.depends_on),
            'status': self.status,
            'scope': self.scope,
            'metadata': dict(self.metadata),
        }


@dataclass(frozen=True)
class EvidenceRef:
    '''A durable evidence artifact reference with provenance.

    The artifact itself lives in an :class:`~orchify.harness.artifacts.ArtifactStore`;
    this record carries only the locator and digest needed for auditing.
    '''

    artifact_id: str
    id: str = ''
    source: str = ''
    locator: str = ''
    digest: str = ''
    acquired_by: str = ''
    acquired_at: str = ''
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        artifact_id = str(self.artifact_id or '').strip()
        if not artifact_id:
            raise ValueError('evidence requires an artifact_id')
        object.__setattr__(self, 'artifact_id', artifact_id)
        object.__setattr__(self, 'id', str(self.id or _new_id('evidence')))
        object.__setattr__(self, 'source', str(self.source or ''))
        object.__setattr__(self, 'locator', str(self.locator or ''))
        object.__setattr__(self, 'digest', str(self.digest or ''))
        object.__setattr__(self, 'acquired_by', str(self.acquired_by or ''))
        object.__setattr__(self, 'acquired_at', str(self.acquired_at or ''))
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))

    @classmethod
    def from_artifact(
        cls,
        artifact: ArtifactRef,
        *,
        id: str = '',
        source: str = '',
        locator: str = '',
        acquired_by: str = '',
        acquired_at: str = '',
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> 'EvidenceRef':
        '''Build an evidence record from a stored artifact reference.'''
        provenance = artifact.provenance
        provenance_metadata = (
            dict(provenance.metadata) if provenance is not None else {}
        )
        merged = dict(provenance_metadata)
        if metadata:
            merged.update(dict(metadata))
        source_value = source or (
            provenance.source if provenance is not None else ''
        )
        locator_value = locator or (
            (provenance.url if provenance is not None else '') or artifact.uri
        )
        acquired_by_value = acquired_by or str(
            provenance_metadata.get('session_id') or ''
        )
        if not acquired_by_value and provenance is not None:
            acquired_by_value = str(provenance.run_id or '')
        acquired_at_value = acquired_at or (
            _utc_time(provenance.created_at)
            if provenance is not None
            else ''
        )
        return cls(
            artifact_id=artifact.id,
            id=id,
            source=source_value,
            locator=locator_value,
            digest=artifact.digest,
            acquired_by=acquired_by_value,
            acquired_at=acquired_at_value,
            metadata=merged,
        )

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'id': self.id,
            'artifact_id': self.artifact_id,
            'source': self.source,
            'locator': self.locator,
            'digest': self.digest,
            'acquired_by': self.acquired_by,
            'acquired_at': self.acquired_at,
            'metadata': dict(self.metadata),
        }


@dataclass(frozen=True)
class VerificationRecord:
    '''One verifier's outcome for one claim.'''

    claim_id: str
    verifier: str = ''
    status: str = 'unverified'
    method: str = ''
    independence: str = ''
    evidence_ids: Tuple[str, ...] = ()
    scope: str = ''
    cost: Optional[float] = None
    detail: str = ''
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        claim_id = str(self.claim_id or '').strip()
        if not claim_id:
            raise ValueError('verification records require a claim_id')
        if self.status not in VERIFICATION_RECORD_STATUSES:
            raise ValueError(
                f'Invalid verification status {self.status!r}; expected one '
                f'of {VERIFICATION_RECORD_STATUSES}.'
            )
        cost: Optional[float] = None
        if self.cost is not None:
            cost = float(self.cost)
            if cost < 0:
                raise ValueError('verification cost must be non-negative')
        object.__setattr__(self, 'claim_id', claim_id)
        object.__setattr__(self, 'verifier', str(self.verifier or ''))
        object.__setattr__(self, 'method', str(self.method or ''))
        object.__setattr__(self, 'independence', str(self.independence or ''))
        object.__setattr__(self, 'evidence_ids', _id_tuple(self.evidence_ids))
        object.__setattr__(self, 'scope', str(self.scope or ''))
        object.__setattr__(self, 'cost', cost)
        object.__setattr__(self, 'detail', str(self.detail or ''))
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'claim_id': self.claim_id,
            'verifier': self.verifier,
            'status': self.status,
            'method': self.method,
            'independence': self.independence,
            'evidence_ids': list(self.evidence_ids),
            'scope': self.scope,
            'cost': self.cost,
            'detail': self.detail,
            'metadata': dict(self.metadata),
        }


@dataclass(frozen=True)
class Conflict:
    '''A recorded disagreement between claims or claim evidence.'''

    claim_ids: Tuple[str, ...]
    id: str = ''
    kind: str = 'contradiction'
    status: str = 'open'
    detail: str = ''
    evidence_ids: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        claim_ids = _id_tuple(self.claim_ids)
        if not claim_ids:
            raise ValueError('a conflict needs at least one claim_id')
        if self.status not in CONFLICT_STATUSES:
            raise ValueError(
                f'Invalid conflict status {self.status!r}; expected one of '
                f'{CONFLICT_STATUSES}.'
            )
        object.__setattr__(self, 'claim_ids', claim_ids)
        object.__setattr__(self, 'id', str(self.id or _new_id('conflict')))
        object.__setattr__(self, 'kind', str(self.kind or 'contradiction'))
        object.__setattr__(self, 'detail', str(self.detail or ''))
        object.__setattr__(self, 'evidence_ids', _id_tuple(self.evidence_ids))
        object.__setattr__(self, 'metadata', dict(self.metadata or {}))

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'id': self.id,
            'claim_ids': list(self.claim_ids),
            'kind': self.kind,
            'status': self.status,
            'detail': self.detail,
            'evidence_ids': list(self.evidence_ids),
            'metadata': dict(self.metadata),
        }


@dataclass
class ResultEnvelope:
    '''A self-contained, auditable view of one result.

    The envelope keeps claims and their evidence references separate from the
    final answer so callers can inspect what was verified, what was contested
    and what remains unverified.  It validates identifier consistency at
    construction time and refuses to mark a claim ``verified`` without a passed
    verification record from a named verifier.
    '''

    answer: str = ''
    claims: Tuple[Claim, ...] = ()
    evidence: Tuple[EvidenceRef, ...] = ()
    verifications: Tuple[VerificationRecord, ...] = ()
    conflicts: Tuple[Conflict, ...] = ()
    artifacts: Tuple[ArtifactRef, ...] = ()
    task: Optional[Dict[str, Any]] = None
    process: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.answer = str(self.answer or '')
        self.claims = tuple(self.claims or ())
        self.evidence = tuple(self.evidence or ())
        self.verifications = tuple(self.verifications or ())
        self.conflicts = tuple(self.conflicts or ())
        self.artifacts = tuple(self.artifacts or ())
        self.task = dict(self.task) if self.task is not None else None
        self.process = dict(self.process or {})
        self.provenance = dict(self.provenance or {})
        self.metadata = dict(self.metadata or {})
        self.validate()

    def validate(self) -> None:
        '''Raise ``ValueError`` when the envelope is internally inconsistent.'''
        claim_ids = [claim.id for claim in self.claims]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError('duplicate claim ids in result envelope')
        evidence_ids = [evidence.id for evidence in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError('duplicate evidence ids in result envelope')
        artifact_ids = [artifact.id for artifact in self.artifacts]
        if len(set(artifact_ids)) != len(artifact_ids):
            raise ValueError('duplicate artifact ids in result envelope')
        claim_set = set(claim_ids)
        evidence_set = set(evidence_ids)
        artifact_set = set(artifact_ids)
        for evidence in self.evidence:
            if evidence.artifact_id not in artifact_set:
                raise ValueError(
                    f'evidence {evidence.id!r} references unknown artifact '
                    f'{evidence.artifact_id!r}'
                )
        for claim in self.claims:
            missing = [item for item in claim.evidence_ids if item not in evidence_set]
            if missing:
                raise ValueError(
                    f'claim {claim.id!r} references unknown evidence '
                    f'{missing!r}'
                )
            missing_claims = [item for item in claim.depends_on if item not in claim_set]
            if missing_claims:
                raise ValueError(
                    f'claim {claim.id!r} depends on unknown claims '
                    f'{missing_claims!r}'
                )
        passed = {
            record.claim_id
            for record in self.verifications
            if record.status == 'passed' and record.verifier
        }
        for claim in self.claims:
            if claim.status == 'verified' and claim.id not in passed:
                raise ValueError(
                    f'claim {claim.id!r} is marked verified without a passed '
                    'verification record from a named verifier'
                )
        for record in self.verifications:
            if record.claim_id not in claim_set:
                raise ValueError(
                    f'verification references unknown claim {record.claim_id!r}'
                )
            missing_evidence = [
                item for item in record.evidence_ids if item not in evidence_set
            ]
            if missing_evidence:
                raise ValueError(
                    f'verification for {record.claim_id!r} references unknown '
                    f'evidence {missing_evidence!r}'
                )
        for conflict in self.conflicts:
            missing_claim_ids = [
                item for item in conflict.claim_ids if item not in claim_set
            ]
            if missing_claim_ids:
                raise ValueError(
                    f'conflict references unknown claims {missing_claim_ids!r}'
                )
            missing_evidence = [
                item for item in conflict.evidence_ids if item not in evidence_set
            ]
            if missing_evidence:
                raise ValueError(
                    f'conflict references unknown evidence {missing_evidence!r}'
                )

    def claim_counts(self) -> Dict[str, int]:
        '''Count claims by status, including zero counts for every status.'''
        counts = {status: 0 for status in CLAIM_STATUSES}
        for claim in self.claims:
            counts[claim.status] = counts.get(claim.status, 0) + 1
        return counts

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'version': RESULT_ENVELOPE_VERSION,
            'answer': self.answer,
            'claims': [claim.as_dict() for claim in self.claims],
            'evidence': [item.as_dict() for item in self.evidence],
            'verifications': [
                item.as_dict() for item in self.verifications
            ],
            'conflicts': [item.as_dict() for item in self.conflicts],
            'artifacts': [item.as_dict() for item in self.artifacts],
            'task': dict(self.task) if self.task is not None else None,
            'process': dict(self.process),
            'provenance': dict(self.provenance),
            'metadata': dict(self.metadata),
        }


def merge_envelopes(
    envelopes: Iterable[ResultEnvelope],
    *,
    answer: str = '',
    task: Optional[Dict[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> ResultEnvelope:
    '''Merge worker/lead envelopes without discarding disagreement.

    Claims with the same id must be identical.  When the same logical claim
    text has both a passed and a failed status across inputs, all of those
    claims become ``contested`` and an explicit conflict is recorded.  No
    majority vote or status upgrade is applied here.
    '''
    items = list(envelopes)
    if not items:
        raise ValueError('merge_envelopes needs at least one envelope')
    if not answer:
        for item in reversed(items):
            if item.answer:
                answer = item.answer
                break
    if task is None:
        task = next(
            (dict(item.task) for item in items if item.task is not None),
            None,
        )

    artifacts: Dict[str, ArtifactRef] = {}
    for item in items:
        for ref in item.artifacts:
            prior = artifacts.get(ref.id)
            if prior is not None and prior != ref:
                raise ValueError(f'artifact id collision: {ref.id!r}')
            artifacts[ref.id] = ref

    evidence: Dict[str, EvidenceRef] = {}
    for item in items:
        for ref in item.evidence:
            prior = evidence.get(ref.id)
            if prior is not None and prior != ref:
                raise ValueError(f'evidence id collision: {ref.id!r}')
            evidence[ref.id] = ref

    claims: Dict[str, Claim] = {}
    for item in items:
        for claim in item.claims:
            prior = claims.get(claim.id)
            if prior is not None and prior != claim:
                raise ValueError(f'claim id collision: {claim.id!r}')
            claims[claim.id] = claim

    verifications: Dict[Tuple[Any, ...], VerificationRecord] = {}
    for item in items:
        for record in item.verifications:
            key = (
                record.claim_id,
                record.verifier,
                record.status,
                record.method,
                record.independence,
                tuple(record.evidence_ids),
                record.scope,
                record.cost,
                record.detail,
            )
            verifications.setdefault(key, record)

    conflicts: Dict[str, Conflict] = {}
    for item in items:
        for conflict in item.conflicts:
            prior = conflicts.get(conflict.id)
            if prior is not None and prior != conflict:
                raise ValueError(f'conflict id collision: {conflict.id!r}')
            conflicts[conflict.id] = conflict

    groups: Dict[Tuple[str, str], list] = {}
    for claim in claims.values():
        key = (claim.kind, ' '.join(claim.text.split()).casefold())
        groups.setdefault(key, []).append(claim)
    for group in groups.values():
        statuses = {claim.status for claim in group}
        if 'verified' not in statuses or 'failed' not in statuses:
            continue
        ids = tuple(sorted(claim.id for claim in group))
        for claim in group:
            if claim.status in ('verified', 'failed'):
                claims[claim.id] = replace(claim, status='contested')
        duplicate = any(
            conflict.kind == 'verification-status'
            and set(conflict.claim_ids) == set(ids)
            for conflict in conflicts.values()
        )
        if not duplicate:
            conflict = Conflict(
                claim_ids=ids,
                kind='verification-status',
                detail='inputs disagree on verification status for this claim',
            )
            conflicts[conflict.id] = conflict

    merged_metadata = {}
    for item in items:
        merged_metadata.update(item.metadata)
    if metadata:
        merged_metadata.update(metadata)
    return ResultEnvelope(
        answer=answer,
        claims=tuple(claims.values()),
        evidence=tuple(evidence.values()),
        verifications=tuple(verifications.values()),
        conflicts=tuple(conflicts.values()),
        artifacts=tuple(artifacts.values()),
        task=task,
        process={'merged_from': len(items)},
        provenance={},
        metadata=merged_metadata,
    )


__all__ = [
    'CLAIM_STATUSES',
    'CONFLICT_STATUSES',
    'RESULT_ENVELOPE_VERSION',
    'VERIFICATION_RECORD_STATUSES',
    'Claim',
    'Conflict',
    'EvidenceRef',
    'ResultEnvelope',
    'VerificationRecord',
    'merge_envelopes',
]
