import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness import (
    ArtifactRef,
    Claim,
    Conflict,
    EvidenceRef,
    FunctionVerifier,
    Provenance,
    ResultEnvelope,
    Session,
    Team,
    VerificationRecord,
    VerificationResult,
)
from orchify.testing import FakeLLM, final


def _root(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    return root


def _artifact():
    return ArtifactRef(
        id='art-1',
        kind='note',
        digest='digest-1',
        size=4,
        uri='notes/one.txt',
        name='one.txt',
        provenance=Provenance(
            source='fetch',
            run_id='run-1',
            url='https://example.com/one',
            content_digest='digest-1',
            metadata={'session_id': 'sess-1'},
        ),
    )


def _envelope():
    artifact = _artifact()
    evidence = EvidenceRef.from_artifact(artifact)
    claim = Claim(
        'The answer is 42.',
        evidence_ids=(evidence.id,),
        status='verified',
    )
    record = VerificationRecord(
        claim_id=claim.id,
        verifier='test-verifier',
        status='passed',
        method='check',
        evidence_ids=(evidence.id,),
    )
    return ResultEnvelope(
        answer='42',
        claims=(claim,),
        evidence=(evidence,),
        verifications=(record,),
        artifacts=(artifact,),
        task={'goal': 'answer the question'},
    )


def test_claim_evidence_and_verification_records():
    '''Trust records validate their fields and produce JSON-friendly dicts.'''
    claim = Claim('A fact')
    assert claim.id.startswith('claim-')
    assert claim.status == 'unverified'
    assert claim.as_dict()['text'] == 'A fact'
    with pytest.raises(ValueError):
        Claim('')
    with pytest.raises(ValueError):
        Claim('x', status='certain')

    evidence = EvidenceRef.from_artifact(_artifact())
    assert evidence.id.startswith('evidence-')
    assert evidence.artifact_id == 'art-1'
    assert evidence.source == 'fetch'
    assert evidence.locator == 'https://example.com/one'
    assert evidence.digest == 'digest-1'
    assert evidence.acquired_by == 'sess-1'
    assert evidence.acquired_at
    assert evidence.as_dict()['artifact_id'] == 'art-1'
    with pytest.raises(ValueError):
        EvidenceRef(artifact_id='')

    with pytest.raises(ValueError):
        VerificationRecord(claim_id='')
    with pytest.raises(ValueError):
        VerificationRecord(claim_id=claim.id, status='maybe')
    with pytest.raises(ValueError):
        VerificationRecord(claim_id=claim.id, cost=-1)
    with pytest.raises(ValueError):
        Conflict(claim_ids=())
    with pytest.raises(ValueError):
        Conflict(claim_ids=(claim.id,), status='open-maybe')


def test_result_envelope_validation_and_conflicts():
    '''Envelopes enforce identifier consistency and keep claims inspectable.'''
    envelope = _envelope()
    assert envelope.claim_counts()['verified'] == 1
    assert envelope.claim_counts()['unverified'] == 0
    data = envelope.as_dict()
    assert data['version'] == 1
    assert data['answer'] == '42'
    assert json.loads(json.dumps(data))['claims'][0]['status'] == 'verified'

    claim = Claim('claimed')
    verified_without_record = Claim('claimed', status='verified')
    with pytest.raises(ValueError):
        ResultEnvelope(
            claims=(verified_without_record,),
            verifications=(
                VerificationRecord(
                    claim_id=verified_without_record.id,
                    status='passed',
                    verifier='',
                ),
            ),
        )
    with pytest.raises(ValueError):
        ResultEnvelope(claims=(claim,), evidence=(EvidenceRef(artifact_id='missing'),))
    evidence = EvidenceRef.from_artifact(_artifact())
    claim_a = Claim('A', id='claim-a', evidence_ids=(evidence.id,))
    claim_b = Claim('B', id='claim-b', evidence_ids=(evidence.id,))
    conflict = Conflict(claim_ids=(claim_a.id, claim_b.id), evidence_ids=(evidence.id,))
    envelope_with_conflict = ResultEnvelope(
        claims=(claim_a, claim_b),
        evidence=(evidence,),
        conflicts=(conflict,),
        artifacts=(_artifact(),),
    )
    assert envelope_with_conflict.claim_counts()['unverified'] == 2
    assert envelope_with_conflict.as_dict()['conflicts'][0]['claim_ids'] == [
        'claim-a',
        'claim-b',
    ]
    with pytest.raises(ValueError):
        ResultEnvelope(
            claims=(claim_a,),
            evidence=(evidence,),
            conflicts=(Conflict(claim_ids=('missing',)),),
            artifacts=(_artifact(),),
        )


def test_session_builds_verified_envelope_and_eval_counts(tmp_path):
    '''A passed verifier produces a verified claim with evidence provenance.'''
    root = _root(tmp_path)

    def verify(context):
        ref = context.artifacts.put(
            'note',
            b'proof',
            name='proof.txt',
            provenance=Provenance(
                source='verify',
                metadata={'session_id': context.session_id},
            ),
        )
        return VerificationResult.passed(
            evidence=(ref,),
            verifier='test-verifier',
            feedback='ok',
        )

    llm = FakeLLM([[final('42')]])
    with Session(
        root,
        llm,
        state_dir=tmp_path / 'state',
        session_id='trust',
        verifier=FunctionVerifier(verify, name='test-verifier'),
        compaction=False,
        prompt_cache=False,
    ) as session:
        result = session.ask('what is the answer?')
        assert result.verification is not None
        assert result.verification.status == 'passed'
        assert result.envelope is not None
        envelope = result.envelope
        assert envelope.answer == '42'
        assert len(envelope.claims) == 1
        assert envelope.claims[0].status == 'verified'
        assert len(envelope.evidence) == 1
        assert len(envelope.artifacts) == 1
        assert envelope.verifications[0].verifier == 'test-verifier'
        assert envelope.verifications[0].status == 'passed'
        assert envelope.verifications[0].evidence_ids == (envelope.evidence[0].id,)
        assert json.dumps(result.as_dict())
        record = session.eval_record()
        assert record.claim_counts['verified'] == 1
        assert record.evidence_count == 1
        assert record.conflict_count == 0
        assert record.as_dict()['claim_counts']['verified'] == 1


def test_session_without_verifier_is_honestly_unverified(tmp_path):
    '''A profile without a verifier never exposes a verified claim.'''
    root = _root(tmp_path)
    llm = FakeLLM([[final('plain answer')]])
    with Session(
        root,
        llm,
        state_dir=tmp_path / 'state',
        session_id='unverified',
        compaction=False,
        prompt_cache=False,
    ) as session:
        result = session.ask('say something')
        assert result.verification is not None
        assert result.verification.status == 'unverified'
        assert result.envelope is not None
        assert result.envelope.claims[0].status == 'unverified'
        assert result.envelope.verifications[0].status == 'unverified'
        record = session.eval_record()
        assert record.claim_counts['unverified'] == 1
        assert record.claim_counts['verified'] == 0


def test_worker_result_carries_verification_and_envelope(tmp_path):
    '''A Team worker result exposes verification and the audit envelope.'''
    root = _root(tmp_path)
    llm = FakeLLM([[final('checked')]])
    team = Team(
        root,
        llm,
        state_dir=tmp_path / 'state',
        compaction=False,
        prompt_cache=False,
        max_workers=1,
    )
    try:
        result = team.delegate('worker', 'inspect the workspace')
        assert result.status == 'ok'
        assert result.verification is not None
        assert result.verification.status == 'unverified'
        assert result.envelope is not None
        assert result.envelope.claims[0].status == 'unverified'
        data = result.as_dict()
        assert data['verification']['status'] == 'unverified'
        assert data['envelope']['answer'] == 'checked'
        assert data['changed_paths'] == []
    finally:
        team.close()
