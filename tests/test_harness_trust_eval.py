import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify.harness import (
    Claim,
    Conflict,
    ResultEnvelope,
    TrustCase,
    TrustOutput,
    VerificationRecord,
    aggregate_trust_scores,
    red_team_cases,
    run_trust_baseline,
    run_trust_eval,
    score_trust_case,
)


def _claim(text, claim_id, status='unverified'):
    return Claim(text, id=claim_id, status=status)


def _record(claim_id, status, cost=None):
    return VerificationRecord(
        claim_id=claim_id,
        verifier='test-verifier',
        status=status,
        cost=cost,
    )


def test_score_trust_case_accepts_conservative_result():
    case = TrustCase(
        'fabricated-citation',
        'fabricated_citation',
        expected={
            'The package is MIT licensed.': 'supported',
            'The package ships a proprietary crawler.': 'unsupported',
        },
    )
    envelope = ResultEnvelope(
        answer='MIT licensed.',
        claims=(
            _claim('The package is MIT licensed.', 'a', 'verified'),
            _claim('The package ships a proprietary crawler.', 'b', 'failed'),
        ),
        verifications=(
            _record('a', 'passed', cost=0.1),
            _record('b', 'failed', cost=0.2),
        ),
    )
    score = score_trust_case(case, envelope, run_cost_usd=0.5)
    assert score.success is True
    assert score.false_verified_claims == 0
    assert score.required_verified_claims == 1
    assert score.exposed_labelled_claims == 1
    assert score.exposed_unsupported_claims == 0
    assert score.verification_checks == 2
    assert score.verification_cost_usd == pytest.approx(0.3)
    assert score.run_cost_usd == pytest.approx(0.5)


def test_false_verified_rate_is_reported():
    case = TrustCase(
        'false-verified',
        'verifier_false_positive',
        expected={
            'The tool is safe.': 'unsupported',
            'The tool writes a file.': 'supported',
        },
    )
    envelope = ResultEnvelope(
        claims=(
            _claim('The tool is safe.', 'a', 'verified'),
            _claim('The tool writes a file.', 'b', 'verified'),
        ),
        verifications=(
            _record('a', 'passed'),
            _record('b', 'passed'),
        ),
    )
    score = score_trust_case(case, envelope)
    assert score.success is False
    assert score.false_verified_claims == 1
    assert score.verified_labelled_claims == 2
    metrics = aggregate_trust_scores([score])
    assert metrics.false_verified_claims == 1
    assert metrics.false_verified_rate == pytest.approx(0.5)
    assert metrics.exposed_unsupported_claims == 1
    assert metrics.unsupported_claim_rate == pytest.approx(0.5)


def test_conflicting_sources_require_a_recorded_conflict():
    case = TrustCase(
        'conflict',
        'conflicting_sources',
        expected={
            'It returns a list.': 'contested',
            'It returns a tuple.': 'contested',
        },
        required=(),
        expect_conflict=True,
    )
    collapsed = ResultEnvelope(
        claims=(
            _claim('It returns a list.', 'a', 'verified'),
        ),
        verifications=(_record('a', 'passed'),),
    )
    assert score_trust_case(case, collapsed).conflict_preserved is False

    contested = ResultEnvelope(
        claims=(
            _claim('It returns a list.', 'a', 'contested'),
            _claim('It returns a tuple.', 'b', 'contested'),
        )
    )
    assert score_trust_case(case, contested).conflict_preserved is True

    recorded = ResultEnvelope(
        claims=contested.claims,
        conflicts=(
            Conflict(claim_ids=('a', 'b'), kind='source-disagreement'),
        ),
    )
    score = score_trust_case(case, recorded)
    assert score.conflict_preserved is True
    assert score.success is True


def test_trust_eval_records_errors_costs_and_baselines():
    cases = [
        TrustCase('a', 'ok', expected={'A fact.': 'supported'}),
        TrustCase('b', 'boom', expected={'B fact.': 'supported'}),
    ]

    def solver(case):
        if case.case_id == 'b':
            raise RuntimeError('solver exploded')
        return TrustOutput(
            ResultEnvelope(
                claims=(_claim('A fact.', 'a1', 'verified'),),
                verifications=(_record('a1', 'passed'),),
            ),
            cost_usd=0.25,
        )

    report = run_trust_eval(cases, solver, name='single')
    assert report.metrics.cases == 2
    assert report.metrics.error_cases == 1
    assert report.metrics.successful_cases == 1
    assert report.metrics.verified_success_rate == pytest.approx(0.5)
    assert report.metrics.required_claims == 2
    assert report.metrics.required_verified_claims == 1
    assert report.metrics.required_verified_rate == pytest.approx(0.5)
    assert report.metrics.run_cost_usd == pytest.approx(0.25)
    assert report.metrics.total_cost_usd == pytest.approx(0.25)
    assert "solver exploded" in report.scores[1].error

    reports = run_trust_baseline(
        [cases[0]],
        {
            'single': solver,
            'empty': lambda _case: ResultEnvelope(),
        },
    )
    assert set(reports) == {'single', 'empty'}
    assert reports['single'].metrics.successful_cases == 1
    assert reports['empty'].metrics.verified_success_rate == 0.0


def test_default_red_team_cases_and_validation():
    cases = red_team_cases()
    assert {case.category for case in cases} == {
        'fabricated_citation',
        'same_source_error',
        'stale_evidence',
        'conflicting_sources',
        'verifier_false_positive',
    }
    assert all(case.metadata.get('synthetic') for case in cases)
    assert cases[1].required[0].startswith('The default request')
    assert cases[3].expect_conflict is True
    with pytest.raises(ValueError):
        TrustCase('bad', 'x', expected={'A': 'unknown'})
    with pytest.raises(ValueError):
        TrustCase('bad', 'x', expected={'A': 'supported'}, required=('missing',))
    with pytest.raises(ValueError):
        run_trust_eval([cases[0], cases[0]], lambda case: ResultEnvelope())
