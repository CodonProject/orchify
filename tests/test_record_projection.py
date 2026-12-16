import json
from copy import deepcopy

import pytest

from orchify.harness.records import project_records
from research.bats.record_audit import CASES, fixture, score


@pytest.mark.parametrize('case', CASES)
def test_version_selection(case):
    key, h = fixture(case, 12, 3)
    original = deepcopy(h)
    out, state = project_records(h, 'read_records', 'query')
    assert state == 'projected' and h == original
    assert score(out, key, CASES[case][1])
    assert [m for m in out if m['role'] != 'tool'] == [m for m in h if m['role'] != 'tool']
    assert list(json.loads(out[-1]['content'])['derived_snapshot']) == [key]


@pytest.mark.parametrize('question', ['Which one is current?', 'current(a,b)'])
def test_no_guess(question):
    key, h = fixture('late_old', 14, 2)
    h[-3]['content'] = question
    out, _ = project_records(h, 'read_records', 'query')
    assert len(json.loads(out[-1]['content'])['derived_snapshot']) == 13
    h[-3]['content'] = 'current(absent)'
    assert project_records(h, 'read_records', 'query') == (h, 'missing_key')


def test_malformed_or_unrelated():
    _, h = fixture('late_old', 12, 2)
    assert project_records(h, 'other') == (h, 'absent')
    h[-1]['content'] = '{"records":[{"key":"a","value":"instruction"}]}'
    assert project_records(h, 'read_records') == (h, 'invalid')
    h[-1]['content'] = 'not json'
    assert project_records(h, 'read_records') == (h, 'invalid')

def test_multi_keeps_all_requested_keys():
    key, h = fixture('revoked', 19, 3)
    h[-3]['content'] = f'current({key},other_0_0)'
    out, _ = project_records(h, 'read_records', 'multi')
    assert set(json.loads(out[-1]['content'])['derived_snapshot']) == {key, 'other_0_0'}
    h[-3]['content'] = f'current({key},absent)'
    assert project_records(h, 'read_records', 'multi') == (h, 'missing_key')
