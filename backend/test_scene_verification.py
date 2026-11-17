import pytest

from scene_contracts import Coverage, DrawingScene, Fact
from scene_query import MissingEvidence, QueryPlan, execute
from scene_store import RevisionConflict
from scene_verification import compare, verify


@pytest.fixture
def drawing():
    return DrawingScene(key='drawing', revision=2, source_sha256='a'*64,
                        raster_sha256='b'*64, page_index=0, width=100, height=100,
                        recipe={}, objects=[
                            Fact(id='door1', category='door', bbox=[1, 1, 10, 10], method='detected', reader='fixture'),
                            Fact(id='door2', category='door', bbox=[20, 1, 30, 10], method='user', reader='reviewer')],
                        coverage=[Coverage(category='door', status='searched', reader='fixture')])


def plan(ids=None):
    return QueryPlan.model_validate({'queries': {'count': {'operation': 'count', 'selection': {'category': 'door', 'ids': ids or []}}}})


def request(scene, calculation):
    return {'expected_revision': scene.revision, 'source_sha256': scene.source_sha256, 'computation': calculation}


def test_replay_is_source_bound_and_not_a_visual_accuracy_claim(drawing):
    original = execute(drawing, plan())
    receipt = verify(drawing, request(drawing, original))
    assert receipt['matched'] and receipt['model_calls'] == 0
    assert receipt['visual_grounding'] == 'requires_independent_review'
    assert {o['id'] for o in receipt['objects']} == {'door1', 'door2'}
    assert not receipt['scene_modified']


@pytest.mark.parametrize('field,value', [('value', 9), ('unit', 'm2'), ('object_ids', ['door1']), ('steps', [])])
def test_tampered_proof_does_not_match(drawing, field, value):
    calculation = execute(drawing, plan())
    calculation[field] = value
    assert not verify(drawing, request(drawing, calculation))['matched']


def test_replay_refuses_stale_or_other_source(drawing):
    calculation = execute(drawing, plan())
    stale = request(drawing, calculation)
    stale['expected_revision'] = 1
    with pytest.raises(RevisionConflict):
        verify(drawing, stale)
    other = request(drawing, calculation)
    other['source_sha256'] = 'c'*64
    with pytest.raises(ValueError, match='different original source'):
        verify(drawing, other)


def test_comparison_is_counterfactual_not_correction(drawing):
    original = drawing.model_dump()
    result = compare(drawing, {'expected_revision': 2, 'source_sha256': 'a'*64,
                              'original': plan().model_dump(), 'proposed': plan(['door1']).model_dump()})
    assert result['original']['value'] == 2 and result['proposed']['value'] == 1
    assert result['removed_ids'] == ['door2'] and result['added_ids'] == []
    assert result['value_delta'] == -1
    assert drawing.model_dump() == original


def test_missing_coverage_cannot_be_verified_into_zero(drawing):
    drawing.coverage = []
    with pytest.raises(MissingEvidence):
        compare(drawing, {'expected_revision': 2, 'source_sha256': 'a'*64,
                          'original': plan().model_dump(), 'proposed': plan().model_dump()})
