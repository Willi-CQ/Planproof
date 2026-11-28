"""Real synthetic PDFs exercise measurement replay independently of stored m2."""
import json

import pytest

from scene_query import MissingEvidence, QueryPlan, execute
from scene_contracts import Coverage
from scene_readers import build_scene, recipe
from scene_verification import verify
from test_scene_scale_qualification import scaled_pdf


def measurement(scene):
    plan = QueryPlan.model_validate({'queries': {'area': {'operation': 'sum', 'quantity': 'm2',
                                   'selection': {'category': 'room', 'number': '1.01'}}}, 'unit': 'm2'})
    calculation = execute(scene, plan)
    return {'expected_revision': scene.revision, 'source_sha256': scene.source_sha256, 'computation': calculation}


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_actual_pdf_measurement_replays_through_rotation_crop_and_paper_units(rotation):
    scene = build_scene(scaled_pdf(rotation=rotation), 0, recipe())
    receipt = verify(scene, measurement(scene))
    assert receipt['matched'] and receipt['model_calls'] == 0
    replay, = receipt['measurement_replays']
    # Independently expressed physical sides: 200/150 PDF points at 1:100.
    assert replay['value_m2'] == pytest.approx((200/72*2.54)*(150/72*2.54), rel=1e-6)
    assert replay['paper_format'] == 'A3' and replay['denominator'] == 100
    assert not replay['independently_calibrated']
    room = next(obj for obj in receipt['objects'] if obj['category'] == 'room')
    assert room['polygon'] and room['basis']['area_derivation']


def test_comma_decimal_scale_matches_the_reader_without_a_locale_assumption():
    scene = build_scene(scaled_pdf(scale='Scale 1:50,5'), 0, recipe())
    receipt = verify(scene, measurement(scene))
    assert receipt['matched']
    replay, = receipt['measurement_replays']
    assert replay['denominator'] == 50.5
    assert replay['value_m2'] == pytest.approx(200*150*(50.5*.0254/72)**2, rel=1e-6)


@pytest.fixture
def measured():
    return build_scene(scaled_pdf(), 0, recipe())


@pytest.mark.parametrize('target', ['quantity', 'result_m2', 'polygon_area_px2', 'denominator',
                                    'pdf_to_canonical_determinant', 'metres_per_pdf_point'])
def test_arithmetic_self_consistency_cannot_hide_a_changed_geometry_derivation(measured, target):
    room = next(obj for obj in measured.objects if obj.category == 'room')
    if target == 'quantity':
        room.quantities['m2'] += 1
    else:
        data = json.loads(room.attributes['area_derivation'])
        data[target] *= 2
        room.attributes['area_derivation'] = json.dumps(data)
    # The supplied scalar is recomputed from the corrupt stored m2, so ordinary
    # sum replay alone would match. Independent geometry replay must refuse it.
    with pytest.raises(MissingEvidence):
        verify(measured, measurement(measured))


@pytest.mark.parametrize('target', ['scale_text', 'paper_text', 'media_box', 'page_transform',
                                    'boundary', 'missing_evidence', 'ocr_declaration'])
def test_measurement_requires_original_source_physical_and_visible_anchors(measured, target):
    room = next(obj for obj in measured.objects if obj.category == 'room')
    scale = next(obj for obj in measured.objects if obj.category == 'scale_anchor')
    by_id = {obj.id: obj for obj in measured.objects}
    if target == 'scale_text':
        by_id[scale.attributes['scale_text_id']].label = 'Scale 1:200'
    elif target == 'paper_text':
        by_id[scale.attributes['paper_text_id']].label = 'Format A4'
    elif target == 'media_box':
        scale.attributes['media_box_width_pt'] *= .5
    elif target == 'page_transform':
        by_id['page'].attributes['pdf_view_width_pt'] *= .5
    elif target == 'boundary':
        boundary = by_id[json.loads(room.attributes['area_derivation'])['boundary_id']]
        boundary.polygon = [[0, 0], [2, 0], [2, 2], [0, 0]]
    elif target == 'missing_evidence':
        room.evidence_ids.remove(scale.id)
    else:
        by_id[scale.attributes['scale_text_id']].attributes['ocr_proposal'] = True
    with pytest.raises(MissingEvidence):
        verify(measured, measurement(measured))


def test_explicit_user_quantity_is_not_presented_as_replayed_geometry(measured):
    room = next(obj for obj in measured.objects if obj.category == 'room')
    room.method, room.reader = 'user', 'user-correction'
    room.attributes['correction_note'] = 'Explicit synthetic user measurement override'
    room.quantities['m2'] = 99
    receipt = verify(measured, measurement(measured))
    assert receipt['matched'] and receipt['calculation']['value'] == 99
    assert not receipt['measurement_replays']
    assert next(obj for obj in receipt['objects'] if obj['id'] == room.id)['method'] == 'user'


def test_count_or_text_does_not_claim_or_require_an_unused_area_derivation(measured):
    room = next(obj for obj in measured.objects if obj.category == 'room')
    room.quantities['m2'] += 1  # Unrelated to the recorded count request.
    measured.coverage.append(Coverage(category='room', status='searched', reader='synthetic-inventory'))
    calculation = execute(measured, QueryPlan.model_validate({'queries': {'count': {
        'operation': 'count', 'selection': {'category': 'room'}}}}))
    receipt = verify(measured, {'expected_revision': measured.revision, 'source_sha256': measured.source_sha256,
                                'computation': calculation})
    assert receipt['matched'] and calculation['value'] == 1 and not receipt['measurement_replays']
