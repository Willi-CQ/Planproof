"""Contract repair regressions; run only on private free remote CPU."""
import json

import pytest

from tools import free_agent_grounding as g
from tools import free_agent_visual_identity as identity


def fixture():
    context = g.public_context('Identify the annotated object whose bounding box is [100,200,500,800].',
                               [100, 200, 500, 800], source_id='SIMULATED:public', source_image_sha256='a'*64,
                               image_size=[1000, 1000], source_kind='publisher_CAD_raster', coverage='publisher_annotations')
    view = {'source_id': context['source_id'], 'source_image_sha256': 'a'*64, 'source_bbox': [0, 100, 600, 900],
            'image_size': [600, 800], 'view_id': 'SIMULATED:view', 'raster_sha256': 'b'*64}
    return context, view


def test_unknown_identity_is_not_supplied_as_a_requested_category():
    context, view = fixture()
    turns = identity.prompt(context, view)
    public = json.loads(turns[1]['content'][1]['text'])
    assert not {'requested_category', 'class', 'target', 'objects'} & set(public)
    assert public['query_bbox_in_this_image'] == [1000/6, 125, 2500/3, 875]
    assert 'object' not in identity.SPECIFIC_CLASSES
    # The closed v2 prompt/API remains unchanged and separately named.
    old = g.vision_prompt(context, view)
    assert json.loads(old[1]['content'][1]['text'])['requested_category'] == 'object'


@pytest.mark.parametrize('value', ['object', 'room', 'text', 'metric_area', 'unknown', 0])
def test_generic_or_fabricated_identity_is_never_accepted(value):
    context, view = fixture()
    result = identity.assemble({'class': value}, context, view)
    assert result['status'] == 'invalid' and result['answer'] is None


def test_model_class_is_used_once_without_forging_location_evidence():
    context, view = fixture()
    result = identity.assemble('{"class":"window"}', context, view)
    assert result['status'] == 'candidate'
    assert result['answer']['category'] == result['answer']['value'] == 'window'
    assert result['answer']['objects'] == []
    assert result['evidence']['query_bbox'] == context['region']
    assert not result['evidence']['independent_localization']
    assert not result['qualified'] and not result['model_accuracy_verified']


def test_uncertainty_is_explicit_and_does_not_become_a_class():
    context, view = fixture()
    result = identity.assemble({'class': None}, context, view)
    assert result['status'] == 'unresolved' and result['answer'] is None


def test_hidden_fields_wrong_source_and_unseen_query_are_rejected():
    context, view = fixture()
    assert identity.assemble({'class': 'window', 'target': 'bed'}, context, view)['status'] == 'invalid'
    assert identity.assemble({'class': 'window'}, {**context, 'target': 'bed'}, view)['status'] == 'invalid'
    assert identity.assemble({'class': 'window'}, context, {**view, 'source_image_sha256': 'c'*64})['status'] == 'invalid'
    assert identity.assemble({'class': 'window'}, context, {**view, 'source_bbox': [0, 0, 50, 1000]})['status'] == 'invalid'
