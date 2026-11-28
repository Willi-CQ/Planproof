"""Research-worker contract checks; executed only on the private CPU worker."""
from copy import deepcopy
import io

import pytest

from tools import free_agent_grounding as g
from tools import free_agent_grounding_remote as remote
from tools import free_agent_grounding_score as scorer


def row(source, task, language, ordinal, value=1):
    q = {'classify': 'Identify the annotated object whose bounding box is [100,100,200,200].',
         'locate': 'Locate every annotated window instance. Return all bounding boxes.',
         'count': 'How many annotated window instances are visible in this complete image?'}[task]
    if language == 'de':
        q = {'classify': 'Bestimme die Klasse des annotierten Objekts mit Rahmen [100,100,200,200].',
             'locate': 'Lokalisiere alle annotierten Instanzen der Klasse Fenster und gib alle Rahmen zurück.',
             'count': 'Wie viele annotierte Instanzen der Klasse Fenster sind in diesem vollständigen Bild sichtbar?'}[task]
    return {'id': f'{source}-{task}-{language}-{ordinal}', 'source_id': f'{source}:{ordinal}',
            'group_id': f'{source}-group-{ordinal}', 'task': task, 'language': language,
            'question': q, 'query_region': [100, 100, 200, 200] if task == 'classify' else None,
            'target': {'value': value}, 'provenance': {'dataset': source, 'source_image_sha256': 'a'*64,
            'image_size': [640, 480], 'source_kind': 'publisher_CAD_raster', 'coverage': 'publisher_annotations'}}


def test_selection_frozen_disjoint_with_positive_zero_language_balance():
    candidates = [row(source, task, lang, i, i % 2) for source in ('FloorPlanCAD', 'ResPlan')
                  for task in ('classify', 'locate', 'count') for lang in ('en', 'de') for i in range(30)]
    old = {'FloorPlanCAD-group-0', 'ResPlan-group-0'}
    a = remote.select_packet(candidates, old, 'A')
    b = remote.select_packet(candidates, old | {r['group_id'] for r in a}, 'B')
    assert len(a) == 16 and len(b) == 8
    assert not {r['group_id'] for r in a} & {r['group_id'] for r in b}
    assert not {r['group_id'] for r in a+b} & old
    assert a == remote.select_packet(list(reversed(candidates)), old, 'A')
    assert sum(r['language'] == 'en' for r in a) == 8
    assert sum(r['task'] == 'count' and r['target']['value'] == 0 for r in a) == 2


def test_selection_no_hidden_prediction_dependency():
    with pytest.raises(ValueError, match='No uninspected group'):
        remote.select_packet([], set(), 'A')
    assert remote.GATE['minimum_classification_net_gain'] == 2
    assert remote.GATE['minimum_free_grounding_tp_gain'] == 1


def test_partial_objects_are_not_negative_training_labels():
    assert remote.intersects([400, 100, 600, 200], [0, 0, 550, 1000])
    assert not remote.contained([400, 100, 600, 200], [0, 0, 550, 1000])
    assert not remote.intersects([550, 100, 600, 200], [0, 0, 550, 1000])


def test_crop_edge_count_ambiguity_never_becomes_zero():
    base = {'source_id': 'source', 'source_image_sha256': 'a'*64, 'view_id': 'detail',
            'source_bbox': [0, 0, 550, 1000]}
    detail = {'status': 'answered', 'view': base,
              'parsed': {'kind': 'locate', 'objects': [{'category': 'window', 'bbox': [900, 100, 1000, 200]}]}}
    full = {'status': 'answered', 'view': {**base, 'source_bbox': [0, 0, 1000, 1000], 'view_id': 'full'},
            'parsed': {'kind': 'locate', 'objects': []}}
    result = g.merge_inventory([full, detail], category_name='window')
    assert result['status'] == 'incomplete' and result['value'] is None
    witness = deepcopy(full)
    witness['parsed']['objects'] = [{'category': 'window', 'bbox': [495, 100, 550, 200]}]
    result = g.merge_inventory([witness, detail], category_name='window')
    assert result['status'] == 'candidate' and result['value'] == 1


def test_public_packet_contains_replayable_original_and_no_heldout_keys(tmp_path):
    from PIL import Image
    source = io.BytesIO()
    Image.new('RGB', (511, 231), 'white').save(source, format='PNG')
    sample = row('FloorPlanCAD', 'classify', 'en', 1)
    sample['id'] = 'floorplancad:0000-0002-q001-en'
    sample['split'] = 'validation'
    entry = remote.write_views(sample, source.getvalue(), tmp_path)
    assert not {'target', 'objects', 'annotation_path', 'provenance'} & set(entry)
    assert (tmp_path / entry['source']).read_bytes() == source.getvalue()
    assert entry['context']['image_size'] == [511, 231]
    for arm, views in entry['arms'].items():
        for index, item in enumerate(views):
            raw, replay = g.execute_crop(tmp_path / entry['source'], entry['context'],
                                         g.choose_views(entry['context'], arm)[index], item['view']['view_id'])
            assert replay == item['view']
            assert raw == (tmp_path / item['image']).read_bytes()
            from tools.free_agent_environment import safe_file
            assert safe_file(tmp_path, item['image']).is_file()
    assert safe_file(tmp_path, entry['source']).is_file()


def test_closed_metrics_do_not_credit_supplied_classification_box():
    sample = row('FloorPlanCAD', 'classify', 'en', 1)
    sample['target'] = {'category': 'window', 'objects': [{'category': 'window', 'bbox': [100, 100, 200, 200]}]}
    metric = scorer.evaluate(sample, {'status': 'candidate', 'answer': {'kind': 'classify', 'category': 'window', 'value': 'window', 'objects': sample['target']['objects']}}, {})
    assert metric['success'] and 'matched' not in metric and 'expected' not in metric


def test_closed_count_uses_original_annotations_for_grounding():
    sample = row('FloorPlanCAD', 'count', 'en', 1)
    sample['target'] = {'category': 'window', 'value': 1, 'objects': []}
    annotation = {'objects': [{'category': 'window', 'bbox': [1, 2, 20, 30]}]}
    metric = scorer.evaluate(sample, {'status': 'candidate', 'inventory': {'value': 0, 'objects': []}}, annotation)
    assert not metric['success'] and metric['wrong_numeric']
    assert metric['expected'] == 1 and metric['matched'] == 0


def test_format_only_or_zero_shortcuts_cannot_pass_training_gate():
    cases = [{'task': 'classify', 'source': source, 'success': False, 'status': 'candidate'}
             for source in ('FloorPlanCAD', 'ResPlan')]
    summary = scorer.summarize(cases)
    result = scorer.progress_gate(summary, summary, [{'full': c, 'crop': c} for c in cases])
    assert not result['passed']
    assert not result['checks']['classification_net_gain']
    assert not result['checks']['free_grounding_tp_gain']


def test_classifier_output_geometry_is_mapped_to_original_without_repairing_label():
    sample = row('FloorPlanCAD', 'classify', 'en', 1)
    context = remote.context_for(sample, 'a'*64, [1000, 800])
    view = {'source_id': sample['source_id'], 'source_image_sha256': 'a'*64,
            'source_bbox': [100, 200, 500, 800]}
    raw = {'kind': 'classify', 'category': 'bed', 'value': 'bed',
           'objects': [{'category': 'bed', 'bbox': [100, 100, 300, 400]}]}
    answer, provenance = g.source_answer(raw, context, view)
    assert answer['objects'][0]['bbox'] == [140, 260, 220, 440]
    assert answer['category'] == answer['value'] == 'bed'
    assert raw['objects'][0]['bbox'] == [100, 100, 300, 400]
    assert provenance['source_id'] == sample['source_id']
    with pytest.raises(ValueError, match='not bound'):
        g.source_answer(raw, context, {**view, 'source_image_sha256': 'b'*64})
