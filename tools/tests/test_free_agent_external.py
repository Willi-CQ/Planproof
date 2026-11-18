"""SIMULATED contract fixtures, not real drawing/model measurements."""
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
import tarfile

import pytest

from tools import free_agent_external as external


def rows(split='train'):
    return [{'id': f'{source}-{task}-{lang}-{i}', 'source_id': f'{source}-{task}-{lang}-{i}',
             'group_id': f'{source}-{task}-{lang}-{i}', 'task': task, 'language': lang, 'split': split,
             'label_status': 'derived_publisher_annotation', 'target': {'value': i},
             'provenance': {'dataset': source, 'stoa_material_used': False},
             'prompt': [{'role': 'user', 'content': f'{source}-{task}-{lang}-{i}'}],
             'completion': [{'role': 'assistant', 'content': 'SECRET'}],
             'messages': [{'role': 'user', 'content': str(i)}, {'role': 'assistant', 'content': 'SECRET'}],
             'images': [f'images/{split}/{source}-{i}.png']}
            for source in external.SOURCES for task in ('count', 'locate') for lang in ('en', 'de') for i in range(9)]


def test_balance_is_deterministic_order_independent_and_blind_to_gold():
    original = rows()
    selected, report = external.select_balanced(iter(original), 16, 'train')
    altered = deepcopy(original[::-1])
    for row in altered:
        row['target'] = {'value': 'WRONG'}
        row['completion'] = [{'role': 'assistant', 'content': 'WRONG'}]
    again, other = external.select_balanced(iter(altered), 16, 'train')
    assert [r['id'] for r in selected] == [r['id'] for r in again]
    assert report == other
    assert report['source_halves'] == {'FloorPlanCAD': 8, 'ResPlan': 8}
    assert len(report['strata']) == 8 and set(report['strata'].values()) == {2}
    assert report['unique_source_plans'] == 16


@pytest.mark.parametrize('change', ['split', 'stoa', 'cubicasa', 'insufficient'])
def test_sampler_rejects_wrong_admission(change):
    fixture = rows()
    if change == 'split':
        fixture[0]['split'] = 'test'
    elif change == 'stoa':
        fixture[0]['provenance']['stoa_material_used'] = True
    elif change == 'cubicasa':
        fixture[0]['provenance']['dataset'] = 'CubiCasa5K'
    else:
        fixture = fixture[:4]
    with pytest.raises(ValueError):
        external.select_balanced(iter(fixture), 16, 'train')


def test_public_projection_contains_no_gold_or_provenance_and_requires_validation():
    row = rows('validation')[0]
    row['annotation_path'] = 'SECRET'
    for task in external.TASKS:
        public = external.public_input(row, task)
        assert not {'completion', 'target', 'annotation_path', 'provenance'} & public.keys()
        assert 'SECRET' not in json.dumps(public)
        assert row['id'] == public['id']
    row['split'] = 'test'
    with pytest.raises(ValueError):
        external.public_input(row, 'vision')


def allocation():
    return {'schema': 'planproof-external-pilot-allocation-v1', 'paid_spend_eur': 0,
            'quota_observed_at': '2026-11-18T13:00:00Z', 'closed_actual_device_seconds': 30744,
            'development_device_seconds_max': 43200, 'reserved_final_device_seconds': 7200,
            'provider_remaining_hours': 25.74,
            'open_reservations': [{'task': t, 'reserved_device_seconds': 4800} for t in external.TASKS]}


def test_allocation_preserves_global_and_final_reserves():
    assert external.verify_allocation(allocation(), 'vision', datetime(2026, 11, 18, 13, 1, tzinfo=timezone.utc))['reserved_device_seconds'] == 4800


@pytest.mark.parametrize('field,value', [('paid_spend_eur', 1), ('closed_actual_device_seconds', 40000),
                                       ('reserved_final_device_seconds', 0), ('provider_remaining_hours', 1),
                                       ('quota_observed_at', '2026-11-18T11:00:00Z')])
def test_allocation_fails_closed(field, value):
    registry = allocation()
    registry[field] = value
    with pytest.raises(ValueError):
        external.verify_allocation(registry, 'router', datetime(2026, 11, 18, 13, 1, tzinfo=timezone.utc))


def package(tmp_path, extra=None):
    raw = b'{"x": 1}\n'
    hashes = {'contracts.json': external.hashlib.sha256(raw).hexdigest()}
    manifest = {'schema': external.DATA_PROTOCOL, 'shard_split': 'train',
                'other_split_images_or_answers_included': False, 'files': hashes}
    encoded = external.canonical(manifest).encode()
    path = tmp_path / 'fixture.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in [('contracts.json', raw), ('manifest.json', encoded), *([] if extra is None else [extra])]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path, {'sha256': external.env.digest(path), 'bytes': path.stat().st_size,
                  'manifest_sha256': external.hashlib.sha256(encoded).hexdigest(), 'files': 2}


def test_streaming_package_checks_all_bytes_and_scope(tmp_path):
    path, receipt = package(tmp_path)
    result = external.unpack_verified(path, receipt, 'train', tmp_path / 'valid')
    assert result['all_member_hashes_verified'] and result['members'] == 2
    with pytest.raises(ValueError):
        external.unpack_verified(path, receipt, 'test', tmp_path / 'forbidden')
    receipt['sha256'] = '0' * 64
    with pytest.raises(ValueError):
        external.unpack_verified(path, receipt, 'train', tmp_path / 'changed')


@pytest.mark.parametrize('name', ['images/validation/leak.png', '../escape', '/absolute', 'contracts.json'])
def test_streaming_package_rejects_other_split_traversal_or_duplicate(tmp_path, name):
    path, receipt = package(tmp_path, (name, b'bad'))
    with pytest.raises(ValueError):
        external.unpack_verified(path, receipt, 'train', tmp_path / 'rejected')


def test_failed_or_truncated_predictions_stay_in_task_denominators():
    for status in ('failed', 'truncated', 'not_run_budget', 'timed_out'):
        result = external.case_metrics({'status': status}, {'kind': 'count', 'value': 3}, 'vision', {})
        assert result['count_exact'] is False and result['exact_target'] is False


def test_count_scoring_requires_typed_category_and_actual_value():
    from tools.free_agent_real_data import contract
    gold = {'kind': 'count', 'category': 'door', 'value': 3, 'unit': 'count', 'objects': [],
            'coordinate_frame': 'image_normalized_0_1000', 'coverage': 'publisher_annotations'}
    record = {'status': 'answered', 'output': external.canonical(gold)}
    assert external.case_metrics(record, gold, 'vision', contract())['exact_target']
    wrong = {**gold, 'value': 2}
    assert not external.case_metrics({**record, 'output': external.canonical(wrong)}, gold, 'vision', contract())['count_exact']
    wrong['value'] = True
    assert not external.case_metrics({**record, 'output': external.canonical(wrong)}, gold, 'vision', contract())['schema_valid']


def test_owned_only_training_admission_is_unchanged_and_rejects_external(tmp_path):
    from tools.free_agent_train import admit_data
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'schema': external.DATA_PROTOCOL, 'protocol': external.DATA_PROTOCOL}))
    with pytest.raises(ValueError):
        admit_data('router', tmp_path, manifest)


def test_visual_prompt_identity_includes_actual_image_binding():
    fixture = rows()
    for row in fixture:
        row.pop('prompt')
        row['messages'] = [{'role': 'user', 'content': 'Same public text, different drawing'},
                           {'role': 'assistant', 'content': 'SECRET'}]
        row['images'] = [row['source_id'] + '.png']
    selected, report = external.select_balanced(iter(fixture), 16, 'train')
    assert len(selected) == report['unique_source_plans'] == 16


def test_rare_deduplicated_router_languages_can_share_a_plan_without_omission():
    fixture = rows()
    for source in external.SOURCES:
        for lang in ('en', 'de'):
            rare = deepcopy(next(r for r in fixture if r['provenance']['dataset'] == source and r['language'] == lang))
            rare.update(id=source + '-rare-' + lang, source_id=source + '-rare-plan', task='abstain')
            rare['prompt'] = [{'role': 'user', 'content': source + '-rare-' + lang}]
            fixture.append(rare)
    selected, report = external.select_balanced(iter(fixture), 24, 'train')
    assert len(selected) == 24
    assert len([r for r in selected if r['task'] == 'abstain']) == 4
    assert report['maximum_questions_per_plan'] == 2
    assert report['unique_source_plans'] == 22


def test_external_config_keeps_actual_context_and_separate_data_protocol(monkeypatch):
    from tools.free_agent_external_remote import training_config
    monkeypatch.setenv('PLANPROOF_TRAIN_EXECUTION_PROFILE', 'schemafull')
    cfg = training_config('vision', {'token_cap': 2304})
    assert cfg['data_protocol'] == external.DATA_PROTOCOL and cfg['protocol'] == external.PROTOCOL
    assert cfg['max_tokens'] == 2304 and cfg['amp_initial_scale'] == 128.0
    assert 'context_cap_evidence' not in cfg and 'profile_limits' not in cfg
