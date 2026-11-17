"""Executable procedural data invariants; run on the authorized remote CPU."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import jsonschema
from PIL import Image, ImageFont
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))
import free_agent_data as data  # noqa: E402


FONT = Path(os.environ.get('PLANPROOF_FREE_FONT_PATH') or '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')


def rendered(tmp_path, family=0, variant=0):
    spec = data.scene_spec(family, variant)
    image = data.render(spec, tmp_path / 'source', FONT)
    source_hash = sha256((tmp_path / 'source/page.png').read_bytes()).hexdigest()
    return spec, image, source_hash


def test_complete_family_assignment_precedes_every_language_and_geometry_variant():
    groups = {split: set() for split in data.SPLITS}
    styles = {split: set() for split in data.SPLITS}
    for family in range(10):
        for variant in (0, 1, 17):
            source = data.scene_spec(family, variant)
            groups[source['split']].add(source['group_id'])
            styles[source['split']].add(source['style']['family'])
            for language in data.LANGUAGES:
                assert len(data.QUESTIONS[language]) == 8
    assert [len(groups[split]) for split in data.SPLITS] == [8, 1, 1]
    for index, left in enumerate(data.SPLITS):
        for right in data.SPLITS[index + 1:]:
            assert not groups[left] & groups[right]
            assert not styles[left] & styles[right]
    with pytest.raises(ValueError):
        data.family_split(10)


def test_deterministic_construction_varies_sources_without_sibling_split_leakage():
    assert data.canonical(data.scene_spec(2, 5)) == data.canonical(data.scene_spec(2, 5))
    assert data.digest(data.scene_spec(2, 5)) != data.digest(data.scene_spec(2, 6))
    assert data.scene_spec(2, 5)['group_id'] == data.scene_spec(2, 6)['group_id']
    with pytest.raises(ValueError):
        data.scene_spec(2, -1)


@pytest.mark.parametrize('family', range(10))
def test_real_render_and_all_programs_replay_against_construction_facts(tmp_path, family):
    spec, image, source_hash = rendered(tmp_path, family, 1)
    assert image.size == (1000, 800)
    assert Image.open(tmp_path / 'source/page.png').format == 'PNG'
    assert '<svg' in (tmp_path / 'source/page.svg').read_text(encoding='utf-8')
    tasks = list(data.tasks(spec, 'en'))
    data.validate_oracle(spec, source_hash, tasks)
    assert tasks[0]['oracle_result']['value'] == sum(item['category'] == 'window' for item in spec['symbols'])
    selected = tasks[1]['target']['scope']['within']
    assert tasks[1]['oracle_result']['value'] == sum(item['category'] == 'door' and item['room_id'] == selected for item in spec['symbols'])
    assert tasks[2]['oracle_result']['value'] == sum(item['category'] == 'window' and item['room_id'] != selected for item in spec['symbols'])
    assert tasks[3]['oracle_result']['value'] > 0
    assert tasks[4]['oracle_result']['value'] > 0
    assert tasks[5]['oracle_result']['value'] == next(item['text'] for item in spec['anchors'] if item['id'] in tasks[5]['target']['scope']['ids'])
    assert tasks[7]['expected_abstention'] and tasks[7]['oracle_plan'] is None
    for task in tasks:
        jsonschema.validate(task['target'], data.TARGET_SCHEMA)
        for step in task['target']['steps']:
            jsonschema.validate(step['arguments'], data.TOOLS[step['tool']])


def test_missing_dimensions_does_not_erase_printed_area_or_turn_into_guessed_geometry(tmp_path):
    spec, _, source_hash = rendered(tmp_path, variant=0)
    tasks = list(data.tasks(spec, 'de'))
    data.validate_oracle(spec, source_hash, tasks)
    assert tasks[3]['oracle_result']['value'] > 0
    assert tasks[4]['target']['operation'] == 'abstain' and tasks[4]['oracle_plan'] is None
    assert tasks[6]['oracle_result']['value'] == 0
    assert tasks[7]['target']['operation'] == 'abstain'
    changed = deepcopy(spec)
    changed['dimensions_available'] = True
    with pytest.raises(ValueError, match='contradicts'):
        data.validate_oracle(changed, source_hash, [tasks[4]])


def test_router_projection_never_contains_oracle_answers_or_hidden_scene_labels(tmp_path):
    spec, _, source_hash = rendered(tmp_path, variant=1)
    task = next(data.tasks(spec, 'en'))
    record = {'id': 'row', 'group_id': spec['group_id'], 'scene_family': spec['scene_family'], 'split': spec['split'],
              'language': 'en', 'provenance': {'source_sha256': source_hash}, 'available_tools': list(data.TOOLS),
              'question': task['question'], 'target': task['target'], 'label_status': 'executable_gold',
              'source_facts': {'observations': {'source_sha256': source_hash}, 'oracle': {'secret_result': 'NEVER_IN_PROMPT'},
                               'scene': {'inaccessible_gold': 'NEVER_IN_PROMPT'}}}
    projected = data.projected_router(record)
    assert 'NEVER_IN_PROMPT' not in data.canonical(projected)
    assert json.loads(projected['completion'][0]['content']) == projected['target']


def test_visual_crops_bind_observations_and_complete_local_counts_to_source(tmp_path):
    spec, image, _ = rendered(tmp_path, variant=0)
    rows = list(data.vision_records(spec, image, Path('source'), tmp_path, {'origin': data.VERSION}))
    assert len(rows) == 14
    assert {row['language'] for row in rows} <= {'en', 'de'}
    for row in rows:
        jsonschema.validate(row['target'], data.VISION_TARGET_SCHEMA)
        assert json.loads(row['messages'][-1]['content']) == row['target']
        crop = Image.open(tmp_path / row['images'][0])
        assert 0 < crop.width < 1000 and 0 < crop.height < 800
        if row['target']['kind'] == 'local_inventory':
            assert row['target']['count'] == len(row['target']['objects'])
            for item in row['target']['objects']:
                assert 0 <= item['bbox'][0] < item['bbox'][2] <= 1000
                assert 0 <= item['bbox'][1] < item['bbox'][3] <= 1000
    assert any(row['target']['kind'] == 'local_inventory' and row['target']['category'] == 'toilet'
               and row['target']['count'] == 0 for row in rows)


def test_tool_subset_is_actual_drawing_agent_schema():
    from question_agent import declarations
    declared = {tool.name: tool.parameters_json_schema for tool in declarations('auto', True, native_text=True, native_vectors=True, orchestrated=True)}
    for name, schema in data.TOOLS.items():
        assert declared[name] == schema


def test_build_manifests_bind_all_streams_sources_and_draft_admission(tmp_path, monkeypatch):
    output = tmp_path / 'packet'
    monkeypatch.setattr(data, 'require_remote', lambda path: Path(path))
    monkeypatch.setenv('PLANPROOF_FREE_FONT_PATH', str(FONT))
    manifest = data.build(output, variants=1, router_train=8, vision_train=8)
    assert manifest['render']['font_sha256'] == data.digest(FONT.read_bytes())
    assert manifest['tool_contract_path'] == 'tool-contract.json'
    contract = json.loads((output / manifest['tool_contract_path']).read_text(encoding='utf-8'))
    assert data.digest(contract) == manifest['contract_sha256']
    for relative, expected in manifest['files'].items():
        assert data.digest((output / relative).read_bytes()) == expected
    groups = {}
    for split in data.SPLITS:
        for kind in ('router', 'vision'):
            rows = [json.loads(line) for line in (output / kind / (split + '.jsonl')).read_text(encoding='utf-8').splitlines()]
            for row in rows:
                assert row['split'] == split and row['language'] in ('en', 'de')
                assert row['label_status'] == 'executable_gold'
                assert groups.setdefault(row['group_id'], split) == split
                proof = row['provenance']
                assert proof['source_sha256'] == manifest['files'][proof['source_path']]
                assert proof['scene_spec_sha256'] == manifest['files'][proof['scene_spec_path']]
                assert proof['tool_contract_sha256'] == manifest['contract_sha256']
                assert proof['not_stoa'] and proof['review_status'] == 'synthetic_oracle'
    canonical = [json.loads(line) for line in (output / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
    assert any(row['language'] == 'fi' and row['label_status'] == 'draft_not_trainable' for row in canonical)
    assert all(row['label_status'] == 'draft_not_trainable' for row in canonical if row['language'] in ('fi', 'fr'))
    evaluation = [json.loads(line) for line in (output / manifest['evaluation_paths']['training_source_test']).read_text(encoding='utf-8').splitlines()]
    assert evaluation and all(row['split'] == 'training_source_test' for row in evaluation)
    assert any(row['expected']['abstain'] for row in evaluation)
    assert any(row['expected']['unit'] == 'm2' and not row['expected']['abstain'] for row in evaluation)
    assert all('source_facts' not in row and 'target' not in row for row in evaluation)
    inputs = [json.loads(line) for line in (output / manifest['evaluation_input_paths']['training_source_test']).read_text(encoding='utf-8').splitlines()]
    assert {row['id'] for row in inputs} == {row['id'] for row in evaluation}
    assert all(set(row) == {'id', 'group_id', 'scene_family', 'split', 'language', 'question', 'kind', 'unit', 'source_path', 'source_sha256'} for row in inputs)
    assert next(row for row in inputs if row['id'].endswith('-en-q7'))['kind'] == 'count'
    image_owners = {}
    for split in data.SPLITS:
        rows = [json.loads(line) for line in (output / 'vision' / (split + '.jsonl')).read_text(encoding='utf-8').splitlines()]
        for row in rows:
            identity = manifest['files'][row['images'][0]]
            assert image_owners.setdefault(identity, split) == split
    with pytest.raises(ValueError, match='overwrite'):
        data.build(output, variants=1, router_train=8, vision_train=8, font_path=FONT)


def test_remote_guard_and_bounds_fail_before_rendering(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'is_dir', lambda unused: False)
    with pytest.raises(RuntimeError, match='remote worker'):
        data.require_remote(tmp_path)


def test_explicit_unavailable_font_does_not_fall_back_or_download(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'require_remote', lambda path: Path(path))
    monkeypatch.setenv('PLANPROOF_FREE_FONT_PATH', str(tmp_path / 'missing-pinned-font.ttf'))
    with pytest.raises(ValueError, match='explicit available Unicode font'):
        data.build(tmp_path / 'packet', variants=1, router_train=1, vision_train=1)


def test_rendered_source_spec_hash_changes_when_observation_is_tampered(tmp_path):
    spec, _, _ = rendered(tmp_path, variant=1)
    original = data.digest((tmp_path / 'source/scene.json').read_bytes())
    spec['anchors'][0]['text'] = 'TAMPERED'
    assert data.digest(spec) != original
    font = ImageFont.truetype(str(FONT), 16)
    assert font.getbbox('Küche')[2] > 0


def test_cross_split_crop_collision_exclusion_preserves_original_families_and_refills(tmp_path):
    for name, body in [('train.png', b'IDENTICAL'), ('validation-collision.png', b'IDENTICAL'),
                       ('validation-unique.png', b'UNIQUE-VAL'), ('test-collision.png', b'UNIQUE-VAL'), ('test-unique.png', b'UNIQUE-TEST')]:
        (tmp_path / name).write_bytes(body)
    streams = {'train': [{'id': 't', 'group_id': 'train-family', 'images': ['train.png']}],
               'training_source_validation': [{'id': 'collision-v', 'group_id': 'validation-family', 'images': ['validation-collision.png']},
                                              {'id': 'v', 'group_id': 'validation-family', 'images': ['validation-unique.png']}],
               'training_source_test': [{'id': 'collision-s', 'group_id': 'test-family', 'images': ['test-collision.png']},
                                        {'id': 's', 'group_id': 'test-family', 'images': ['test-unique.png']}]}
    report = data.deduplicate_visual_splits(streams, tmp_path)
    assert [row['id'] for row in streams['training_source_validation']] == ['v']
    assert [row['id'] for row in streams['training_source_test']] == ['s']
    assert streams['training_source_validation'][0]['group_id'] == 'validation-family'
    assert report['training_source_validation']['excluded_cross_split_crop_duplicates'] == 1
    assert report['training_source_test']['excluded_cross_split_crop_duplicates'] == 1
