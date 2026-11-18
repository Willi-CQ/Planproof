"""Pure public-schema fixtures: no model, rendering, I/O or inference needed."""
from copy import deepcopy
import json

import pytest
from jsonschema import Draft202012Validator

from tools import free_agent_prompt_contract as prompting


def contract():
    return {'router_target_schema': {'type': 'object', 'additionalProperties': False,
            'required': ['operation', 'description'], 'title': 'PUBLIC ANNOTATION',
            'examples': [{'operation': 'DO_NOT_COPY_CASE_VALUE', 'description': 'secret'}],
            'properties': {'operation': {'enum': ['count', 'abstain']},
                           'description': {'type': 'string', 'description': 'ANNOTATION'},
                           'title': {'const': {'description': 'LITERAL DATA MUST SURVIVE'}}}},
            'vision_target_schema': {'oneOf': [
                {'type': 'object', 'required': ['kind', 'coordinate_frame'],
                 'properties': {'kind': {'const': 'source_observation'},
                                'coordinate_frame': {'const': 'crop_normalized_0_1000'}}},
                {'type': 'object', 'required': ['kind', 'source_frame'],
                 'properties': {'kind': {'const': 'local_inventory'},
                                'source_frame': {'const': 'page_normalized_0_1000'}}}]}, 'tools': {}}


def test_schema_compaction_preserves_validation_and_literal_property_names():
    source = contract()['router_target_schema']
    compact = prompting.compact_schema(source)
    assert 'title' not in compact and 'examples' not in compact
    assert 'description' in compact['properties'] and 'title' in compact['properties']
    assert compact['properties']['title']['const'] == {'description': 'LITERAL DATA MUST SURVIVE'}
    cases = [{'operation': 'count', 'description': 'visible'}, {'operation': 'wrong', 'description': 'visible'},
             {'operation': 'count'}, {'operation': 'count', 'description': 12},
             {'operation': 'count', 'description': '', 'extra': True},
             {'operation': 'count', 'description': '', 'title': {'description': 'LITERAL DATA MUST SURVIVE'}}]
    assert [Draft202012Validator(source).is_valid(case) for case in cases] == [
        Draft202012Validator(compact).is_valid(case) for case in cases]


@pytest.mark.parametrize('task', ['router', 'vision'])
def test_conditioning_is_global_target_independent_idempotent_and_preserves_source_turns(task):
    global_contract = contract()
    original = deepcopy(global_contract)
    public = prompting.public_conditioning_contract(task, global_contract)
    turns = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Read visible source.'}]}]
    old = deepcopy(turns)
    # Per-case targets deliberately differ and are never arguments to the API.
    rows = [{'turns': turns, 'target': {'answer': 'secret-A'}}, {'turns': turns, 'target': {'answer': 'secret-B'}}]
    results = [prompting.condition_public_turns(task, row['turns'], public) for row in rows]
    assert results[0] == results[1] == prompting.condition_public_turns(task, results[0], public)
    assert results[0][1:] == old and turns == old and global_contract == original
    assert 'secret-A' not in json.dumps(results) and 'secret-B' not in json.dumps(results)
    assert 'DO_NOT_COPY_CASE_VALUE' not in json.dumps(results)
    assert results[0][0]['role'] == 'system' and public['conditioning_sha256'] in results[0][0]['content']
    assert 'Do not add a target wrapper' in results[0][0]['content']
    if task == 'vision':
        text = results[0][0]['content']
        assert 'source_observation' in text and 'local_inventory' in text
        assert 'crop_bbox_page_px' in text and 'source_size' in text
        assert 'crop_normalized_0_1000' in text and 'page_normalized_0_1000' in text


def test_conditioner_rejects_assistant_gold_records_conflicting_schema_and_modified_markers():
    public = prompting.public_conditioning_contract('router', contract())
    for turns in ([{'role': 'assistant', 'content': '{}'}], [{'role': 'user', 'content': 'Question', 'target': {}}]):
        with pytest.raises(ValueError):
            prompting.condition_public_turns('router', turns, public)
    with pytest.raises(ValueError):
        prompting.public_conditioning_contract('router', {**contract(), 'target': {'answer': 'secret'}})
    with pytest.raises(ValueError):
        prompting.condition_public_turns('vision', [{'role': 'user', 'content': 'Question'}], public)
    conditioned = prompting.condition_public_turns('router', [{'role': 'system', 'content': 'Public source instructions.'},
                                                             {'role': 'user', 'content': 'Question'}], public)
    conditioned[0]['content'] += ' tampered'
    with pytest.raises(ValueError, match='modified'):
        prompting.condition_public_turns('router', conditioned, public)
    changed = deepcopy(public)
    changed['target_schema']['required'] = []
    with pytest.raises(ValueError, match='changed'):
        prompting.condition_public_turns('router', [{'role': 'user', 'content': 'Question'}], changed)
