"""Pure, global-schema-only public prompt conditioning shared by train and eval.

No row targets, examples, files, model calls or dataset selection enter this API.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

PROTOCOL = 'planproof-public-output-contract-v2'
MARKER = '[PLANPROOF_PUBLIC_OUTPUT_CONTRACT_V2:'
ANNOTATIONS = {'title', 'description', 'examples', 'default', '$comment'}
SCHEMA_MAPS = {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas'}
SCHEMA_LISTS = {'allOf', 'anyOf', 'oneOf', 'prefixItems'}
SCHEMA_SINGLE = {'additionalProperties', 'unevaluatedProperties', 'propertyNames', 'contains', 'not',
                 'if', 'then', 'else', 'additionalItems', 'unevaluatedItems', 'contentSchema'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def sha256(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def compact_schema(schema):
    """Remove annotations only at schema positions, never named properties/data.

    In particular enum/const/default-like property names remain literal data;
    indiscriminately dropping keys recursively changes JSON Schema validation.
    """
    if type(schema) is bool:
        return schema
    if not isinstance(schema, dict):
        raise ValueError('Normative JSON Schema must be an object or boolean')
    result = {}
    for key, value in schema.items():
        if key in ANNOTATIONS:
            continue
        if key in SCHEMA_MAPS:
            result[key] = {name: compact_schema(child) for name, child in value.items()}
        elif key in SCHEMA_LISTS:
            result[key] = [compact_schema(child) for child in value]
        elif key == 'items':
            result[key] = [compact_schema(child) for child in value] if isinstance(value, list) else compact_schema(value)
        elif key in SCHEMA_SINGLE:
            result[key] = compact_schema(value)
        elif key == 'dependencies':
            result[key] = {name: deepcopy(child) if isinstance(child, list) else compact_schema(child)
                           for name, child in value.items()}
        else:
            result[key] = deepcopy(value)
    canonical(result)
    return result


def public_conditioning_contract(task, global_tool_contract):
    if task not in ('router', 'vision'):
        raise ValueError('Unknown public output contract task')
    allowed = {'version', 'tools', 'router_target_schema', 'vision_target_schema',
               'tool_source_sha256', 'query_source_sha256', 'target_format'}
    if not isinstance(global_tool_contract, dict) or set(global_tool_contract) - allowed:
        raise ValueError('Only the global tool contract is accepted; no row or gold fields')
    key = task + '_target_schema'
    if key not in global_tool_contract:
        raise ValueError('Required global output schema is absent')
    public = {'protocol': PROTOCOL, 'task': task, 'target_schema': compact_schema(global_tool_contract[key]),
              'source_contract_sha256': sha256(global_tool_contract)}
    public['conditioning_sha256'] = sha256(public)
    return public


def validate_public_contract(task, contract):
    if not isinstance(contract, dict) or set(contract) != {'protocol', 'task', 'target_schema', 'source_contract_sha256', 'conditioning_sha256'}:
        raise ValueError('Only a global public conditioning contract is accepted')
    if contract['protocol'] != PROTOCOL or contract['task'] != task or task not in ('router', 'vision'):
        raise ValueError('Public prompt protocol or task mismatch')
    for key in ('source_contract_sha256', 'conditioning_sha256'):
        value = contract[key]
        if not isinstance(value, str) or len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            raise ValueError('Public contract identity is not a SHA256')
    if contract['conditioning_sha256'] != sha256({key: value for key, value in contract.items() if key != 'conditioning_sha256'}):
        raise ValueError('Public conditioning contract changed')
    if compact_schema(contract['target_schema']) != contract['target_schema']:
        raise ValueError('Public schema must already be canonical and annotation-free')
    return contract


def instruction(task, contract):
    validate_public_contract(task, contract)
    text = (MARKER + contract['conditioning_sha256'] + ']\n'
            'Return exactly one JSON object at the schema root. Do not add a target wrapper, Markdown, explanations or extra fields. '
            'Use the required JSON types and literal enum/const values exactly. All case-specific values must come only from the supplied source/question.\n')
    if task == 'vision':
        text += ('For source reading/identification use source_observation; for complete-crop object counting/location use local_inventory. '
                 'Text is a string: transcribe source characters. Each bbox is [left,top,right,bottom]. '
                 'bbox uses the crop frame normalized to 0..1000; source_bbox uses the whole-page frame normalized to 0..1000. '
                 'Convert using the input crop_bbox_page_px=[left,top,right,bottom] and source_size=[page_width,page_height]. '
                 'Do not substitute one frame for the other or invent missing transforms. The schema supplies the exact frame/coverage/status literals.\n')
    text += 'Normative output JSON Schema: ' + canonical(contract['target_schema'])
    return text


def condition_public_turns(task, turns, public_contract):
    """Deep-copy only source turns; identical global contract for every case."""
    text = instruction(task, public_contract)
    if not isinstance(turns, list) or not turns:
        raise ValueError('Public turns are required')
    copied = deepcopy(turns)
    for turn in copied:
        if not isinstance(turn, dict) or set(turn) != {'role', 'content'} or turn['role'] not in ('system', 'user'):
            raise ValueError('Only system/user turns are accepted; assistant targets must be kept separate')
        content = turn['content']
        if isinstance(content, str):
            if MARKER in content and (turn['role'] != 'system' or not content.endswith(text) or content.count(MARKER) != 1):
                raise ValueError('Conflicting or modified public conditioning marker')
        elif (turn['role'] != 'user' or not isinstance(content, list)
              or any(not isinstance(item, dict) or item.get('type') not in ('image', 'text')
                     or set(item) != ({'type'} if item['type'] == 'image' else {'type', 'text'})
                     or (item['type'] == 'text' and (not isinstance(item['text'], str) or MARKER in item['text'])) for item in content)):
            raise ValueError('Only public text and source-image placeholders are accepted')
    marked = [turn for turn in copied if isinstance(turn['content'], str) and MARKER in turn['content']]
    if marked:
        if len(marked) != 1:
            raise ValueError('Public contract is duplicated')
        return copied
    if copied[0]['role'] == 'system':
        copied[0]['content'] += '\n\n' + text
    else:
        copied.insert(0, {'role': 'system', 'content': text})
    return copied
