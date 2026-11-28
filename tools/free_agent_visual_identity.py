"""Post-v2 classifier contract repair; no production/default or model changes.

Unknown identity is never represented as a requested class called 'object'.
The v2 experiment and its immutable prompts/scores continue to use their old API.
This distinct research contract is CPU-tested; its model effect is unmeasured.
"""
from __future__ import annotations

from copy import deepcopy

from tools import free_agent_grounding as g
from tools.free_agent_real_data import RENDER_PALETTE, canonical

PROTOCOL = 'planproof-visual-identity-v3'
SPECIFIC_CLASSES = tuple(c for c in g.CATEGORIES if c not in ('object', 'text', 'room', 'metric_area'))
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['class'],
          'properties': {'class': {'enum': [*SPECIFIC_CLASSES, None]}}}


def checked_request(context, view):
    request = g.parse_request(context)
    if request['kind'] != 'classify':
        raise ValueError('Identity reader accepts explicit classification requests only')
    if (view['source_id'] != context['source_id']
            or view['source_image_sha256'] != context['source_image_sha256']):
        raise ValueError('Executed view belongs to a different source')
    query = g.map_box(request['region'], view, inverse=True)
    return request, query


def prompt(context, view):
    _, query = checked_request(context, view)
    public = {'task': 'classify_visible_region', 'query_bbox_in_this_image': query,
              'image_size': view['image_size'], 'coordinate_frame': 'image_normalized_0_1000',
              'source_kind': context['source_kind'], 'coverage': context['coverage'],
              'public_global_semantic_legend': RENDER_PALETTE if context['source_kind'].startswith('rendered_publisher_geometry') else None}
    return [{'role': 'system', 'content':
             'Identify the specific visual class inside the supplied region using the image pixels. '
             'No class identity has been supplied. Return one JSON object matching '+canonical(SCHEMA)+'. '
             'Choose a concrete class from the global vocabulary, or null when visual evidence is insufficient. '
             'Do not copy a task name or a generic placeholder as an identity. '
             'The region is supplied by the question; you are not being asked to discover its location.'},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': canonical(public)}]}]


def assemble(proposal, context, view):
    from jsonschema import Draft202012Validator
    from tools.free_agent_train import finite_json
    result = {'protocol': PROTOCOL, 'status': 'unresolved', 'answer': None,
              'independent_localization': False, 'qualified': False, 'model_accuracy_verified': False}
    try:
        request, _ = checked_request(context, view)
        raw = finite_json(proposal) if isinstance(proposal, str) else deepcopy(proposal)
        Draft202012Validator(SCHEMA).validate(raw)
        if raw['class'] is None:
            result['reason'] = 'Model explicitly lacks sufficient visual evidence'
            return result
        result.update(status='candidate', answer={'kind': 'classify', 'category': raw['class'],
                      'value': raw['class'], 'unit': 'text', 'objects': [],
                      'coordinate_frame': 'image_normalized_0_1000', 'coverage': context['coverage']},
                      evidence={'source_id': context['source_id'], 'source_image_sha256': context['source_image_sha256'],
                                'view_id': view['view_id'], 'raster_sha256': view['raster_sha256'],
                                'query_bbox': request['region'], 'origin': 'public_supplied_query_region',
                                'independent_localization': False},
                      provenance={'category_and_value': 'single_model_class_decision',
                                  'framing': 'public_source_metadata', 'geometry': 'no_model_location_claim'})
    except Exception as exc:
        result.update(status='invalid', reason_type=type(exc).__name__, reason=str(exc))
    return result
