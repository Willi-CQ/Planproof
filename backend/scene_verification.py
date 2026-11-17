"""Replay and compare source-bound calculations without model calls or edits.

Passing this contract verifies execution and references, never visual correctness.
"""
import hmac
import json
import math

from pydantic import Field

from scene_contracts import Strict, fingerprint
from scene_query import QueryPlan, execute
from scene_store import RevisionConflict


class VerifyCalculation(Strict):
    expected_revision: int = Field(ge=1)
    source_sha256: str = Field(min_length=64, max_length=64, pattern=r'^[a-f0-9]{64}$')
    computation: dict


class CompareCalculations(Strict):
    expected_revision: int = Field(ge=1)
    source_sha256: str = Field(min_length=64, max_length=64, pattern=r'^[a-f0-9]{64}$')
    original: QueryPlan
    proposed: QueryPlan


def bind(scene, expected_revision, source_sha256):
    if scene.revision != expected_revision:
        raise RevisionConflict('Reload the current drawing revision before replaying a calculation')
    if not hmac.compare_digest(scene.source_sha256, source_sha256):
        raise ValueError('Calculation belongs to a different original source')


def run(scene, plan):
    plan = QueryPlan.model_validate(plan)
    # Verification never invents user assumptions; these must already be explicit
    # in the supplied typed plan and remain visible in the replay receipt.
    return execute(scene, plan, plan.assumptions, plan.assumption_units)


def anchors(scene, calculation):
    by_id = {obj.id: obj for obj in scene.objects}
    items = []
    for identifier in calculation['object_ids']:
        obj = by_id[identifier]
        items.append({'id': identifier, 'category': obj.category, 'label': obj.label,
                      'number': obj.number, 'method': obj.method, 'reader': obj.reader,
                      'canonical_bbox': obj.bbox, 'page_index': scene.page_index,
                      'source_sha256': scene.source_sha256, 'parent': obj.parent,
                      'polygon': obj.polygon, 'quantities': obj.quantities,
                      'evidence_ids': obj.evidence_ids,
                      'basis': {key: value for key, value in obj.attributes.items()
                                if key in ('quantity_basis', 'boundary_basis', 'ocr_proposal',
                                           'membership_unresolved', 'evidence_invalidated', 'correction_note')}})
    return items


def verify(scene, request):
    request = VerifyCalculation.model_validate(request)
    bind(scene, request.expected_revision, request.source_sha256)
    saved = request.computation
    if saved.get('scene_key') != scene.key or saved.get('scene_revision') != scene.revision:
        raise ValueError('Saved calculation is not bound to this scene revision')
    replay = run(scene, saved.get('plan', {}))
    fields = ('value', 'unit', 'object_ids', 'steps', 'method', 'scene_key', 'scene_revision', 'plan')
    # Strict canonical replay catches changed results, selected objects, units and
    # formulas rather than merely checking that the displayed scalar is plausible.
    supplied = {key: saved.get(key) for key in fields}
    calculated = {key: replay.get(key) for key in fields}
    json.dumps(supplied, allow_nan=False)
    matched = fingerprint(supplied) == fingerprint(calculated)
    return {'schema': 'planproof-calculation-replay-v1', 'matched': matched,
            'meaning': 'Execution and source references replayed; visual recognition was not independently verified.',
            'source_sha256': scene.source_sha256, 'scene_key': scene.key,
            'scene_revision': scene.revision, 'calculation': replay,
            'objects': anchors(scene, replay), 'coverage': [c.model_dump() for c in scene.coverage],
            'warnings': scene.warnings, 'visual_grounding': 'requires_independent_review',
            'model_calls': 0, 'scene_modified': False}


def compare(scene, request):
    request = CompareCalculations.model_validate(request)
    bind(scene, request.expected_revision, request.source_sha256)
    original = run(scene, request.original)
    proposed = run(scene, request.proposed)
    before, after = set(original['object_ids']), set(proposed['object_ids'])
    value_delta = None
    a, b = original['value'], proposed['value']
    if original['unit'] == proposed['unit'] and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in (a, b)):
        value_delta = b-a
    return {'schema': 'planproof-query-comparison-v1', 'scene_revision': scene.revision,
            'scene_key': scene.key, 'source_sha256': scene.source_sha256,
            'original': original, 'proposed': proposed, 'value_delta': value_delta,
            'added_ids': sorted(after-before), 'removed_ids': sorted(before-after),
            'retained_ids': sorted(before & after), 'objects': anchors(scene, proposed),
            'model_calls': 0, 'scene_modified': False,
            'meaning': 'Preview only. The original automatic answer and drawing inventory are unchanged.'}
