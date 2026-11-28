"""Replay and compare source-bound calculations without model calls or edits.

Passing this contract verifies execution and references, never visual correctness.
"""
import hmac
import json
import math
import re
import unicodedata

from pydantic import Field

from scene_contracts import Strict, fingerprint
from scene_query import MissingEvidence, QueryPlan, execute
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
    result = execute(scene, plan, plan.assumptions, plan.assumption_units)
    result['measurement_replays'] = measurement_replays(scene, result)
    return result


def measurement_replays(scene, calculation):
    """Independently replay bounded source-declared polygon measurements.

    This verifies the derivation using immutable source-page metadata. It cannot
    independently calibrate the physical drawing or decide net/gross semantics.
    """
    from shapely.geometry import Polygon
    by_id = {obj.id: obj for obj in scene.objects}
    paper_mm = {'A0': (841, 1189), 'A1': (594, 841), 'A2': (420, 594),
                'A3': (297, 420), 'A4': (210, 297), 'A5': (148, 210)}
    results = []
    queries = QueryPlan.model_validate(calculation['plan']).queries
    area_queries = {key for key, query in queries.items() if query.operation == 'sum' and query.quantity == 'm2'}
    used_ids = {identifier for step in calculation['steps'] if step['query'] in area_queries for identifier in step['object_ids']}
    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise MissingEvidence('Invalid source-declared measurement factor')
        return value
    def same(a, b):
        return math.isclose(number(a), number(b), rel_tol=1e-8, abs_tol=1e-7)
    for identifier in calculation['object_ids']:
        if identifier not in used_ids:
            continue
        obj = by_id[identifier]
        encoded = obj.attributes.get('area_derivation')
        if not encoded or obj.method == 'user':
            continue  # Explicit corrections are attributed to the user, not geometry.
        if obj.method != 'geometry' or not isinstance(encoded, str) or len(encoded) > 4096:
            raise MissingEvidence('Invalid source-declared area derivation')
        try:
            data = json.loads(encoded)
            if not isinstance(data, dict) or data.get('kind') != 'source_declared_pdf_scale':
                raise ValueError('Unknown derivation')
            boundary, scale = by_id[data['boundary_id']], by_id[data['scale_anchor_id']]
            page = by_id['page']
            attrs = scale.attributes
            if (boundary.category != 'boundary' or scale.category != 'scale_anchor'
                    or scale.method != 'printed' or scale.reader != 'native-pdf-scale'
                    or attrs.get('kind') != 'source_declared_pdf_scale'
                    or boundary.attributes.get('evidence_invalidated') or scale.attributes.get('evidence_invalidated')):
                raise ValueError('Unavailable source anchors')
            source_text = by_id[attrs['scale_text_id']]
            paper_text = by_id[attrs['paper_text_id']]
            support = {boundary.id, scale.id, source_text.id, paper_text.id}
            if not support <= set(obj.evidence_ids) or not {'page', source_text.id, paper_text.id} <= set(scale.evidence_ids):
                raise ValueError('Missing derivation references')
            if any(fact.category != 'text' or fact.method != 'printed'
                   or fact.attributes.get('ocr_proposal') or fact.attributes.get('evidence_invalidated')
                   or fact.attributes.get('source_clipped') for fact in (source_text, paper_text)):
                raise ValueError('Source declarations are not visible native text')
            denominator = number(attrs['denominator'])
            declaration = unicodedata.normalize('NFKC', source_text.label)
            ratios = {float(value.replace(',', '.')) for value in re.findall(r'(?<![\d.,])1\s*:\s*(\d+(?:[.,]\d+)?)\b', declaration)}
            paper = attrs['paper_format']
            if ratios != {denominator} or paper not in paper_mm or not re.search(r'\b'+paper+r'\b', unicodedata.normalize('NFKC', paper_text.label), re.I):
                raise ValueError('Source declaration differs from scale anchor')
            for key, locked in [('media_box_width_pt', 'pdf_media_box_width_pt'),
                                ('media_box_height_pt', 'pdf_media_box_height_pt'), ('user_unit', 'pdf_user_unit')]:
                if not same(attrs[key], page.attributes[locked]):
                    raise ValueError('Scale metadata differs from original page')
            if attrs['user_unit'] != 1 or attrs['paper_tolerance_mm'] != 1.0:
                raise ValueError('Unsupported source physical units or paper tolerance')
            actual_paper = sorted(number(attrs[key])*25.4/72 for key in ('media_box_width_pt', 'media_box_height_pt'))
            if any(abs(actual-expected) > 1.0 for actual, expected in zip(actual_paper, paper_mm[paper])):
                raise ValueError('Source paper format does not match MediaBox')
            ideal_determinant = scene.width*scene.height/(number(page.attributes['pdf_view_width_pt'])*number(page.attributes['pdf_view_height_pt']))
            determinant = number(page.attributes['pdf_to_canonical_determinant'])
            # MuPDF matrices store float32 coefficients. Bind the actual source
            # transform to the independently derived frame ratio at that precision.
            if (not math.isclose(determinant, ideal_determinant, rel_tol=1e-6, abs_tol=1e-9)
                    or not same(attrs['pdf_to_canonical_determinant'], determinant)
                    or not same(data['pdf_to_canonical_determinant'], determinant)):
                raise ValueError('Source coordinate transform differs from page frame')
            points = obj.polygon
            if not 3 <= len(points) <= 12001 or fingerprint(points) != fingerprint(boundary.polygon):
                raise ValueError('Measurement polygon differs from source boundary')
            if any(len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                   or not -1e-6 <= point[0] <= scene.width+1e-6 or not -1e-6 <= point[1] <= scene.height+1e-6 for point in points):
                raise ValueError('Measurement polygon is outside the selected source')
            shape = Polygon(points)
            if not shape.is_valid or shape.interiors:
                raise ValueError('Invalid or holed measurement polygon')
            area_px2 = abs(math.fsum(a[0]*b[1]-b[0]*a[1] for a, b in zip(points, [*points[1:], points[0]])))/2
            metres_per_point = denominator*0.0254/72
            value = area_px2/determinant*metres_per_point**2
            if not all((same(data['denominator'], denominator), same(data['metres_per_pdf_point'], metres_per_point),
                        same(data['polygon_area_px2'], area_px2), same(data['result_m2'], value), same(obj.quantities['m2'], value))):
                raise ValueError('Recorded area does not reproduce from source polygon and scale')
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise MissingEvidence('Source-declared polygon measurement cannot be replayed') from exc
        results.append({'object_id': obj.id, 'boundary_id': boundary.id, 'scale_anchor_id': scale.id,
                        'value_m2': value, 'polygon_area_px2': area_px2, 'denominator': denominator,
                        'pdf_to_canonical_determinant': determinant, 'metres_per_pdf_point': metres_per_point,
                        'paper_format': paper, 'scale_basis': 'source_declared_scale',
                        'independently_calibrated': False})
    return results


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
                                           'membership_unresolved', 'evidence_invalidated', 'correction_note',
                                           'area_basis', 'area_derivation', 'scale_source', 'kind',
                                           'denominator', 'paper_format', 'scale_text_id', 'paper_text_id',
                                           'clip_containment', 'clip_bounds_json')}})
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
            'measurement_replays': replay['measurement_replays'],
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
