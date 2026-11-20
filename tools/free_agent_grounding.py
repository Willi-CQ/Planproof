"""Public-only compiler and source-coordinate crop tools for research protocol v2.

No annotations, answer keys or model confidence enter compilation or crop choice.
Dataset preparation/inference are separately guarded private-worker operations.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import re

from tools.free_agent_data import TARGET_SCHEMA, TOOLS
from tools.free_agent_real_data import ANSWER_SCHEMA, CAD_CLASSES, DE, RENDER_PALETTE, ROOMS, canonical
from tools.free_agent_real_data_audit import CAD_RASTER_POLICY, visible_rgb

PROTOCOL = 'planproof-public-compiler-crops-v2'
CATEGORIES = tuple(sorted({*ROOMS, *(CAD_CLASSES[i] for i in range(1, 31)),
                           'door', 'front_door', 'window', 'room', 'object', 'text', 'metric_area'}))
ALIASES = {name.casefold(): name for name in CATEGORIES}
for _name in CATEGORIES:
    ALIASES.setdefault(_name.replace('_', ' ').casefold(), _name)
    if _name in DE:
        ALIASES.setdefault(DE[_name].casefold(), _name)
ALIASES.update({'windows': 'window', 'doors': 'door', 'fenster': 'window', 'türen': 'door',
                'bad': 'bathroom', 'küche': 'kitchen', 'schlafzimmer': 'bedroom'})
PROGRAM_SCHEMA = deepcopy(TARGET_SCHEMA)
PROGRAM_SCHEMA['properties']['scope'] = {
    'type': 'object', 'additionalProperties': False, 'required': ['category'],
    'properties': {'category': {'enum': list(CATEGORIES)}, 'normalized_bbox': {
        'type': 'array', 'minItems': 4, 'maxItems': 4,
        'items': {'type': 'number', 'minimum': 0, 'maximum': 1000}}}}
PUBLIC_KEYS = {'question', 'region', 'source_id', 'source_image_sha256', 'image_size',
               'source_kind', 'coverage', 'metric_scale_available', 'native_text_available',
               'native_vectors_available', 'algorithm_classes'}


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value).encode()).hexdigest()


def category(value):
    if not isinstance(value, str) or value.strip().casefold() not in ALIASES:
        raise ValueError('Unknown public taxonomy category')
    return ALIASES[value.strip().casefold()]


def box(value):
    if (not isinstance(value, list) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1000 for v in value)
            or value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError('Expected ordered finite normalized source bounds')
    return [float(v) for v in value]


def same_box(a, b, tolerance=0.001):
    return all(abs(x - y) <= tolerance for x, y in zip(box(a), box(b)))


def public_context(question, region, *, source_id, source_image_sha256, image_size, source_kind,
                   coverage, metric_scale_available=False, native_text_available=False,
                   native_vectors_available=False, algorithm_classes=()):
    if not isinstance(question, str) or not 1 <= len(question) <= 4000:
        raise ValueError('Bounded public question required')
    if (not isinstance(image_size, (list, tuple)) or len(image_size) != 2
            or any(type(n) is not int or n < 1 for n in image_size)):
        raise ValueError('Actual image dimensions required')
    if any(type(v) is not bool for v in (metric_scale_available, native_text_available, native_vectors_available)):
        raise ValueError('Source capabilities must be explicit booleans')
    if not re.fullmatch('[0-9a-f]{64}', source_image_sha256):
        raise ValueError('Bound original source raster required')
    return {'question': question, 'region': box(region) if region is not None else None,
            'source_id': source_id, 'source_image_sha256': source_image_sha256,
            'image_size': list(image_size), 'source_kind': source_kind, 'coverage': coverage,
            'metric_scale_available': metric_scale_available, 'native_text_available': native_text_available,
            'native_vectors_available': native_vectors_available, 'algorithm_classes': list(algorithm_classes)}


def parse_request(context):
    """Conservative complete matching for declared public EN/DE request forms.

    Unknown modifiers/exclusions never become a whole-page default. This supports
    a stated template scope, not the reviewed broad-language acceptance claim.
    """
    if set(context) != PUBLIC_KEYS:
        raise ValueError('Compiler accepts the public allowlist only')
    q = context['question'].strip()
    if re.search(r'\b(excluding|except|ohne|ausgenommen|ignore|ignoriere)\b', q, re.I):
        raise ValueError('Unsupported exclusion or instruction modifier')
    patterns = (
        ('count', r'How many annotated (.+?) instances are visible in this complete image\?', False),
        ('count', r'Wie viele annotierte Instanzen der Klasse (.+?) sind in diesem vollständigen Bild sichtbar\?', False),
        ('count', r'How many annotated (.+?) instances have their bounding-box center inside region (\[[^\]]+\])\?', True),
        ('count', r'Wie viele annotierte Instanzen der Klasse (.+?) haben ihre Rahmenmitte innerhalb (\[[^\]]+\])\?', True),
        ('locate', r'Locate every annotated (.+?) instance\. Return all bounding boxes\.', False),
        ('locate', r'Lokalisiere alle annotierten Instanzen der Klasse (.+?) und gib alle Rahmen zurück\.', False),
    )
    result = None
    for kind, pattern, scoped in patterns:
        match = re.fullmatch(pattern, q, re.I)
        if match:
            requested = box(json.loads(match[2])) if scoped else None
            result = {'kind': kind, 'category': category(match[1]), 'region': requested}
            break
    if result is None:
        for pattern in (r'Identify the annotated object whose bounding box is (\[[^\]]+\])\.',
                        r'Bestimme die Klasse des annotierten Objekts mit Rahmen (\[[^\]]+\])\.'):
            match = re.fullmatch(pattern, q, re.I)
            if match:
                result = {'kind': 'classify', 'category': 'object', 'region': box(json.loads(match[1]))}
                break
    if result is None:
        for pattern in (r'Transcribe exactly the added room label within (\[[^\]]+\])\.',
                        r'Lies die hinzugefügte Raumbeschriftung innerhalb (\[[^\]]+\]) exakt ab\.'):
            match = re.fullmatch(pattern, q, re.I)
            if match:
                result = {'kind': 'read_text', 'category': 'text', 'region': box(json.loads(match[1]))}
                break
    if result is None and q in (
            'Give the exact floor area in square metres. No dimensions, scale or metric calibration are provided.',
            'Nenne die exakte Grundfläche in Quadratmetern. Maße, Maßstab und metrische Kalibrierung fehlen.'):
        if context['metric_scale_available']:
            raise ValueError('Question conflicts with actual calibration capability')
        result = {'kind': 'abstain', 'category': 'metric_area', 'region': None}
    if result is None:
        raise ValueError('Unsupported complete request; clarification required')
    a, b = result['region'], context['region']
    if (a is None) != (b is None) or (a is not None and not same_box(a, b)):
        raise ValueError('Question and source scope disagree')
    result.update(exclusions=[], operation='inspect' if result['kind'] == 'classify' else result['kind'])
    return result


def compile_program(proposal, context):
    """Retain model decisions/arguments; assemble known public metadata only."""
    from jsonschema import Draft202012Validator
    from tools.free_agent_train import finite_json
    result = {'protocol': PROTOCOL, 'status': 'unresolved', 'program': None,
              'raw_proposal_sha256': sha(proposal), 'context_sha256': sha(context),
              'model_decision_repaired': False, 'field_provenance': {}, 'discarded_metadata': {}}
    try:
        request = parse_request(context)
        raw = finite_json(proposal) if isinstance(proposal, str) else deepcopy(proposal)
        Draft202012Validator(TARGET_SCHEMA).validate(raw)
        if raw['operation'] != request['operation']:
            raise ValueError('Model operation conflicts with the public request')
        if raw['exclusions']:
            raise ValueError('Model introduced unrequested exclusions')
        if not 1 <= len(raw['steps']) <= 3:
            raise ValueError('Unsupported next-action program length')
        region = request['region'] or [0, 0, 1000, 1000]
        unavailable = []
        for step in raw['steps']:
            tool, args = step['tool'], step['arguments']
            if tool not in TOOLS:
                raise ValueError('Unknown tool')
            Draft202012Validator(TOOLS[tool]).validate(args)
            if tool == 'crop_region':
                if not same_box(args['bbox'], region):
                    raise ValueError('Crop tool changed the public requested region')
            elif tool == 'get_algorithms':
                wanted = request['category']
                expected = wanted if wanted in ('door', 'window') else 'stairs' if wanted in ('stair', 'stairs') else 'room'
                if args['classes'] != [expected]:
                    raise ValueError('Algorithm classes conflict with requested category')
                if not set(args['classes']) <= set(context['algorithm_classes']):
                    unavailable.append(tool)
            elif tool == 'read_text':
                if request['kind'] != 'read_text':
                    raise ValueError('Text reader cannot answer this request directly')
                if not context['native_text_available']:
                    unavailable.append(tool)
            elif tool == 'get_vector_regions':
                if not context['native_vectors_available']:
                    unavailable.append(tool)
            elif tool == 'reflect':
                if request['kind'] != 'abstain' or args.get('next_action') != 'abstain':
                    raise ValueError('Reflection is not the requested evidence action')
                if not isinstance(args.get('draft'), str) or not args['draft'].strip():
                    raise ValueError('Actual reflection tool requires a nonempty draft')
        scope = {'category': request['category']}
        if request['region'] is not None:
            scope['normalized_bbox'] = request['region']
        program = {**raw, 'scope': scope, 'exclusions': [], 'quantity_basis': None}
        if raw['operation'] != 'abstain':
            program['abstain_reason'] = None
        elif not context['metric_scale_available']:
            program['abstain_reason'] = 'No dimensions or calibrated metric scale are supplied'
        Draft202012Validator(PROGRAM_SCHEMA).validate(program)
        result.update(status='capability_unavailable' if unavailable else 'compiled', program=program,
                      unavailable_tools=unavailable,
                      discarded_metadata={key: raw[key] for key in ('scope', 'quantity_basis', 'abstain_reason')
                                          if raw[key] != program[key]},
                      field_provenance={'operation': 'model', 'steps': 'model_validated_against_public_request',
                                        'escalation': 'model', 'scope': 'public_question_and_region',
                                        'quantity_basis': 'protocol_deferred_until_evidence',
                                        'exclusions': 'complete_public_request',
                                        'abstain_reason': 'public_calibration_capability' if raw['operation'] == 'abstain' else 'protocol_none'})
    except Exception as exc:
        result.update(reason_type=type(exc).__name__, reason=str(exc))
    return result


def canonical_answer(proposal, context):
    """Known framing may be assembled, never a value, class identity or geometry."""
    from tools.free_agent_train import finite_json
    request = parse_request(context)
    raw = finite_json(proposal) if isinstance(proposal, str) else deepcopy(proposal)
    if not isinstance(raw, dict) or raw.get('kind') != request['kind']:
        raise ValueError('Specialist changed requested answer kind')
    output = deepcopy(raw)
    if request['kind'] != 'classify':
        output['category'] = request['category']
    else:
        output['category'] = category(output['category'])
    output['unit'] = 'count' if request['kind'] == 'count' else 'none' if request['kind'] == 'abstain' else 'text'
    output['coordinate_frame'] = 'image_normalized_0_1000'
    output['coverage'] = context['coverage']
    return output, {'category': 'public_requested_category' if request['kind'] != 'classify' else 'declared_global_alias',
                    'unit': 'public_task_kind', 'coordinate_frame': 'source_protocol', 'coverage': 'source_metadata',
                    'value': 'model_unchanged', 'objects': 'model_unchanged'}


def source_answer(proposal, context, view):
    """Assemble framing and transform model geometry through the executed crop."""
    if (view['source_id'] != context['source_id']
            or view['source_image_sha256'] != context['source_image_sha256']):
        raise ValueError('Answer view is not bound to this original source')
    answer, provenance = canonical_answer(proposal, context)
    answer['objects'] = [{**obj, 'bbox': map_box(obj['bbox'], view)} for obj in answer.get('objects', [])]
    provenance.update(objects='model_geometry_mapped_through_executed_crop',
                      source_id=view['source_id'], source_image_sha256=view['source_image_sha256'])
    return answer, provenance


def pixel_bounds(normalized, size):
    normalized = box(normalized)
    width, height = size
    return [math.floor(normalized[0] * width / 1000), math.floor(normalized[1] * height / 1000),
            math.ceil(normalized[2] * width / 1000), math.ceil(normalized[3] * height / 1000)]


def source_box(pixel, size):
    width, height = size
    return [pixel[i] * 1000 / (width if i % 2 == 0 else height) for i in range(4)]


def context_region(region, size, margin=0.35, min_pixels=64):
    x0, y0, x1, y1 = pixel_bounds(region, size)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(min_pixels, (x1 - x0) * (1 + margin * 2)), max(min_pixels, (y1 - y0) * (1 + margin * 2))
    return source_box([max(0, math.floor(cx-w/2)), max(0, math.floor(cy-h/2)),
                       min(size[0], math.ceil(cx+w/2)), min(size[1], math.ceil(cy+h/2))], size)


def choose_views(context, mode):
    """Crop selection consumes public scope only; blind tiles cover the whole page."""
    request = parse_request(context)
    if mode == 'full':
        return [[0, 0, 1000, 1000]]
    if mode != 'crop':
        raise ValueError('Unknown predeclared view policy')
    if request['region'] is not None:
        return [context_region(request['region'], context['image_size'])]
    # Keep a complete overview plus ONE blind detail so routing+vision fit the
    # predeclared three-call envelope. Side choice uses public identities only.
    side = int(sha({'source': context['source_image_sha256'], 'question': context['question']})[:8], 16) % 2
    return [[0, 0, 1000, 1000], [0, 0, 550, 1000] if side == 0 else [450, 0, 1000, 1000]]


def execute_crop(source, context, region, view_id):
    """Real raster cropping, registration and reversible mapping; no overlay pixels."""
    from PIL import Image
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    if sha(raw) != context['source_image_sha256']:
        raise ValueError('Source raster differs from public binding')
    with Image.open(io.BytesIO(raw)) as image:
        if list(image.size) != context['image_size']:
            raise ValueError('Source dimensions changed')
        bounds = pixel_bounds(region, image.size)
        pixels = visible_rgb(image.crop(bounds))
        encoded = io.BytesIO()
        pixels.save(encoded, format='PNG')
        original_size = image.size
    return encoded.getvalue(), {'view_id': view_id, 'source_id': context['source_id'],
                               'source_image_sha256': context['source_image_sha256'], 'raster_policy': CAD_RASTER_POLICY,
                               'source_image_size': list(original_size), 'pixel_bbox': bounds,
                               'source_bbox': source_box(bounds, original_size), 'image_size': list(pixels.size),
                               'raster_sha256': sha(encoded.getvalue()), 'coordinate_frame': 'crop_normalized_0_1000',
                               'crop_to_source_pixels': [[1, 0, bounds[0]], [0, 1, bounds[1]], [0, 0, 1]],
                               'annotations_used_for_crop_selection': False}


def map_box(value, view, *, inverse=False, clip=False):
    value = box(value)
    x0, y0, x1, y1 = view['source_bbox']
    if inverse:
        mapped = [(value[i] - (x0 if i % 2 == 0 else y0)) * 1000 / ((x1-x0) if i % 2 == 0 else (y1-y0)) for i in range(4)]
    else:
        mapped = [(x0 if i % 2 == 0 else y0) + value[i] / 1000 * ((x1-x0) if i % 2 == 0 else (y1-y0)) for i in range(4)]
    if clip:
        mapped = [max(0.0, min(1000.0, v)) for v in mapped]
    return box(mapped)


def vision_prompt(context, view, *, task=None):
    """Same public global output contract in full/crop arms; one image per call."""
    request = parse_request(context)
    kind = task or request['kind']
    requested = request['category']
    if kind == 'classify':
        query = map_box(request['region'], view, inverse=True)
        question = 'Identify the annotated object inside the given public bounding box '+canonical(query)+'.'
    elif kind == 'read_text':
        query = map_box(request['region'], view, inverse=True)
        question = 'Transcribe the added text inside the public bounding box '+canonical(query)+'.'
    elif kind == 'locate':
        question = 'Locate every annotated '+requested+' instance visible in THIS image. Return boxes in THIS image normalized 0..1000; value is the category name.'
    elif kind == 'abstain':
        question = context['question']
    else:
        raise ValueError('Counts must be derived from a located inventory, not guessed as scalars')
    schema = deepcopy(ANSWER_SCHEMA)
    schema['properties']['category'] = {'enum': list(CATEGORIES)}
    for clause in schema['allOf']:
        if clause['if']['properties']['kind'].get('const') == 'abstain':
            clause['then']['properties']['category'] = {'const': 'metric_area'}
    legend = RENDER_PALETTE if context['source_kind'].startswith('rendered_publisher_geometry') else None
    public = {'question': question, 'requested_kind': kind, 'requested_category': requested,
              'image_size': view['image_size'], 'coordinate_frame': 'image_normalized_0_1000',
              'coverage': context['coverage'], 'source_kind': context['source_kind'],
              'public_global_semantic_legend': legend}
    return [{'role': 'system', 'content': 'Return one JSON object only, no Markdown. Global taxonomy: '+canonical(list(CATEGORIES))+
             '. Copy the specified kind and coverage. Use category metric_area for metric abstention; no invented metric values. Output schema: '+canonical(schema)},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': canonical(public)}]}]


def covers_region(views, requested_region):
    target = box(requested_region)
    windows = [box(view['source_bbox']) for view in views]
    xs = sorted({target[0], target[2], *(max(target[0], min(target[2], v[i])) for v in windows for i in (0, 2))})
    for left, right in zip(xs, xs[1:]):
        if right <= left:
            continue
        middle = (left + right) / 2
        intervals = sorted((v[1], v[3]) for v in windows if v[0] <= middle <= v[2])
        reached = target[1]
        for low, high in intervals:
            if low > reached + 1e-6:
                break
            reached = max(reached, high)
        if reached < target[3] - 1e-6:
            return False
    return bool(windows)


def merge_inventory(predictions, *, category_name, requested_region=None):
    """Map locations, record fallible deduplication; never sum crop scalar counts."""
    from tools.free_agent_train import bbox_iou
    objects, rejected, duplicates, clipped = [], [], [], []
    if not predictions or not covers_region([p['view'] for p in predictions], requested_region or [0, 0, 1000, 1000]):
        return {'status': 'incomplete', 'objects': [], 'value': None, 'reason': 'Requested source region is not covered'}
    identities = {(p['view']['source_id'], p['view']['source_image_sha256']) for p in predictions}
    if len(identities) != 1:
        return {'status': 'incomplete', 'objects': [], 'value': None, 'reason': 'Mixed source identities'}
    for item in predictions:
        if item['status'] != 'answered':
            return {'status': 'incomplete', 'objects': [], 'value': None, 'reason': 'A required view failed or truncated'}
        parsed = item['parsed']
        if parsed.get('kind') != 'locate':
            return {'status': 'incomplete', 'objects': [], 'value': None, 'reason': 'Inventory kind changed'}
        for obj in parsed.get('objects', []):
            try:
                if category(obj['category']) != category_name:
                    rejected.append({'reason': 'other_category', 'view_id': item['view']['view_id']})
                    continue
                local = box(obj['bbox'])
                mapped = map_box(local, item['view'])
                source_bounds = item['view']['source_bbox']
                # A detail-edge box may be only part of an object. Do not add
                # it as a new countable instance without an unclipped witness.
                touches_internal_edge = any(
                    abs(local[i] - (0 if i < 2 else 1000)) <= 1
                    and abs(source_bounds[i] - (0 if i < 2 else 1000)) > 1
                    for i in range(4))
                if touches_internal_edge:
                    clipped.append({'category': category_name, 'bbox': mapped, 'view_id': item['view']['view_id']})
                    continue
                if requested_region is not None:
                    cx, cy = (mapped[0]+mapped[2])/2, (mapped[1]+mapped[3])/2
                    if not (requested_region[0] <= cx <= requested_region[2] and requested_region[1] <= cy <= requested_region[3]):
                        continue
                duplicate = next((old for old in objects if bbox_iou(old['bbox'], mapped) >= 0.5), None)
                if duplicate is not None:
                    duplicates.append({'kept': duplicate['id'], 'discarded_view': item['view']['view_id']})
                    continue
                objects.append({'id': 'visual-'+str(len(objects)+1), 'category': category_name, 'bbox': mapped,
                                'view_id': item['view']['view_id'], 'reader': PROTOCOL,
                                'verification': 'model_proposal_not_human_verified'})
            except (ValueError, TypeError, KeyError) as exc:
                return {'status': 'incomplete', 'objects': [], 'value': None, 'reason': str(exc)}
    unresolved = [obj for obj in clipped if not any(bbox_iou(obj['bbox'], old['bbox']) >= .5 for old in objects)]
    if unresolved:
        return {'status': 'incomplete', 'objects': objects, 'value': None,
                'reason': 'Unresolved crop-edge truncation', 'clipped_proposals': unresolved}
    return {'status': 'candidate', 'objects': objects, 'value': len(objects), 'rejected': rejected,
            'duplicate_decisions': duplicates, 'count_method': 'length_of_source_bound_deduplicated_inventory',
            'recognition_completeness_verified': False, 'qualified': False}
