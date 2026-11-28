"""Owned executable floor-plan fixtures and admitted training projections.

Generation/rendering is remote-only. These stylized symbols and controlled
language templates are synthetic supervision, never reviewed real drawings.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys

VERSION = 'owned-synthetic-scene-v1'
RIGHTS = 'Owned procedurally generated scenes and annotations; released under CC0-1.0; no imported drawings or corpora.'
LANGUAGES = ('en', 'de', 'fi', 'fr')
SPLITS = ('train', 'training_source_validation', 'training_source_test')
TOOLS = {
    'crop_region': {'required': ['bbox'], 'properties': {'bbox': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}},
    'read_text': {'required': ['query'], 'properties': {'query': {'type': 'string', 'maxLength': 200}, 'bbox': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}},
    'get_vector_regions': {'required': ['query'], 'properties': {'query': {'type': 'string', 'maxLength': 200}, 'bbox': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}},
    'get_algorithms': {'required': ['classes'], 'properties': {'classes': {'type': 'array', 'items': {'type': 'string', 'enum': ['room', 'wall', 'door', 'window', 'stairs']}, 'minItems': 1, 'maxItems': 5}}},
    'reflect': {'required': ['draft', 'checks', 'unresolved', 'next_action'], 'properties': {
        'draft': {'type': 'string', 'maxLength': 2000}, 'checks': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 6},
        'unresolved': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 6},
        'next_action': {'type': 'string', 'enum': ['answer', 'inspect', 'abstain']}}},
}
for _definition in TOOLS.values():
    _definition.update(type='object', additionalProperties=False)

# Families are complete topology AND drawing-style branches. Their assignments
# precede geometry, render, text and question variants. No style crosses splits.
LAYOUTS = (
    ('two-columns', [(70, 90, 460, 700), (530, 90, 920, 700)]),
    ('two-rows', [(70, 90, 920, 360), (70, 420, 920, 700)]),
    ('three-columns', [(60, 90, 320, 700), (370, 90, 630, 700), (680, 90, 940, 700)]),
    ('three-rows', [(60, 70, 940, 260), (60, 310, 940, 500), (60, 550, 940, 740)]),
    ('quad', [(60, 80, 460, 360), (530, 80, 930, 360), (60, 430, 460, 710), (530, 430, 930, 710)]),
    ('six-wide', [(60 + col * 300, 80 + row * 340, 310 + col * 300, 360 + row * 340) for row in range(2) for col in range(3)]),
    ('six-tall', [(60 + col * 450, 70 + row * 230, 460 + col * 450, 250 + row * 230) for row in range(3) for col in range(2)]),
    ('elbow', [(60, 80, 460, 360), (530, 80, 930, 360), (60, 430, 460, 710)]),
    ('courtyard', [(60, 70, 940, 250), (60, 550, 940, 730), (60, 300, 400, 500), (600, 300, 940, 500)]),
    ('cross', [(350, 50, 650, 240), (60, 290, 300, 510), (350, 290, 650, 510), (700, 290, 940, 510), (350, 560, 650, 750)]),
)
ROOM_NAMES = {'en': ['Office', 'Kitchen', 'Bedroom', 'Bathroom'], 'de': ['Büro', 'Küche', 'Schlafzimmer', 'Bad'],
              'fi': ['Toimisto', 'Keittiö', 'Makuuhuone', 'Kylpyhuone'], 'fr': ['Bureau', 'Cuisine', 'Chambre', 'Salle de bains']}
QUESTIONS = {
    'en': ['Count all windows.', 'Count doors in room {number}.', 'Count windows excluding room {number}.',
           'Read the printed floor area of room {number}.', 'Calculate the area of room {number} from its dimensions.',
           'Read the room number in region {region}.', 'Count all toilets.', 'Count doors in room 99.99.'],
    'de': ['Zähle alle Fenster.', 'Zähle Türen in Raum {number}.', 'Zähle Fenster ohne Raum {number}.',
           'Lies die gedruckte Fläche von Raum {number}.', 'Berechne die Fläche von Raum {number} aus seinen Maßen.',
           'Lies die Raumnummer im Bereich {region}.', 'Zähle alle Toiletten.', 'Zähle Türen in Raum 99.99.'],
    'fi': ['Laske kaikki ikkunat.', 'Laske ovet huoneessa {number}.', 'Laske ikkunat lukuun ottamatta huonetta {number}.',
           'Lue huoneen {number} painettu pinta-ala.', 'Laske huoneen {number} pinta-ala sen mitoista.',
           'Lue huoneen numero alueelta {region}.', 'Laske kaikki WC-istuimet.', 'Laske ovet huoneessa 99.99.'],
    'fr': ['Compte toutes les fenêtres.', 'Compte les portes dans la pièce {number}.', 'Compte les fenêtres sauf dans la pièce {number}.',
           'Lis la surface imprimée de la pièce {number}.', 'Calcule la surface de la pièce {number} à partir de ses dimensions.',
           'Lis le numéro de pièce dans la région {region}.', 'Compte toutes les toilettes.', 'Compte les portes dans la pièce 99.99.'],
}
TARGET_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['operation', 'scope', 'exclusions', 'quantity_basis', 'steps', 'escalation', 'abstain_reason'],
    'properties': {'operation': {'enum': ['count', 'measure_length', 'measure_area', 'read_text', 'locate', 'compare', 'inspect', 'abstain']},
        'scope': {'type': 'object'}, 'exclusions': {'type': 'array', 'items': {'type': 'object'}},
        'quantity_basis': {'type': ['string', 'null']}, 'escalation': {'enum': ['none', 'full_agent', 'vision', 'human']},
        'abstain_reason': {'type': ['string', 'null']},
        'steps': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                  'required': ['tool', 'arguments'], 'properties': {'tool': {'type': 'string'}, 'arguments': {'type': 'object'}}}}}}
OBSERVATION_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['kind', 'category', 'text', 'bbox', 'coordinate_frame', 'source_bbox', 'source_frame', 'visibility', 'synthetic_symbol_convention'],
    'properties': {'kind': {'const': 'source_observation'}, 'category': {'enum': ['text', 'window', 'door', 'toilet']},
        'text': {'type': 'string'}, 'bbox': {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1000}, 'minItems': 4, 'maxItems': 4},
        'source_bbox': {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1000}, 'minItems': 4, 'maxItems': 4},
        'coordinate_frame': {'const': 'crop_normalized_0_1000'}, 'source_frame': {'const': 'page_normalized_0_1000'},
        'visibility': {'const': 'fully_visible'}, 'synthetic_symbol_convention': {'type': 'boolean'}}}
INVENTORY_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['kind', 'category', 'count', 'objects', 'coordinate_frame', 'source_frame', 'coverage', 'synthetic_symbol_convention'],
    'properties': {'kind': {'const': 'local_inventory'}, 'category': {'enum': ['window', 'door', 'toilet']},
        'count': {'type': 'integer', 'minimum': 0, 'maximum': 6},
        'objects': {'type': 'array', 'maxItems': 6, 'items': {'type': 'object', 'additionalProperties': False,
            'required': ['category', 'bbox', 'source_bbox'], 'properties': {
                'category': {'enum': ['window', 'door', 'toilet']}, 'bbox': OBSERVATION_SCHEMA['properties']['bbox'],
                'source_bbox': OBSERVATION_SCHEMA['properties']['source_bbox']}}},
        'coordinate_frame': {'const': 'crop_normalized_0_1000'}, 'source_frame': {'const': 'page_normalized_0_1000'},
        'coverage': {'const': 'complete_procedural_source'}, 'synthetic_symbol_convention': {'const': True}}}
VISION_TARGET_SCHEMA = {'oneOf': [OBSERVATION_SCHEMA, INVENTORY_SCHEMA]}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return sha256(value if isinstance(value, bytes) else canonical(value).encode('utf-8')).hexdigest()


def family_split(family):
    if type(family) is not int or not 0 <= family < len(LAYOUTS):
        raise ValueError('Unknown owned generator family')
    return SPLITS[0 if family < 8 else family - 7]


def fact(identity, category, bbox, **kwargs):
    return {'id': identity, 'category': category, 'bbox': list(bbox), 'method': 'vector', 'reader': VERSION,
            'evidence_ids': ['page'], **kwargs}


def scene_spec(family, variant):
    """Pure deterministic source specification; no imported data or labels."""
    split = family_split(family)
    if type(variant) is not int or not 0 <= variant < 10000:
        raise ValueError('Invalid synthetic variant')
    rng = random.Random(50000 * family + variant)
    name, layout = LAYOUTS[family]
    locale = LANGUAGES[variant % 4]
    spec = {'version': VERSION, 'group_id': f'owned-family-{family:02d}-{name}', 'scene_family': name,
            'split': split, 'variant': variant, 'source_language': locale, 'width': 1000, 'height': 800,
            'style': {'family': family, 'line_width': 2 + family % 3, 'hue': (family * 29) % 255},
            'dimensions_available': variant % 4 != 0, 'metres_per_pixel': .02,
            'objects': [fact('page', 'page', [0, 0, 1000, 800], evidence_ids=[], label='Owned synthetic source page')],
            'anchors': [{'id': 'source-legend-1', 'room_id': '', 'kind': 'legend',
                         'text': 'Owned synthetic floor plan. Count symbols inside rooms only.', 'origin': [12, 2], 'font_size': 12},
                        {'id': 'source-legend-2', 'room_id': '', 'kind': 'legend',
                         'text': 'window = blue frame + inset line; door = L + arc; toilet = tank + oval.', 'origin': [12, 20], 'font_size': 12}],
            'symbols': []}
    for index, original in enumerate(layout):
        x0, y0, x1, y1 = original
        delta = rng.randint(0, 10)
        bbox = [x0 + delta, y0 + delta, x1 - delta, y1 - delta]
        x0, y0, x1, y1 = bbox
        identity, number = f'room-{index}', f'{family + 1}.{index + 1:02d}'
        label = ROOM_NAMES[locale][index % 4]
        area = round((x1 - x0) * (y1 - y0) * spec['metres_per_pixel'] ** 2, 6)
        anchors = [('number', number, [x0 + 12, y0 + 12]), ('label', label, [x0 + 12, y0 + 36]),
                   ('area', f'{area:.2f} m2', [x0 + 12, y0 + 60])]
        if spec['dimensions_available']:
            anchors.append(('dimensions', f'{(x1-x0)*.02:.2f} m x {(y1-y0)*.02:.2f} m', [x0 + 12, y0 + 84]))
        ids = []
        for kind, text, origin in anchors:
            anchor_id = f'{identity}-{kind}'
            ids.append(anchor_id)
            spec['anchors'].append({'id': anchor_id, 'room_id': identity, 'kind': kind, 'text': text, 'origin': origin, 'font_size': 16})
        polygon = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        spec['objects'].append(fact(identity, 'room', bbox, polygon=polygon, number=number, label=label,
                                    method='printed', quantities={'m2': float(f'{area:.2f}')},
                                    evidence_ids=['page', f'{identity}-area', f'{identity}-number'], attributes={'area_basis': 'generic'}))
        spec['objects'].append(fact(identity + '-derived', 'room_geometry', bbox, polygon=polygon, number=number,
                                    quantities={'m2': area} if spec['dimensions_available'] else {}, method='geometry',
                                    evidence_ids=['page', f'{identity}-dimensions'] if spec['dimensions_available'] else ['page'],
                                    attributes={'area_basis': 'derived'}))
        # Stylized, fully defined symbol families; not claims about real CAD conventions.
        classes = ['window'] * rng.randint(1, 3) + ['door'] * rng.randint(1, 2)
        if variant % 5:
            classes += ['toilet'] * rng.randint(0, 1)
        for slot, category in enumerate(classes):
            sx = x0 + 15 + slot * min(40, (x1 - x0 - 50) / 6)
            sy = y1 - 48
            symbol_box = [sx, sy, sx + 22, sy + 25]
            symbol_id = f'{identity}-symbol-{slot}'
            spec['symbols'].append({'id': symbol_id, 'category': category, 'bbox': symbol_box, 'room_id': identity})
            spec['objects'].append(fact(symbol_id, category, symbol_box, parent=identity, method='detected',
                                        attributes={'membership_unresolved': False, 'synthetic_symbol': True}))
    return spec


def require_remote(output):
    root = Path('/kaggle/working')
    if not root.is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Synthetic generation is restricted to the authorized remote worker')
    destination = Path(output).resolve()
    if not destination.is_relative_to(root.resolve()) or destination == root.resolve():
        raise ValueError('Output must be a child directory of /kaggle/working')
    return destination


def render(spec, directory, font_path):
    """Render once from source primitives and record actual glyph/crop boxes."""
    from html import escape
    from PIL import Image, ImageDraw, ImageFont
    directory.mkdir(parents=True, exist_ok=False)
    image = Image.new('RGB', (spec['width'], spec['height']), 'white')
    draw = ImageDraw.Draw(image)
    fonts = {size: ImageFont.truetype(str(font_path), size) for size in (12, 16)}
    line_width = spec['style']['line_width']
    hue = spec['style']['hue']
    stroke = (30 + hue // 3, 25, 35)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{spec["width"]}" height="{spec["height"]}" viewBox="0 0 {spec["width"]} {spec["height"]}">', '<rect width="100%" height="100%" fill="white"/>']
    for room in [row for row in spec['objects'] if row['category'] == 'room']:
        x0, y0, x1, y1 = room['bbox']
        draw.rectangle(room['bbox'], outline=stroke, width=line_width)
        svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="rgb{stroke}" stroke-width="{line_width}"/>')
    for anchor in spec['anchors']:
        x, y = anchor['origin']
        font = fonts[anchor['font_size']]
        bbox = list(draw.textbbox((x, y), anchor['text'], font=font))
        if not (0 <= bbox[0] < bbox[2] <= spec['width'] and 0 <= bbox[1] < bbox[3] <= spec['height']):
            raise ValueError('Synthetic source text is outside the page')
        anchor['bbox'] = bbox
        draw.text((x, y), anchor['text'], font=font, fill='black')
        svg.append(f'<text x="{x}" y="{y+anchor["font_size"]-1}" font-family="DejaVu Sans" font-size="{anchor["font_size"]}">{escape(anchor["text"])}</text>')
        spec['objects'].append(fact(anchor['id'], 'text', bbox, label=anchor['text'], method='printed'))
    for symbol in spec['symbols']:
        x0, y0, x1, y1 = symbol['bbox']
        if symbol['category'] == 'window':
            draw.rectangle(symbol['bbox'], outline=(0, 60, 160), width=2)
            draw.line([x0 + 5, y0, x0 + 5, y1], fill=(0, 60, 160), width=2)
            svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="#003ca0" stroke-width="2"/><path d="M{x0+5},{y0}V{y1}" stroke="#003ca0" stroke-width="2"/>')
        elif symbol['category'] == 'door':
            draw.line([x0, y0, x0, y1, x1, y1], fill='black', width=2)
            draw.arc(symbol['bbox'], 180, 270, fill='black', width=2)
            svg.append(f'<path d="M{x0},{y0}V{y1}H{x1} M{x0},{y0}Q{x1},{y0} {x1},{y1}" fill="none" stroke="black" stroke-width="2"/>')
        else:
            draw.rectangle([x0, y0, x1, y0 + 7], outline='black', width=2)
            draw.ellipse([x0 + 3, y0 + 7, x1 - 3, y1], outline='black', width=2)
            svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="7" fill="none" stroke="black"/><ellipse cx="{(x0+x1)/2}" cy="{(y0+7+y1)/2}" rx="8" ry="9" fill="none" stroke="black"/>')
    svg.append('</svg>')
    image.save(directory / 'page.png', optimize=False)
    (directory / 'page.svg').write_text('\n'.join(svg), encoding='utf-8')
    (directory / 'scene.json').write_bytes(canonical(spec).encode('utf-8'))
    return image


def query_plan(operation, category, **selection):
    return {'queries': {'q': {'operation': operation, 'selection': {'category': category, **selection}}}, 'unit': 'count'}


def tasks(spec, language):
    rooms = [row for row in spec['objects'] if row['category'] == 'room']
    room = rooms[spec['variant'] % len(rooms)]
    number = room['number']
    anchor = next(row for row in spec['anchors'] if row['id'] == room['id'] + '-number')
    region = normalize_box(anchor['bbox'], spec)
    for index, template in enumerate(QUESTIONS[language]):
        selection, exclusion = {}, []
        basis, escalation, reason = None, 'none', None
        plan = None
        if index in (0, 1, 2, 6):
            category = 'door' if index == 1 else 'toilet' if index == 6 else 'window'
            if index == 1:
                selection['within'] = room['id']
            if index == 2:
                selection['exclude_within'] = [room['id']]
                exclusion = [{'within': room['id']}]
            plan = query_plan('count', category, **selection)
            # Toilets are outside the existing geometry classifier's class list.
            step = {'tool': 'crop_region', 'arguments': {'bbox': normalize_box(room['bbox'], spec)}} if category == 'toilet' else {
                'tool': 'get_algorithms', 'arguments': {'classes': ['room', category]}}
            escalation = 'vision' if category == 'toilet' else 'none'
            operation = 'count'
            scope = {'category': category, **selection}
        elif index in (3, 4):
            basis = 'printed' if index == 3 else 'derived'
            operation = 'measure_area'
            scope = {'category': 'room', 'number': number}
            if index == 4 and not spec['dimensions_available']:
                reason = 'No source dimensions or calibrated scale are present'
                operation = 'abstain'
                step = {'tool': 'reflect', 'arguments': {'draft': '', 'checks': ['Source measurement evidence unavailable'],
                        'unresolved': ['Missing scale or dimensions'], 'next_action': 'abstain'}}
            else:
                plan = {'queries': {'q': {'operation': 'sum', 'selection': {'category': 'room' if index == 3 else 'room_geometry', 'number': number},
                                         'quantity': 'm2', 'area_basis': basis}}, 'unit': 'm2'}
                step = {'tool': 'read_text', 'arguments': {'query': '', 'bbox': normalize_box(room['bbox'], spec)}}
        elif index == 5:
            operation, scope = 'read_text', {'category': 'text', 'ids': [anchor['id']], 'normalized_bbox': region}
            plan = query_plan('select', 'text', ids=[anchor['id']])
            plan['unit'] = 'text'
            step = {'tool': 'read_text', 'arguments': {'query': '', 'bbox': region}}
        else:
            operation, scope, reason = 'abstain', {'category': 'door', 'room_number': '99.99'}, 'Requested room is absent from the complete synthetic source inventory'
            step = {'tool': 'reflect', 'arguments': {'draft': '', 'checks': ['Requested room is not registered'],
                    'unresolved': ['Unknown room 99.99'], 'next_action': 'abstain'}}
        target = {'operation': operation, 'scope': scope, 'exclusions': exclusion, 'quantity_basis': basis,
                  'steps': [step], 'escalation': escalation, 'abstain_reason': reason}
        yield {'task_index': index, 'question': template.format(number=number, region=canonical(region)), 'target': target,
               'oracle_plan': plan, 'expected_abstention': reason is not None}


def normalize_box(bbox, spec):
    return [round(value * 1000 / spec['width' if index % 2 == 0 else 'height'], 6) for index, value in enumerate(bbox)]


def provenance(spec, source_path, source_hash, spec_path, spec_hash, contract_hash):
    return {'origin': VERSION, 'license': 'CC0-1.0', 'rights_declaration': RIGHTS,
            'source_path': source_path, 'source_sha256': source_hash, 'scene_spec_path': spec_path,
            'scene_spec_sha256': spec_hash, 'tool_contract_sha256': contract_hash,
            'label_method': 'executable_synthetic_gold', 'review_status': 'synthetic_oracle', 'not_stoa': True}


def oracle_scene(spec, source_hash):
    """Perfect construction facts for diagnostics; never reader-produced claims."""
    return {'key': digest([spec['group_id'], spec['variant']]), 'source_sha256': source_hash,
            'raster_sha256': source_hash, 'page_index': 0, 'width': spec['width'], 'height': spec['height'],
            'recipe': {'synthetic_oracle': VERSION}, 'objects': spec['objects'],
            'coverage': [{'category': category, 'status': 'searched', 'reader': VERSION, 'scope': 'page',
                          'reason': 'Complete known procedural construction, not real-reader coverage'}
                         for category in ('window', 'door', 'toilet', 'room', 'room_geometry', 'text')]}


def validate_oracle(spec, source_hash, rows):
    from scene_contracts import DrawingScene
    from scene_query import QueryPlan, execute
    scene = DrawingScene.model_validate(oracle_scene(spec, source_hash))
    for row in rows:
        if row['oracle_plan'] is not None:
            row['oracle_result'] = execute(scene, QueryPlan.model_validate(row['oracle_plan']))
        elif row['expected_abstention']:
            unknown_room = row['target']['scope'].get('room_number')
            if unknown_room is not None:
                if any(fact.get('number') == unknown_room for fact in spec['objects'] if fact['category'] == 'room'):
                    raise ValueError('Synthetic unknown-room abstention contradicts the source')
            elif spec['dimensions_available']:
                raise ValueError('Synthetic missing-dimension abstention contradicts the source')
        else:
            raise ValueError('Synthetic task lacks an executable oracle')


def projected_router(record):
    public = record['source_facts']['observations']
    prompt = [{'role': 'system', 'content': 'Choose a source-grounded next tool decision. Return only the target decision JSON. Synthetic tool observations are advisory; do not invent facts or scale.'},
              {'role': 'user', 'content': canonical({'question': record['question'], 'observations': public, 'tools': TOOLS})}]
    return {key: deepcopy(record[key]) for key in ('id', 'group_id', 'scene_family', 'split', 'language', 'provenance', 'available_tools', 'target', 'label_status')} | {
        'prompt': prompt, 'completion': [{'role': 'assistant', 'content': canonical(record['target'])}]}


def evaluation_record(record):
    """Harness-only expected outputs. Model input must use an explicit allowlist."""
    oracle = record['source_facts']['oracle']
    result = oracle.get('oracle_result')
    return {key: record[key] for key in ('id', 'group_id', 'scene_family', 'split', 'language', 'question')} | {
        'source_path': record['provenance']['source_path'], 'source_sha256': record['provenance']['source_sha256'],
        'expected': {'value': result['value'] if result else None,
                     'unit': result['unit'] if result else 'm2' if record['target']['quantity_basis'] else 'count',
                     'abstain': oracle['expected_abstention']}}


def evaluation_input(record):
    """Answer-blind source/question projection; kind describes the request only."""
    basis = record['target']['quantity_basis']
    category = record['target']['scope'].get('category')
    return {key: record[key] for key in ('id', 'group_id', 'scene_family', 'split', 'language', 'question')} | {
        'kind': 'measure_area' if basis else 'read_text' if category == 'text' else 'count',
        'unit': 'm2' if basis else 'text' if category == 'text' else 'count',
        'source_path': record['provenance']['source_path'], 'source_sha256': record['provenance']['source_sha256']}


def deduplicate_visual_splits(streams, output):
    """Exclude exact crop duplicates across splits without moving source families."""
    owners, hashes, counts = {}, {}, {}
    for split in SPLITS:
        admitted = []
        for row in streams[split]:
            image = row['images'][0]
            if image not in hashes:
                hashes[image] = digest((output / image).read_bytes())
            image_hash = hashes[image]
            if image_hash in owners and owners[image_hash] != split:
                continue
            owners[image_hash] = split
            admitted.append(row)
        counts[split] = {'candidate_rows': len(streams[split]), 'excluded_cross_split_crop_duplicates': len(streams[split]) - len(admitted),
                         'remaining_rows_before_cap': len(admitted)}
        streams[split] = admitted
    return counts


def vision_records(spec, image, relative, output, source_provenance):
    candidates = []
    rooms = [row for row in spec['objects'] if row['category'] == 'room'][:2]
    for room in rooms:
        candidates.extend({'category': 'text', 'text': anchor['text'], 'bbox': anchor['bbox'], 'id': anchor['id']}
                          for anchor in spec['anchors'] if anchor['room_id'] == room['id'] and anchor['kind'] in ('number', 'label', 'area'))
        candidates.append(next(row for row in spec['symbols'] if row['room_id'] == room['id'] and row['category'] == 'window'))
    for index, item in enumerate(candidates):
        x0, y0, x1, y1 = item['bbox']
        crop_box = [max(0, math.floor(x0 - 8)), max(0, math.floor(y0 - 8)), min(spec['width'], math.ceil(x1 + 8)), min(spec['height'], math.ceil(y1 + 8))]
        crop = image.crop(crop_box)
        crop_path = relative / f'crop-{index:02d}.png'
        crop.save(output / crop_path, optimize=False)
        crop_spec = {'width': crop.width, 'height': crop.height}
        local = [x0 - crop_box[0], y0 - crop_box[1], x1 - crop_box[0], y1 - crop_box[1]]
        target = {'kind': 'source_observation', 'category': item['category'], 'text': item.get('text', ''),
                  'bbox': normalize_box(local, crop_spec), 'coordinate_frame': 'crop_normalized_0_1000',
                  'source_bbox': normalize_box(item['bbox'], spec), 'source_frame': 'page_normalized_0_1000',
                  'visibility': 'fully_visible', 'synthetic_symbol_convention': item['category'] != 'text'}
        language = LANGUAGES[(spec['variant'] + index) % 2]
        instruction = {'en': 'Read the source text or identify the defined synthetic symbol and its box.',
                       'de': 'Lies den Quelltext oder erkenne das definierte synthetische Symbol und seinen Rahmen.',
                       'fi': 'Lue lähdeteksti tai tunnista määritelty synteettinen symboli ja sen rajaus.',
                       'fr': 'Lis le texte source ou identifie le symbole synthétique défini et son cadre.'}[language]
        yield {'id': f'{spec["group_id"]}-v{spec["variant"]:04d}-visual-{index:02d}', 'group_id': spec['group_id'],
               'scene_family': spec['scene_family'], 'split': spec['split'], 'language': language,
               'provenance': source_provenance, 'label_status': 'executable_gold', 'images': [crop_path.as_posix()],
               'messages': [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': instruction + '\n' + canonical({
                   'crop_bbox_page_px': crop_box, 'source_size': [spec['width'], spec['height']],
                   'symbol_conventions': 'window: outlined blue rectangle with inset vertical line; door: black L and swing arc; toilet: tank rectangle and oval bowl',
                   'output_schema': list(target)})}]}, {'role': 'assistant', 'content': canonical(target)}], 'target': target}
    for room_index, room in enumerate(rooms):
        crop_box = [math.floor(room['bbox'][0] - 4), math.floor(room['bbox'][1] - 4), math.ceil(room['bbox'][2] + 4), math.ceil(room['bbox'][3] + 4)]
        crop = image.crop(crop_box)
        path = relative / f'room-{room_index:02d}-inventory.png'
        crop.save(output / path, optimize=False)
        for category in ('window', 'door', 'toilet'):
            objects = []
            for item in spec['symbols']:
                if item['room_id'] != room['id'] or item['category'] != category:
                    continue
                local = [value - crop_box[index % 2] for index, value in enumerate(item['bbox'])]
                objects.append({'category': category, 'bbox': normalize_box(local, {'width': crop.width, 'height': crop.height}),
                                'source_bbox': normalize_box(item['bbox'], spec)})
            target = {'kind': 'local_inventory', 'category': category, 'count': len(objects), 'objects': objects,
                      'coordinate_frame': 'crop_normalized_0_1000', 'source_frame': 'page_normalized_0_1000',
                      'coverage': 'complete_procedural_source', 'synthetic_symbol_convention': True}
            language = LANGUAGES[(spec['variant'] + room_index) % 2]
            instruction = (f'Count and locate every {category} in this complete owned synthetic room crop. Return the local inventory JSON.'
                           if language == 'en' else f'Zähle und lokalisiere jedes Symbol der Klasse {category} im vollständigen synthetischen Raumausschnitt. Antworte mit dem Inventar-JSON.')
            yield {'id': f'{spec["group_id"]}-v{spec["variant"]:04d}-inventory-{room_index}-{category}', 'group_id': spec['group_id'],
                   'scene_family': spec['scene_family'], 'split': spec['split'], 'language': language,
                   'provenance': source_provenance, 'label_status': 'executable_gold', 'images': [path.as_posix()], 'target': target,
                   'messages': [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': instruction + '\n' + canonical({
                       'crop_bbox_page_px': crop_box, 'source_size': [spec['width'], spec['height']],
                       'symbol_conventions': 'window: outlined blue rectangle with inset vertical line; door: black L and swing arc; toilet: tank rectangle and oval bowl',
                       'output_schema': list(target)})}]}, {'role': 'assistant', 'content': canonical(target)}]}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(canonical(row) + '\n' for row in rows), encoding='utf-8')


def build(output, *, variants=24, router_train=3000, vision_train=800, font_path=None):
    output = require_remote(output)
    if not 1 <= variants <= 100 or not 1 <= router_train <= 6000 or not 1 <= vision_train <= 1500:
        raise ValueError('Synthetic data budget outside the approved envelope')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite an existing synthetic packet')
    output.mkdir(parents=True, exist_ok=True)
    font_path = Path(font_path or os.environ.get('PLANPROOF_FREE_FONT_PATH') or '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not font_path.is_file():
        raise ValueError('An explicit available Unicode font is required; no fallback download')
    from PIL import __version__ as pillow_version
    backend = Path(__file__).resolve().parents[1] / 'backend'
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    contract = {'version': VERSION, 'tools': {name: {'description': 'Existing DrawingAgent ' + name + ' action', 'parameters': schema} for name, schema in TOOLS.items()},
                'router_target_schema': TARGET_SCHEMA, 'vision_target_schema': VISION_TARGET_SCHEMA,
                'tool_source_sha256': digest((backend / 'question_agent.py').read_bytes()),
                'query_source_sha256': digest((backend / 'scene_query.py').read_bytes()),
                'target_format': 'training-record.schema target; exact observable tool decisions, not hidden reasoning'}
    contract_hash = digest(contract)
    (output / 'tool-contract.json').write_bytes(canonical(contract).encode('utf-8'))
    canonical_rows, router, vision = [], {key: [] for key in SPLITS}, {key: [] for key in SPLITS}
    for family in range(len(LAYOUTS)):
        for variant in range(variants):
            spec = scene_spec(family, variant)
            relative = Path('sources') / f'f{family:02d}-v{variant:04d}'
            image = render(spec, output / relative, font_path)
            source_hash = digest((output / relative / 'page.png').read_bytes())
            spec_hash = digest((output / relative / 'scene.json').read_bytes())
            proof = provenance(spec, (relative / 'page.png').as_posix(), source_hash,
                               (relative / 'scene.json').as_posix(), spec_hash, contract_hash)
            observations = {'source_sha256': source_hash, 'source_frame': 'page_normalized_0_1000',
                            'dimensions_available': spec['dimensions_available'],
                            'room_inventory': [{'id': room['id'], 'number': room['number'], 'bbox': normalize_box(room['bbox'], spec)}
                                               for room in spec['objects'] if room['category'] == 'room'],
                            'native_text_available': True, 'inventory_status': 'complete_synthetic_construction'}
            for language in LANGUAGES:
                generated = list(tasks(spec, language))
                validate_oracle(spec, source_hash, generated)
                for task in generated:
                    admitted = language in ('en', 'de')
                    record_proof = proof if admitted else {**proof, 'label_method': 'model_draft', 'review_status': 'draft_not_trainable'}
                    record = {'id': f'{spec["group_id"]}-v{variant:04d}-{language}-q{task["task_index"]}',
                              'group_id': spec['group_id'], 'scene_family': spec['scene_family'], 'split': spec['split'],
                              'language': language, 'provenance': record_proof, 'question': task['question'], 'available_tools': list(TOOLS),
                              'target': task['target'], 'label_status': 'executable_gold' if admitted else 'draft_not_trainable',
                              'source_facts': {'observations': observations, 'scene': oracle_scene(spec, source_hash),
                                               'oracle': {key: task[key] for key in ('oracle_plan', 'expected_abstention', 'oracle_result') if key in task},
                                               'template_semantics': 'Controlled authored language grammar; program-equivalent, no human-review claim'}}
                    canonical_rows.append(record)
                    if admitted:
                        router[spec['split']].append(projected_router(record))
            vision[spec['split']].extend(vision_records(spec, image, relative, output, proof))
    visual_deduplication = deduplicate_visual_splits(vision, output)
    # Stable hash selection avoids lexicographic family/language truncation.
    summaries = {}
    for split in SPLITS:
        router[split].sort(key=lambda row: digest(row['id']))
        vision[split].sort(key=lambda row: digest(row['id']))
        if split == 'train' and (len(router[split]) < router_train or len(vision[split]) < vision_train):
            raise ValueError('Insufficient owned scenes for the requested admitted training counts')
        router[split] = router[split][:router_train if split == 'train' else 384]
        vision[split] = vision[split][:vision_train if split == 'train' else 100]
        write_jsonl(output / 'router' / (split + '.jsonl'), router[split])
        write_jsonl(output / 'vision' / (split + '.jsonl'), vision[split])
        evaluation = [evaluation_record(row) for row in canonical_rows if row['split'] == split and row['label_status'] == 'executable_gold']
        write_jsonl(output / 'evaluation' / (split + '.jsonl'), evaluation)
        write_jsonl(output / 'evaluation_inputs' / (split + '.jsonl'),
                    [evaluation_input(row) for row in canonical_rows if row['split'] == split and row['label_status'] == 'executable_gold'])
        summaries[split] = {'router': len(router[split]), 'vision': len(vision[split]),
                            'groups': sorted({row['group_id'] for row in canonical_rows if row['split'] == split})}
    # Canonical records retain audit-only scene/oracle data; trainer reads only
    # validated projections. Canonical provenance obeys the existing strict schema.
    schema_rows = deepcopy(canonical_rows)
    for row in schema_rows:
        row['source_facts']['provenance_manifest'] = row['provenance']
        row['provenance'] = {key: row['provenance'][key] for key in ('origin', 'license', 'source_sha256', 'label_method', 'not_stoa')}
    write_jsonl(output / 'records.jsonl', schema_rows)
    files = {path.relative_to(output).as_posix(): digest(path.read_bytes()) for path in sorted(output.rglob('*')) if path.is_file()}
    manifest = {'schema': 'planproof-owned-data-v1', 'protocol': 'planproof-owned-data-v1', 'generator': VERSION,
                'generator_sha256': digest(Path(__file__).read_bytes()), 'contract_sha256': contract_hash, 'tool_contract_path': 'tool-contract.json',
                'rights_declaration': RIGHTS, 'review_status': 'synthetic_oracle', 'split_summaries': summaries,
                'admitted_languages': ['en', 'de'], 'draft_languages': ['fi', 'fr'],
                'evaluation_paths': {split: 'evaluation/' + split + '.jsonl' for split in SPLITS},
                'evaluation_input_paths': {split: 'evaluation_inputs/' + split + '.jsonl' for split in SPLITS},
                'visual_deduplication': visual_deduplication,
                'split_policy': 'Whole topology/style families before variants, rendering, translations and crops; eight training branches, one validation and one test branch',
                'render': {'font_sha256': digest(font_path.read_bytes()), 'pillow_version': pillow_version,
                           'python_version': sys.version, 'format': 'PNG source; SVG advisory rendering'},
                'files': files, 'qualification': 'Synthetic engineering/training data only; no real-drawing quality claim'}
    (output / 'manifest.json').write_bytes(canonical(manifest).encode('utf-8'))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--variants', type=int, default=24)
    parser.add_argument('--router-train', type=int, default=3000)
    parser.add_argument('--vision-train', type=int, default=800)
    parser.add_argument('--font-path')
    args = parser.parse_args()
    manifest = build(args.output, variants=args.variants, router_train=args.router_train, vision_train=args.vision_train, font_path=args.font_path)
    print(canonical({'schema': manifest['schema'], 'split_summaries': manifest['split_summaries'], 'manifest_sha256': digest(manifest)}))


if __name__ == '__main__':
    main()
