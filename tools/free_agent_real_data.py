"""Provenance-bound external floorplan questions, prepared on private CPU only.

This is a separate external-data protocol. It never impersonates the owned
synthetic corpus or weakens its existing training admission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import re
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

from tools.free_agent_data import TARGET_SCHEMA, TOOLS
from tools.free_agent_real_data_audit import benchmark_decoded_hash, decoded_fingerprints

VERSION = 'planproof-external-floorplan-qa-v1'
RESPLAN_REVISION = 'e2b78fe069aee1ab1e1828a612743f308e3c32a7'
RESPLAN_ZIP_SHA256 = 'f718de8865e51bbe93b49b584798e3c536ed6b4b8a5d32f01b56812f389aeb46'
RESPLAN_BASE = f'https://raw.githubusercontent.com/m-agour/ResPlan/{RESPLAN_REVISION}/'
CAD_URL = 'https://drive.usercontent.google.com/download?id=1HcyKt6qWeXog-tRfvEjdO3O3TN91PXGL&export=download&confirm=t'
SPLITS = ('train', 'validation', 'test')
ROOMS = ('living', 'bedroom', 'bathroom', 'kitchen', 'balcony', 'storage', 'stair', 'parking', 'garden', 'pool')
RENDER_PALETTE = dict(zip((*ROOMS,'wall','door','window','front_door'),(
    '#e6d3b1','#88b4e3','#90c9bd','#c5a0d8','#d9b567','#c5d57c','#f39d82',
    '#b3a899','#acd7a4','#75cbdc','#303030','#b65143','#1263a7','#8d4e95')))
CAD_ARCHIVE_SHA256 = '02502270b69bab90b67c1a3c45e89afd31733cafe61a6389054a5d9d3122b8ef'
CAD_TAXONOMY_URL = 'https://raw.githubusercontent.com/VITA-Group/CADTransformer/4cf93756642244e4cea35d99912b2d09b20f7387/config/anno_config.py'
CAD_CLASSES = dict(enumerate(('single_door','double_door','sliding_door','folding_door',
    'revolving_door','rolling_door','window','bay_window','blind_window','opening_symbol',
    'sofa','bed','chair','table','TV_cabinet','wardrobe','cabinet','gas_stove','sink','refrigerator',
    'airconditioner','bath','bath_tub','washing_machine','squat_toilet','urinal','toilet','stairs',
    'elevator','escalator','row_chairs','parking_spot','wall','curtain_wall','railing'),1))
CAD_V2_TO_V1 = {0:0,3:1,4:2,5:3,6:4,7:5,8:6,9:7,10:8,11:9,12:10,13:11,
    14:12,15:13,16:14,17:15,18:16,19:17,20:20,21:21,22:18,23:19,24:22,25:23,
    26:24,27:25,28:26,29:27,30:28,31:29,32:30,33:35,34:31,35:32,1:33,2:34}
BOX = {'type': 'array', 'minItems': 4, 'maxItems': 4,
       'items': {'type': 'number', 'minimum': 0, 'maximum': 1000}}
ANSWER_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['kind', 'category', 'value', 'unit', 'objects', 'coordinate_frame', 'coverage'],
    'properties': {
        'kind': {'enum': ['count', 'locate', 'classify', 'read_text', 'compare', 'spatial', 'abstain']},
        'category': {'type': 'string', 'minLength': 1},
        'value': {'type': ['integer', 'number', 'string', 'boolean', 'null']},
        'unit': {'enum': ['count', 'text', 'boolean', 'none']},
        'objects': {'type': 'array', 'maxItems': 24, 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['category', 'bbox'],
            'properties': {'category': {'type': 'string'}, 'bbox': BOX}}},
        'coordinate_frame': {'const': 'image_normalized_0_1000'},
        'coverage': {'enum': ['publisher_annotations', 'rendered_publisher_geometry', 'source_unavailable']}},
    'allOf': [
        {'if': {'properties': {'kind': {'const': 'count'}}},
         'then': {'properties': {'value': {'type': 'integer', 'minimum': 0}, 'unit': {'const': 'count'}}}},
        {'if': {'properties': {'kind': {'const': 'spatial'}}},
         'then': {'properties': {'value': {'type': 'boolean'}, 'unit': {'const': 'boolean'}}}},
        {'if': {'properties': {'kind': {'const': 'abstain'}}},
         'then': {'properties': {'value': {'type': 'null'}, 'unit': {'const': 'none'}}}},
        {'if': {'properties': {'kind': {'enum': ['locate','classify','read_text','compare']}}},
         'then': {'properties': {'value': {'type': 'string'}, 'unit': {'const': 'text'}}}},
    ]}
DE = {'living': 'Wohnraum', 'bedroom': 'Schlafzimmer', 'bathroom': 'Bad', 'kitchen': 'Küche',
      'balcony': 'Balkon', 'storage': 'Abstellraum', 'stair': 'Treppe', 'parking': 'Parkplatz',
      'garden': 'Garten', 'pool': 'Pool', 'door': 'Tür', 'window': 'Fenster', 'front_door': 'Haustür',
      'toilet': 'Toilette', 'single_door': 'einflügelige Tür', 'double_door': 'zweiflügelige Tür'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    if isinstance(value, Path):
        h = hashlib.sha256()
        with value.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical(value) + '\n', encoding='utf-8')


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'PlanProof-research'}), timeout=180) as response:
        return response.read()


def safe_relative(root, name):
    if not isinstance(name, str) or '\\' in name or not name or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
        raise ValueError('Unsafe dataset path')
    path = (Path(root) / name).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError('Dataset path escaped root')
    return path


class GeometryOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('shapely.io', 'from_wkb'), ('shapely.geometry.base', 'geom_factory'),
                   ('numpy', 'dtype'), ('numpy', 'ndarray'), ('numpy.core.multiarray', '_reconstruct'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
                   ('numpy._core.multiarray', 'scalar')}
        if (module, name) not in allowed:
            raise ValueError(f'Unapproved dataset pickle global: {module}.{name}')
        return super().find_class(module, name)


def load_resplan(path):
    if digest(Path(path)) != RESPLAN_ZIP_SHA256:
        raise ValueError('Official ResPlan archive bytes differ')
    with zipfile.ZipFile(path) as archive:
        return GeometryOnlyUnpickler(io.BytesIO(archive.read('ResPlan.pkl'))).load()


def polygon_parts(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if geometry.geom_type == 'MultiPolygon':
        return list(geometry.geoms)
    raise ValueError('Only publisher polygon instances are admitted')


def geometry_identity(plan):
    """Publisher None means no geometry, and must stay explicit in provenance."""
    return digest({k:plan[k].wkb_hex if plan[k] is not None else None
                   for k in (*ROOMS,'wall','door','window','front_door') if k in plan})


def norm_box(bounds, width, height):
    values = [float(v) for v in bounds]
    if not all(math.isfinite(v) for v in values) or width <= 0 or height <= 0:
        raise ValueError('Nonfinite or empty frame')
    x0, y0, x1, y1 = values
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError('Box outside authoritative image')
    return [round(1000 * v / (width if i % 2 == 0 else height), 4) for i, v in enumerate(values)]


def answer(kind, category, value, coverage, objects=()):
    unit = 'count' if kind == 'count' else 'boolean' if kind == 'spatial' else 'none' if kind == 'abstain' else 'text'
    return {'kind': kind, 'category': category, 'value': value, 'unit': unit,
            'objects': list(objects), 'coordinate_frame': 'image_normalized_0_1000', 'coverage': coverage}


def render_resplan(plan, size=640):
    """Render real publisher geometry. Added labels are explicitly our annotations.

    Coordinates in the actual pickle are normalized, despite generic website
    metric-coordinate wording. No conversion to metres is guessed here.
    """
    from PIL import Image, ImageDraw, ImageFont
    from shapely.ops import unary_union
    present = {key: polygon_parts(plan.get(key)) for key in (*ROOMS, 'wall', 'door', 'window', 'front_door')}
    all_polys = [g for geoms in present.values() for g in geoms]
    if not all_polys or any(not g.is_valid for g in all_polys):
        raise ValueError('Missing or invalid publisher geometry')
    bounds = unary_union(all_polys).bounds
    x0, y0, x1, y1 = bounds
    scale = (size - 192) / max(x1 - x0, y1 - y0)
    ox = (size - (x1 - x0) * scale) / 2
    oy = 144 + ((size - 192) - (y1 - y0) * scale) / 2
    def point(x, y):
        return (ox + (x - x0) * scale, oy + (y - y0) * scale)
    def box_of(g):
        a, b, c, d = g.bounds
        return [*point(a, b), *point(c, d)]
    image = Image.new('RGB', (size, size), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=12)
    objects, labels = [], []
    for category in (*ROOMS, 'wall', 'window', 'door', 'front_door'):
        for index, geom in enumerate(present[category]):
            polygon = [point(x, y) for x, y in geom.exterior.coords]
            draw.polygon(polygon, fill=RENDER_PALETTE[category], outline='#777777')
            for ring in geom.interiors:
                draw.polygon([point(x, y) for x, y in ring.coords], fill='white')
            if category != 'wall':
                bounds_px = box_of(geom)
                if bounds_px[2] - bounds_px[0] < 1 or bounds_px[3] - bounds_px[1] < 1:
                    raise ValueError('Publisher instance not resolved by render')
                obj = {'category': category, 'bbox': norm_box(bounds_px, size, size),
                       'id': f'{category}-{index + 1}', 'area_render_units2': float(geom.area)}
                objects.append(obj)
                if category in ROOMS:
                    center = point(*geom.representative_point().coords[0])
                    labels.append((obj, center, f'{category} {index + 1}'))
    # Paint labels last; clip text to the authoritative image only. Text targets
    # use the actual visible text box, never a room's unrelated polygon box.
    painted = []
    for obj, center, text in labels:
        width = draw.textbbox((0, 0), text, font=font)[2]
        pos = (max(2, min(size - width - 2, center[0] - width / 2)), max(144, min(size - 16, center[1] - 6)))
        bounds_px = list(draw.textbbox(pos, text, font=font))
        region = norm_box(bounds_px, size, size)
        def overlaps(a,b):
            return min(a[2],b[2]) > max(a[0],b[0]) and min(a[3],b[3]) > max(a[1],b[1])
        if any(overlaps(region,b) for b in painted) or any(overlaps(region,o['bbox']) for o in objects if o['category'] in ('window','door','front_door')):
            continue
        draw.rectangle(bounds_px, fill='white')
        draw.text(pos, text, font=font, fill='black')
        obj['label'] = text
        obj['label_bbox'] = region
        painted.append(region)
    legend_font=ImageFont.load_default(size=10)
    draw.text((8,5),'Publisher geometry render; added semantic legend and room labels; scale unavailable',fill='black',font=legend_font)
    for index,(category,fill) in enumerate(RENDER_PALETTE.items()):
        lx,ly=8+(index%7)*89,30+(index//7)*23
        draw.rectangle([lx,ly,lx+10,ly+10],fill=fill,outline='black')
        draw.text((lx+13,ly),category,fill='black',font=legend_font)
    return image, objects, {'kind': 'uniform_affine_y_down', 'source_bounds': list(bounds),
                            'scale': scale, 'offset': [ox, oy], 'size': [size, size], 'metric_scale_available': False,
                            'semantic_palette':RENDER_PALETTE,'semantic_legend_visible':True}


def semantic_fingerprint(plan, resolution=64):
    """D4-invariant labeled raster for duplicate candidate generation only."""
    import numpy as np
    from PIL import Image, ImageDraw
    from shapely.ops import unary_union
    cats = (*ROOMS, 'wall', 'door', 'window', 'front_door')
    parts = {cat: polygon_parts(plan.get(cat)) for cat in cats}
    geoms = [g for shapes in parts.values() for g in shapes]
    if not geoms:
        raise ValueError('Empty publisher plan')
    x0, y0, x1, y1 = unary_union(geoms).bounds
    extent = max(x1 - x0, y1 - y0)
    image = Image.new('L', (resolution, resolution), 0)
    draw = ImageDraw.Draw(image)
    for label, cat in enumerate(cats, 1):
        for poly in parts[cat]:
            points = [((x - x0) / extent * (resolution - 1), (y - y0) / extent * (resolution - 1)) for x, y in poly.exterior.coords]
            draw.polygon(points, fill=label)
            for ring in poly.interiors:
                draw.polygon([((x-x0)/extent*(resolution-1),(y-y0)/extent*(resolution-1)) for x,y in ring.coords], fill=0)
    array = np.asarray(image)
    # Preserve both semantic and structural pixels, with translation tolerance
    # handled by the later candidate comparison, not claims of perfect dedup.
    views = [np.rot90(a, k) for a in (array, np.fliplr(array)) for k in range(4)]
    return min(v.tobytes() for v in views)


def protect_splits(items):
    """Preserve publisher splits, remove duplicate clusters from fitting.

    Exact D4 semantic rasters plus conservative 16x16 coarse candidates followed
    by >=0.90 foreground union agreement catch publisher near duplicates without
    comparing every possible plan pair. Residual near duplicates remain unknown.
    """
    import numpy as np
    parents = list(range(len(items)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i, j):
        parents[find(i)] = find(j)
    hashes, buckets = {}, defaultdict(list)
    for i, item in enumerate(items):
        raw = item['fingerprint']
        exact = digest(raw)
        if exact in hashes:
            union(i, hashes[exact])
        hashes[exact] = i
        raster = np.frombuffer(raw, dtype=np.uint8).reshape(64,64)
        # Quantized positions of labels distinguish apartment layouts rather
        # than merging every rectangular outer boundary.
        counts = tuple(int((raster == label).sum() / 64) for label in range(1,15))
        key = tuple(int(v / 3) for v in counts)
        for j in buckets[key]:
            other = np.frombuffer(items[j]['fingerprint'], dtype=np.uint8).reshape(64,64)
            foreground = (raster > 0) | (other > 0)
            agreement = ((raster == other) & foreground).sum() / max(1, foreground.sum())
            if agreement >= .90:
                union(i, j)
        buckets[key].append(i)
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    removed, admitted = [], []
    rank = {'train': 0, 'validation': 1, 'test': 2}
    for members in groups.values():
        keep_split = max((items[i]['split'] for i in members), key=rank.get)
        representative = min(i for i in members if items[i]['split'] == keep_split)
        group_id = 'resplan-cluster-' + digest(sorted(items[i]['source_id'] for i in members))[:20]
        for i in members:
            item = items[i]
            if i != representative:
                removed.append({'source_id': item['source_id'], 'publisher_split': item['split'],
                                'reason': 'duplicate_cluster', 'kept_source_id': items[representative]['source_id'], 'group_id': group_id})
            else:
                admitted.append({**item, 'group_id': group_id})
    return admitted, removed


def make_questions(source_id, objects, coverage, rendered, seed=0, eligible_categories=None):
    """Generate distinct observable tasks; alternate EN/DE, no API labels."""
    categories = sorted({o['category'] for o in objects})
    eligible = set(eligible_categories or (*ROOMS,'window','door','front_door'))
    positive=[c for c in categories if c in eligible]
    negative=sorted(eligible-set(categories))
    if positive:
        n=seed%len(positive)
        positive=positive[n:]+positive[:n]
    if negative:
        n=seed%len(negative)
        negative=negative[n:]+negative[:n]
    candidates=positive[:7]+negative[:3]
    sampled=[objects[(seed+i*max(1,len(objects)//2))%len(objects)] for i in range(min(2,len(objects)))]
    serial = 0
    def emit(kind, category, value, en, de, targets=(), query=None):
        nonlocal serial
        language = ('en','de')[(serial + seed) % 2]
        row = {'task':kind, 'question':en if language == 'en' else de, 'language':language,
               'target':answer(kind,category,value,coverage,targets), 'query_region':query}
        serial += 1
        return row
    for category in candidates[:12]:
        matching = [o for o in objects if o['category'] == category]
        label = DE.get(category, category.replace('_',' '))
        yield emit('count', category, len(matching),
                   f'How many annotated {category.replace("_"," ")} instances are visible in this complete image?',
                   f'Wie viele annotierte Instanzen der Klasse {label} sind in diesem vollständigen Bild sichtbar?')
    for obj in sampled:
        region=obj['bbox']
        category='window' if 'window' in eligible else categories[0]
        count=sum(o['category']==category and region[0] <= (o['bbox'][0]+o['bbox'][2])/2 <= region[2]
                  and region[1] <= (o['bbox'][1]+o['bbox'][3])/2 <= region[3] for o in objects)
        yield emit('count',category,count,
                   f'How many annotated {category} instances have their bounding-box center inside region {canonical(region)}?',
                   f'Wie viele annotierte Instanzen der Klasse {DE.get(category,category)} haben ihre Rahmenmitte innerhalb {canonical(region)}?',query=region)
    for category in positive[:5]:
        matching = [o for o in objects if o['category'] == category]
        if not 1 <= len(matching) <= 12:
            continue
        boxes = [{'category':category,'bbox':o['bbox']} for o in matching]
        yield emit('locate', category, category,
                   f'Locate every annotated {category.replace("_"," ")} instance. Return all bounding boxes.',
                   f'Lokalisiere alle annotierten Instanzen der Klasse {DE.get(category,category)} und gib alle Rahmen zurück.', boxes)
    for obj in sampled:
        region = obj['bbox']
        yield emit('classify', obj['category'], obj['category'],
                   f'Identify the annotated object whose bounding box is {canonical(region)}.',
                   f'Bestimme die Klasse des annotierten Objekts mit Rahmen {canonical(region)}.',
                   [{'category':obj['category'],'bbox':region}], region)
    if rendered:
        labeled = [o for o in objects if o.get('label')]
        for obj in labeled[:2]:
            region = obj['label_bbox']
            yield emit('read_text','text',obj['label'],
                       f'Transcribe exactly the added room label within {canonical(region)}.',
                       f'Lies die hinzugefügte Raumbeschriftung innerhalb {canonical(region)} exakt ab.', (), region)
        if len(labeled) >= 2:
            a,b = labeled[:2]
            if abs(a['area_render_units2']-b['area_render_units2']) > .01:
                bigger = a if a['area_render_units2'] > b['area_render_units2'] else b
                yield emit('compare','room',bigger['label'],
                           f'Which labeled polygon has the larger area: {a["label"]} or {b["label"]}? Reply with its label.',
                           f'Welcher beschriftete Polygonraum ist größer: {a["label"]} oder {b["label"]}? Antworte mit der Beschriftung.')
            ax = (a['bbox'][0]+a['bbox'][2])/2
            bx = (b['bbox'][0]+b['bbox'][2])/2
            yield emit('spatial','room',ax < bx,
                       f'Is the bounding-box center of {a["label"]} left of the bounding-box center of {b["label"]}?',
                       f'Liegt die Rahmenmitte von {a["label"]} links von der Rahmenmitte von {b["label"]}?')
    # This source exposes no metric calibration; do not invent one from pixels.
    yield emit('abstain','metric_area',None,
               'Give the exact floor area in square metres. No dimensions, scale or metric calibration are provided.',
               'Nenne die exakte Grundfläche in Quadratmetern. Maße, Maßstab und metrische Kalibrierung fehlen.')


def router_target(row):
    kind, category = row['task'], row['target']['category']
    # A text-only router cannot infer an unidentified object's visual class.
    # Its next program requests a bounded inspection; only the VLM gets the
    # class label as its target. Other templates explicitly name their class.
    scope = {'category': 'object' if kind == 'classify' else category}
    region = row.get('query_region') or [0,0,1000,1000]
    if row.get('query_region'):
        scope['normalized_bbox'] = region
    escalation, reason = 'vision', None
    operation = 'inspect' if kind == 'classify' else 'compare' if kind == 'spatial' else kind
    if kind == 'abstain':
        operation, escalation = 'abstain', 'none'
        reason = 'No dimensions or calibrated metric scale are supplied'
        step = {'tool':'reflect','arguments':{'draft':'','checks':['Metric calibration unavailable'],
                 'unresolved':['Missing scale or dimensions'],'next_action':'abstain'}}
    elif kind in ('count','locate') and not row.get('query_region') and category in ('door','window','stair','bedroom','bathroom','kitchen','living','balcony','storage'):
        cls = category if category in ('door','window') else 'stairs' if category == 'stair' else 'room'
        step = {'tool':'get_algorithms','arguments':{'classes':[cls]}}
        escalation = 'none'
    else:
        step = {'tool':'crop_region','arguments':{'bbox':region}}
    return {'operation':operation,'scope':scope,'exclusions':[],'quantity_basis':None,
            'steps':[step],'escalation':escalation,'abstain_reason':reason}


def contract():
    return {'protocol':VERSION,'router_target_schema':deepcopy(TARGET_SCHEMA),'vision_target_schema':ANSWER_SCHEMA,
            'tools':{name:{'parameters':schema} for name,schema in TOOLS.items()},
            'coverage_note':'Counts reflect admitted publisher annotation instances, not independently reviewed architectural truth.',
            'classification_note':'Classify is a bounded annotated-box query, not free-form image classification.',
            'metric_note':'No guessed metres-per-pixel; metric-area questions abstain.'}


def public_vision_prompt(question, proof, schema):
    user_text=question+'\n'+canonical({'image_size':proof['image_size'],
        'coordinate_frame':'image_normalized_0_1000','coverage':proof['coverage']})
    return [{'role':'system','content':'Return one JSON object only, without Markdown. Normative output schema: '+canonical(schema)},
            {'role':'user','content':[{'type':'image'},{'type':'text','text':user_text}]}]


def public_router_prompt(question, proof, region, schemas):
    return [{'role':'system','content':'Choose the next observable DrawingAgent program. No Markdown. Output schema: '+canonical(schemas['router_target_schema'])+
             '\nAvailable tool parameter schemas: '+canonical(schemas['tools'])},
            {'role':'user','content':canonical({'question':question,'source_kind':proof['source_kind'],
              'metric_scale_available':False,'native_text_available':False,'region':region})}]


class Writer:
    def __init__(self, root):
        self.root = Path(root)
        self.handles = {}
        self.counts = Counter()
        self.tasks = Counter()
        self.samples = []
        self.sample_counts = Counter()
        self.schema = contract()
        from jsonschema import Draft202012Validator
        self.vision_validator = Draft202012Validator(ANSWER_SCHEMA)
        self.router_validator = Draft202012Validator(TARGET_SCHEMA)
        self.tool_validators = {k:Draft202012Validator(v) for k,v in TOOLS.items()}
        self.contract_text = canonical(ANSWER_SCHEMA)
    def write(self, stream, split, row):
        key = stream,split
        if key not in self.handles:
            path = self.root / stream / (split+'.jsonl')
            path.parent.mkdir(parents=True,exist_ok=True)
            self.handles[key] = path.open('w',encoding='utf-8')
        self.handles[key].write(canonical(row)+'\n')
        self.counts[f'{stream}/{split}'] += 1
    def add(self, split, group, source_id, image_path, objects, proof, rendered, seed, eligible_categories=None):
        from PIL import Image
        with Image.open(self.root/image_path) as image:
            width,height=image.size
        image_sha = digest(self.root/image_path)
        proof = {**proof,'source_image_path':image_path,'source_image_sha256':image_sha,
                 'image_size':[width,height], 'independent_human_review':False,
                 'question_seed':seed,'eligible_categories':sorted(eligible_categories or (*ROOMS,'window','door','front_door'))}
        for i, question in enumerate(make_questions(source_id,objects,proof['coverage'],rendered,seed,eligible_categories)):
            identity=f'{source_id}-q{i:03d}-{question["language"]}'
            target = question['target']
            self.vision_validator.validate(target)
            source = {'id':identity,'group_id':group,'source_id':source_id,'split':split,
                      'language':question['language'],'task':question['task'],'question':question['question'],
                      'images':[image_path],'target':target,'provenance':proof,
                      'label_status':'derived_publisher_annotation','query_region':question['query_region']}
            self.write('qa',split,source)
            vision = {k:v for k,v in source.items() if k not in ('question','query_region')}
            vision['messages']=public_vision_prompt(question['question'],proof,ANSWER_SCHEMA)+[
                {'role':'assistant','content':canonical(target)}]
            self.write('vision',split,vision)
            routing = router_target(question)
            self.router_validator.validate(routing)
            for step in routing['steps']:
                self.tool_validators[step['tool']].validate(step['arguments'])
            router = {k:v for k,v in source.items() if k not in ('images','target','question','query_region')}
            router['target']=routing
            router['prompt']=public_router_prompt(question['question'],proof,question['query_region'],self.schema)
            router['completion']=[{'role':'assistant','content':canonical(routing)}]
            router['available_tools']=list(TOOLS)
            self.write('router',split,router)
            self.tasks[f'{split}/{proof["dataset"]}/{question["task"]}/{question["language"]}'] += 1
            sample_key=proof['dataset'],question['task'],question['language']
            if split=='train' and self.sample_counts[sample_key]<2:
                self.samples.append(source)
                self.sample_counts[sample_key]+=1
    def close(self):
        for stream in self.handles.values():
            stream.close()


def build_resplan(archive, root, writer, exclusions):
    from shapely.errors import GEOSException
    plans=load_resplan(archive)
    split_raw=json.loads(fetch(RESPLAN_BASE+'split.json'))
    owner={int(i):{'train':'train','val':'validation','test':'test'}[key]
           for key in ('train','val','test') for i in split_raw[key]}
    if len(owner)!=sum(len(split_raw[k]) for k in ('train','val','test')):
        raise ValueError('Publisher source IDs overlap splits')
    items,quarantine=[],[]
    for index,plan in enumerate(plans):
        pid=int(plan['id'])
        source_id=f'resplan:{pid}'
        if pid not in owner:
            quarantine.append({'source_id':source_id,'reason':'publisher_augmented_or_unassigned'})
            continue
        if source_id in exclusions['group_ids']:
            quarantine.append({'source_id':source_id,'reason':'evaluation_source_group'})
            continue
        try:
            fingerprint=semantic_fingerprint(plan)
        except (ValueError,TypeError,GEOSException) as exc:
            quarantine.append({'source_id':source_id,'reason':'invalid_geometry','detail':str(exc)})
            continue
        items.append({'source_id':source_id,'split':owner[pid],'index':index,'fingerprint':fingerprint})
    admitted,duplicates=protect_splits(items)
    quarantine.extend(duplicates)
    images_seen={}
    for ordinal,item in enumerate(admitted):
        plan=plans[item['index']]
        split,source_id=item['split'],item['source_id']
        relative=f'images/{split}/resplan-{int(plan["id"]):05d}.png'
        try:
            image,objects,transform=render_resplan(plan)
        except (ValueError,GEOSException) as exc:
            quarantine.append({'source_id':source_id,'reason':'unrenderable_annotation','detail':str(exc)})
            continue
        buffer=io.BytesIO()
        image.save(buffer,format='PNG',optimize=False)
        raw=buffer.getvalue()
        file_sha=digest(raw)
        decoded_sha=benchmark_decoded_hash(image)
        if file_sha in exclusions['source_sha256'] or decoded_fingerprints(image) & exclusions['decoded_sha256']:
            quarantine.append({'source_id':source_id,'reason':'evaluation_image_hash'})
            continue
        if file_sha in images_seen:
            quarantine.append({'source_id':source_id,'reason':'identical_render','kept_source_id':images_seen[file_sha]})
            continue
        images_seen[file_sha]=source_id
        path=Path(root)/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
        spec_path=f'source_annotations/{split}/resplan-{int(plan["id"]):05d}.json'
        dump(Path(root)/spec_path,{'source_id':source_id,'objects':objects,'transform':transform,
            'publisher_geometry_sha256':geometry_identity(plan),
            'coordinates_are_not_assumed_metric':True})
        proof={'dataset':'ResPlan','dataset_revision':RESPLAN_REVISION,'archive_sha256':RESPLAN_ZIP_SHA256,
               'source_url':RESPLAN_BASE+'ResPlan.zip','license':'CC-BY-4.0',
               'source_kind':'rendered_publisher_geometry_with_added_labels_and_semantic_legend','coverage':'rendered_publisher_geometry',
               'annotation_path':spec_path,'annotation_sha256':digest(Path(root)/spec_path),
               'publisher_split':split,'metric_scale_available':False,'stoa_material_used':False}
        writer.add(split,item['group_id'],source_id,relative,objects,proof,True,int(plan['id']))
        if ordinal%500==0:
            print(canonical({'phase':'resplan','processed':ordinal,'admitted':len(admitted)}),flush=True)
    return {'publisher_plans':len(plans),'admitted_before_render':len(admitted),
            'duplicate_filter':'D4 labeled64raster + bucketed >=0.90 semantic foreground agreement',
            'near_duplicate_residual_risk':'Approximate scan, not proof of zero near duplicates',
            'publisher_augmented_never_fitted':True,'quarantine':quarantine}


def load_exclusions(path):
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('schema')!='planproof-qualification-exclusions-v1':
        raise ValueError('Expected public evaluation source-group/hash exclusions')
    return {k:set(data[k]) for k in ('group_ids','source_sha256','decoded_sha256')}


def cad_objects(raw, image_size):
    """Aggregate primitives by semantic/instance identity, never count lines."""
    from svgelements import SVG
    if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():
        raise ValueError('External XML declarations are forbidden')
    root=ET.fromstring(raw)
    for e in root.iter():
        if e.tag.split('}')[-1] in ('script','image','use','foreignObject') or any(k.split('}')[-1]=='href' for k in e.attrib):
            raise ValueError('External or executable SVG content')
    view=[float(v) for v in root.attrib['viewBox'].replace(',',' ').split()]
    if len(view)!=4 or view[0]!=0 or view[1]!=0 or min(view[2:])<=0:
        raise ValueError('Unsupported publisher SVG viewport')
    width,height=view[2:]
    if abs(image_size[0]/image_size[1]-width/height)>.005:
        raise ValueError('PNG and SVG aspect ratios disagree')
    parsed=SVG.parse(io.StringIO(raw.decode('utf-8-sig')), reify=True, width=width, height=height)
    grouped={}
    for element in parsed.elements():
        values=element.values
        semantic=values.get('semantic-id',values.get('semanticId'))
        if semantic is None:
            continue
        raw_class=int(semantic)
        if raw_class in (-1,0):
            continue
        if raw_class not in CAD_V2_TO_V1:
            raise ValueError('Unknown publisher semantic ID')
        cls=CAD_V2_TO_V1[raw_class]
        if cls>30:
            continue  # stuff is not a countable instance
        instance=int(values.get('instance-id',values.get('instanceId',-1)))
        if instance<0:
            raise ValueError('Countable semantic primitive has no instance identity')
        bounds=element.bbox()
        if bounds is None:
            raise ValueError('Annotated primitive has no analytic bounds')
        bounds=[float(v) for v in bounds]
        if not all(math.isfinite(v) for v in bounds):
            raise ValueError('Nonfinite annotation bounds')
        stroke=float(getattr(element,'stroke_width',0) or 0)/2
        bounds=[max(0,bounds[0]-stroke),max(0,bounds[1]-stroke),min(width,bounds[2]+stroke),min(height,bounds[3]+stroke)]
        if bounds[0]>=bounds[2] or bounds[1]>=bounds[3]:
            continue  # publisher geometry entirely outside the source viewport
        key=cls,instance
        if key not in grouped:
            grouped[key]=bounds
        else:
            old=grouped[key]
            grouped[key]=[min(old[0],bounds[0]),min(old[1],bounds[1]),max(old[2],bounds[2]),max(old[3],bounds[3])]
    if not grouped:
        raise ValueError('No visible annotated countable instances')
    objects=[{'category':CAD_CLASSES[cls],'bbox':norm_box(bounds,width,height),
              'id':f'{cls}:{instance}','semantic_id':cls,'instance_id':instance}
             for (cls,instance),bounds in sorted(grouped.items())]
    return objects,{'viewBox':view,'image_size':list(image_size),'analytic_svg_bounds':True,
                    'clipped_to_source_viewport':True,'stroke_included':True,
                    'semantic_mapping':'authors_FloorPlanCAD_v2_to_v1_RemapDict'}


def build_cad(archive, root, writer, exclusions):
    from PIL import Image
    if digest(Path(archive))!=CAD_ARCHIVE_SHA256:
        raise ValueError('Official training archive changed')
    scratch=Path('/tmp/planproof-real-cad-source')
    if scratch.exists():
        raise ValueError('Fresh CAD staging directory required')
    scratch.mkdir()
    with tarfile.open(archive,'r|xz') as source:
        for member in source:
            path=PurePosixPath(member.name)
            # COCO visualization PNGs contain reference overlays, never inputs.
            if member.isfile() and len(path.parts)==1 and re.fullmatch(r'[0-9]+-[0-9]+\.(svg|png)',path.name):
                (scratch/path.name).write_bytes(source.extractfile(member).read())
    quarantine=[]
    decoded_seen=set()
    projects=Counter()
    for ordinal,svg in enumerate(sorted(scratch.glob('*.svg'))):
        stem=svg.stem
        source_id='floorplancad:'+stem
        project=stem.split('-')[0]
        bucket=int(digest(project)[:8],16)%10
        split='test' if bucket==0 else 'validation' if bucket==1 else 'train'
        group='floorplancad-project:'+project
        if source_id in exclusions['group_ids'] or group in exclusions['group_ids']:
            quarantine.append({'source_id':source_id,'reason':'evaluation_source_group'})
            continue
        try:
            with Image.open(scratch/(stem+'.png')) as image:
                image=image.convert('RGB')
                if decoded_fingerprints(image) & exclusions['decoded_sha256']:
                    raise ValueError('Original CAD image matches excluded evaluation pixels')
                objects,transform=cad_objects(svg.read_bytes(),image.size)
                image.thumbnail((960,960))
                decoded=benchmark_decoded_hash(image)
                if decoded in decoded_seen or decoded_fingerprints(image) & exclusions['decoded_sha256']:
                    raise ValueError('Duplicate or evaluation source image')
                buf=io.BytesIO()
                image.save(buf,format='PNG',optimize=False)
                raw=buf.getvalue()
            if digest(raw) in exclusions['source_sha256'] or digest(scratch/(stem+'.png')) in exclusions['source_sha256']:
                raise ValueError('Evaluation source file hash')
        except (ValueError,KeyError,FileNotFoundError,ET.ParseError) as exc:
            quarantine.append({'source_id':source_id,'reason':'CAD_admission','detail':str(exc)})
            continue
        decoded_seen.add(decoded)
        image_path=f'images/{split}/floorplancad-{stem}.png'
        destination=Path(root)/image_path
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(raw)
        annotation_path=f'source_annotations/{split}/floorplancad-{stem}.json'
        dump(Path(root)/annotation_path,{'source_id':source_id,'objects':objects,'transform':transform,
            'source_svg_sha256':digest(svg),'source_png_sha256':digest(scratch/(stem+'.png')),
            'publisher_archive':'train-00.tar.xz','taxonomy_source':CAD_TAXONOMY_URL})
        proof={'dataset':'FloorPlanCAD','dataset_revision':'official-train-00-'+CAD_ARCHIVE_SHA256[:16],
               'archive_sha256':CAD_ARCHIVE_SHA256,'source_url':CAD_URL,'license':'CC-BY-NC-4.0 annotations; underlying drawing rights separately retained',
               'source_kind':'publisher_CAD_raster','coverage':'publisher_annotations','annotation_path':annotation_path,
               'annotation_sha256':digest(Path(root)/annotation_path),'publisher_split':'train',
               'derived_split':split,'project_id':project,'metric_scale_available':False,'stoa_material_used':False}
        writer.add(split,group,source_id,image_path,objects,proof,False,ordinal,set(CAD_CLASSES[k] for k in range(1,31)))
        projects[split]+=1
        if ordinal%200==0:
            print(canonical({'phase':'FloorPlanCAD','processed':ordinal,'admitted':sum(projects.values())}),flush=True)
    return {'official_archive':'train-00.tar.xz','publisher_split':'train','admitted_by_split':dict(projects),
            'split_policy':'hash original project prefix into internal80/10/10; official test archive never fitted',
            'source_svg_candidates':len(list(scratch.glob('*.svg'))),'quarantine':quarantine}


def deduplicate_router(root, counts):
    """Do not inflate planner data with thousands of identical text programs."""
    seen={}
    audit={}
    for split in SPLITS:
        path=Path(root)/'router'/f'{split}.jsonl'
        tmp=path.with_suffix('.deduplicated')
        kept=removed=0
        with path.open(encoding='utf-8') as source,tmp.open('w',encoding='utf-8') as dest:
            for line in source:
                row=json.loads(line)
                key=digest(row['prompt'])
                target=digest(row['target'])
                if key in seen:
                    if seen[key]!=target:
                        raise ValueError('Same routing input has conflicting targets')
                    removed+=1
                    continue
                seen[key]=target
                dest.write(line)
                kept+=1
        tmp.replace(path)
        counts[f'router/{split}']=kept
        audit[split]={'kept_unique_prompts':kept,'removed_repeated_prompts':removed}
    return audit


def validate(root):
    """Whole-corpus admission without any model, tokenizer or hosted API."""
    from jsonschema import Draft202012Validator
    from PIL import Image
    root=Path(root)
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('schema')!=VERSION:
        raise ValueError('Wrong external-data protocol')
    splits=(manifest['shard_split'],) if manifest.get('shard_split') in SPLITS else SPLITS
    for name,sha in manifest['files'].items():
        if digest(safe_relative(root,name))!=sha:
            raise ValueError('Dataset file was changed: '+name)
    owners,decoded_owners,source_owners,ids={},{},{},set()
    oracle_cache={}
    totals=Counter()
    target_validator=Draft202012Validator(ANSWER_SCHEMA)
    for split in splits:
        with (root/'qa'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['split']!=split or row['id'] in ids:
                    raise ValueError('Duplicate identity or split mismatch')
                ids.add(row['id'])
                target_validator.validate(row['target'])
                for mapping,key in ((owners,row['group_id']),(source_owners,row['source_id'])):
                    if mapping.get(key,split)!=split:
                        raise ValueError('Source or duplicate cluster crosses splits')
                    mapping[key]=split
                if row['label_status']!='derived_publisher_annotation' or row['provenance']['stoa_material_used']:
                    raise ValueError('Wrong provenance status')
                proof=row['provenance']
                if proof['dataset'] not in ('ResPlan','FloorPlanCAD'):
                    raise ValueError('Unadmitted external dataset')
                expected_archive=RESPLAN_ZIP_SHA256 if proof['dataset']=='ResPlan' else CAD_ARCHIVE_SHA256
                if proof['archive_sha256']!=expected_archive:
                    raise ValueError('Dataset release identity mismatch')
                annotation=proof['annotation_path']
                if annotation not in manifest['files'] or manifest['files'][annotation]!=proof['annotation_sha256']:
                    raise ValueError('Annotation binding failed')
                if row['source_id'] not in oracle_cache:
                    source_annotation=json.loads(safe_relative(root,annotation).read_text())
                    oracle_cache[row['source_id']]=list(make_questions(row['source_id'],source_annotation['objects'],
                        proof['coverage'],proof['dataset']=='ResPlan',proof['question_seed'],proof['eligible_categories']))
                question_index=int(re.search(r'-q([0-9]+)-(?:en|de)$',row['id']).group(1))
                expected=oracle_cache[row['source_id']][question_index]
                if any(row[field]!=expected[field] for field in ('task','question','target','query_region','language')):
                    raise ValueError('Question or answer differs from recomputed source annotations')
                image_path=row['images'][0]
                if image_path not in manifest['files'] or row['provenance']['source_image_sha256']!=manifest['files'][image_path]:
                    raise ValueError('Image binding failed')
                if image_path not in decoded_owners:
                    with Image.open(safe_relative(root,image_path)) as image:
                        image.load()
                        decoded_owners[image_path]=(benchmark_decoded_hash(image),split,image.size)
                image_sha,_,size=decoded_owners[image_path]
                if size!=tuple(row['provenance']['image_size']):
                    raise ValueError('Image dimension mismatch')
                owner_key='decoded:'+image_sha
                if owners.get(owner_key,split)!=split:
                    raise ValueError('Decoded image crosses splits')
                owners[owner_key]=split
                for obj in row['target']['objects']:
                    box=obj['bbox']
                    if not 0<=box[0]<box[2]<=1000 or not 0<=box[1]<box[3]<=1000:
                        raise ValueError('Invalid normalized target box')
                totals[f'qa/{split}']+=1
    # Require one-to-one, byte-exact targets in both training projections.
    routing_prompts=set()
    for split in splits:
        qa={row['id']:row for row in map(json.loads,(root/'qa'/f'{split}.jsonl').open(encoding='utf-8'))}
        for task in ('vision','router'):
            seen=set()
            with (root/task/f'{split}.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    row=json.loads(line)
                    if row['id'] not in qa or row['id'] in seen or row['split']!=split:
                        raise ValueError('Projection lost its canonical question binding')
                    seen.add(row['id'])
                    source=qa[row['id']]
                    if row['provenance']!=source['provenance']:
                        raise ValueError('Projection changed source provenance')
                    if task=='vision':
                        if row['target']!=source['target'] or json.loads(row['messages'][-1]['content'])!=row['target']:
                            raise ValueError('Vision assistant gold mismatch')
                        if row['images']!=source['images'] or row['messages'][:-1]!=public_vision_prompt(
                                source['question'],source['provenance'],ANSWER_SCHEMA):
                            raise ValueError('Vision source image or public prompt mismatch')
                        user=row['messages'][-2]['content']
                        if sum(p.get('type')=='image' for p in user)!=len(row['images']):
                            raise ValueError('Image placeholder count mismatch')
                    else:
                        if row['prompt']!=public_router_prompt(source['question'],source['provenance'],source['query_region'],contract()):
                            raise ValueError('Router public prompt mismatch')
                        prompt_key=digest(row['prompt'])
                        if prompt_key in routing_prompts:
                            raise ValueError('Repeated routing prompt across prepared splits')
                        routing_prompts.add(prompt_key)
                        expected=router_target({'task':source['task'],'target':source['target'],'query_region':source['query_region']})
                        if row['target']!=expected or json.loads(row['completion'][0]['content'])!=expected:
                            raise ValueError('Router assistant program mismatch')
                    totals[f'{task}/{split}']+=1
            if task=='vision' and seen!=set(qa):
                raise ValueError('Projection omitted canonical questions')
    return {'status':'passed','manifest_sha256':digest(root/'manifest.json'),'counts':dict(totals),'distinct_questions':len(ids),
            'distinct_source_plans':len(source_owners),'images_checked':len(decoded_owners),
            'all_manifest_hashes_verified':True,'all_answers_recomputed_from_annotations':True,
            'source_group_and_decoded_split_overlap':0,
            'near_duplicate_zero_claim':False,'models_loaded':False,'training_performed':False,'qualified':False}


def write_preview(root, samples, counts):
    import base64
    import html
    root=Path(root)
    selected={}
    for row in samples:
        key=row['provenance']['dataset'],row['images'][0]
        selected.setdefault(key,[]).append(row)
    cards=[]
    per_source=Counter()
    for (dataset,image),rows in selected.items():
        if per_source[dataset]>=3:
            continue
        per_source[dataset]+=1
        encoded=base64.b64encode((root/image).read_bytes()).decode()
        entries=''.join('<details><summary>'+html.escape(row['question'])+'</summary><pre>'+html.escape(json.dumps(row['target'],indent=2,ensure_ascii=False))+'</pre></details>' for row in rows)
        cards.append('<article><h2>'+html.escape(dataset+' / '+rows[0]['source_id'])+'</h2><p>'+html.escape(rows[0]['provenance']['source_kind'])+'</p><img alt="Training source image" src="data:image/png;base64,'+encoded+'">'+entries+'</article>')
    text='<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'"><title>PlanProof external training questions</title><style>body{font:16px system-ui;background:#f4f5f7;color:#182230;max-width:1200px;margin:30px auto;padding:20px}article{background:white;border-radius:14px;padding:20px;margin:24px 0}img{max-width:100%;max-height:650px}pre{white-space:pre-wrap;font-size:13px}details{margin:12px 0}table{border-collapse:collapse}td,th{padding:8px 20px;border:1px solid #bbb}</style><h1>PlanProof external training questions</h1><p>Actual prepared data, not model predictions. ResPlan images are our renders of real publisher geometry with added room labels and a visible semantic-color legend. They teach reading rendered annotations, not recognition from original unlabelled scans. FloorPlanCAD images are publisher training rasters. Targets derive from publisher annotations and have not received independent human review. No qualification or accuracy claim.</p><p>Question counts refer to QA records; vision and router exports are projections, not additional independent questions. Repeated router prompts are removed.</p><table><tr><th>Stream/split</th><th>Rows</th></tr>'+''.join('<tr><td>'+html.escape(k)+'</td><td>'+str(v)+'</td></tr>' for k,v in sorted(counts.items()))+'</table>'+''.join(cards)+'</html>'
    (root/'preview.html').write_text(text,encoding='utf-8')


def package_shards(root):
    root=Path(root)
    manifest=json.loads((root/'manifest.json').read_text())
    result={}
    for split in SPLITS:
        files={name:sha for name,sha in manifest['files'].items()
               if name.startswith(('licenses/','images/'+split+'/','source_annotations/'+split+'/'))
               or name in ('contracts.json',f'qa/{split}.jsonl',f'vision/{split}.jsonl',f'router/{split}.jsonl')}
        shard={**manifest,'files':files,'shard_split':split,
               'counts':{k:v for k,v in manifest['counts'].items() if k.endswith('/'+split)},
               'other_split_images_or_answers_included':False}
        raw=(canonical(shard)+'\n').encode()
        path=root.parent/f'planproof-external-{split}.tar.gz'
        with tarfile.open(path,'w:gz',compresslevel=3) as archive:
            for name in files:
                archive.add(root/name,arcname=name,recursive=False)
            info=tarfile.TarInfo('manifest.json')
            info.size=len(raw)
            info.mtime=0
            archive.addfile(info,io.BytesIO(raw))
        result[split]={'path':path.name,'sha256':digest(path),'bytes':path.stat().st_size,
                       'files':len(files)+1,'manifest_sha256':digest(raw)}
    dump(root.parent/'package-receipt.json',result)
    return result


def build(args):
    out=Path(args.out).resolve()
    if not Path('/kaggle/working').is_dir() or Path('/kaggle/working') not in out.parents:
        raise ValueError('Build must run on the private remote CPU worker')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Refusing to overwrite a prepared dataset')
    out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    writer=Writer(out)
    exclusions=load_exclusions(args.exclusions)
    dump(out/'contracts.json',writer.schema)
    for name in ('LICENSE','README.md','TAKEDOWN.md','split.json'):
        (out/'licenses').mkdir(exist_ok=True)
        (out/'licenses'/('ResPlan-'+name)).write_bytes(fetch(RESPLAN_BASE+name))
    try:
        resplan=build_resplan(args.resplan_archive,out,writer,exclusions)
        cad=build_cad(args.cad_archive,out,writer,exclusions) if args.cad_archive else {'status':'not_requested'}
        if args.cad_archive and sum(cad['admitted_by_split'].values())<1000:
            raise ValueError('Too few official CAD drawings admitted; investigate parser/quarantine before publishing')
    finally:
        writer.close()
    routing_dedup=deduplicate_router(out,writer.counts)
    (out/'licenses'/'FloorPlanCAD-site.html').write_bytes(fetch('https://floorplancad.github.io/'))
    (out/'licenses'/'FloorPlanCAD-taxonomy.py.txt').write_bytes(fetch(CAD_TAXONOMY_URL))
    dump(out/'quarantine.json',{'resplan':resplan,'FloorPlanCAD':cad,'CubiCasa5K':{'status':'excluded_entire_source_family_pending_Stoa_overlap'},
         'FloorPlanCAD_test_mirror':{'status':'not_fitted','reason':'mirror card explicitly labels official test split'}})
    dump(out/'preview.json',writer.samples)
    dump(out/'statistics.json',{'counts':dict(writer.counts),'tasks':dict(writer.tasks),'router_prompt_deduplication':routing_dedup,
        'unique_questions_are_qa_rows':'vision and router are projections of the same questions, never add their counts',
        'paid_spend_eur':0,'gpu_requested':False,'llm_generated_labels':False,'independent_human_review':False})
    write_preview(out,writer.samples,writer.counts)
    files={p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}
    manifest={'schema':VERSION,'generator_sha256':digest(Path(__file__)),'files':files,
              'counts':dict(writer.counts),'qualification':False,'status':'prepared_requires_bound_validation_receipt',
              'source_revisions':{'ResPlan':RESPLAN_REVISION},'exclusion_sha256':digest(Path(args.exclusions)),
              'split_policy':'Preserve publisher source IDs; remove duplicate clusters with test>validation>train precedence; exclude augmented/unassigned.',
              'sources':{'ResPlan':'rendered real publisher geometry, not original drawings','FloorPlanCAD':'official train00 CAD raster; no COCO gold overlays'},
              'legacy_owned_training_admission_unchanged':True,'seconds':time.monotonic()-started}
    dump(out/'manifest.json',manifest)
    validation=validate(out)
    if validation['distinct_questions']<args.min_questions or validation['distinct_source_plans']<args.min_plans:
        raise ValueError('Prepared data is below the declared substantial-size admission minimum')
    dump(out/'validation-receipt.json',validation)
    if args.package:
        package_shards(out)
    print(canonical(validation),flush=True)


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('build')
    prepare.add_argument('--resplan-archive',required=True)
    prepare.add_argument('--cad-archive')
    prepare.add_argument('--exclusions',required=True)
    prepare.add_argument('--out',required=True)
    prepare.add_argument('--min-questions',type=int,default=180000)
    prepare.add_argument('--min-plans',type=int,default=12000)
    prepare.add_argument('--package',action='store_true')
    admit=commands.add_parser('validate')
    admit.add_argument('--root',required=True)
    args=parser.parse_args()
    if args.command=='build':
        build(args)
    else:
        print(canonical(validate(args.root)))


if __name__=='__main__':
    main()
