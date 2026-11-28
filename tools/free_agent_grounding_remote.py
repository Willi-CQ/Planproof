"""Private CPU preparation and closed evaluation for the v2 crop experiment.

Public inference packets contain no held-out targets or source annotations.
The original accepted corpus is opened only by CPU preparation/scoring workers.
"""
from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

from tools import free_agent_environment as env
from tools import free_agent_external as data
from tools import free_agent_grounding as g
from tools import free_agent_real_data as corpus
from tools.free_agent_real_data_audit import visible_rgb
from tools.free_agent_external_remote import mounted

SEED = 'grounding-v2-frozen-20261118'
# Frozen before inference: recognition must improve in at least two paired
# cases, overall classification accuracy must rise, free-grounding precision
# and recall must not fall, CAD must not regress, no new wrong numeric answer.
GATE = {'minimum_classification_net_gain': 2, 'minimum_free_grounding_tp_gain': 1,
        'precision_must_not_fall': True, 'recall_must_not_fall': True,
        'cad_classification_must_not_fall': True, 'new_wrong_numeric_forbidden': True,
        'all_cases_and_views_required': True, 'human_qualification': False}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rank(value):
    return g.sha({'seed': SEED, 'id': value})


def select_packet(rows, excluded, phase):
    """Group-disjoint stratified selection before outputs, never model-driven."""
    selected, used = [], set(excluded)
    for source in data.SOURCES:
        cells = [('classify', lang, None) for lang in ('en', 'de')
                 for _ in range(2 if phase == 'A' else 1)]
        cells += [('locate', lang, None) for lang in ('en', 'de')]
        if phase == 'A':
            positive_language, zero_language = ('en', 'de') if source == 'FloorPlanCAD' else ('de', 'en')
            cells += [('count', positive_language, 'positive'), ('count', zero_language, 'zero')]
        for task, language, polarity in cells:
            options = []
            for row in rows:
                if (row['provenance']['dataset'] != source or row['group_id'] in used
                        or row['task'] != task or row['language'] != language):
                    continue
                if task == 'count' and (row['query_region'] is not None
                        or (row['target']['value'] == 0) != (polarity == 'zero')):
                    continue
                try:
                    g.parse_request(context_for(row, row['provenance']['source_image_sha256'], row['provenance']['image_size']))
                except ValueError:
                    continue
                options.append(row)
            if not options:
                raise ValueError(f'No uninspected group for {source}/{task}/{language}/{polarity}')
            chosen = min(options, key=lambda r: rank(r['id']))
            selected.append(chosen)
            used.add(chosen['group_id'])
    if len(selected) != (16 if phase == 'A' else 8):
        raise ValueError('Frozen packet size changed')
    return selected


def context_for(row, image_hash, size):
    proof = row['provenance']
    return g.public_context(row['question'], row['query_region'], source_id=row['source_id'],
                            source_image_sha256=image_hash, image_size=size,
                            source_kind=proof['source_kind'], coverage=proof['coverage'])


def unpack(split):
    package = mounted('real-data-preparation')
    independent = mounted('final-data-audit/receipt.json')
    if env.digest(package / 'dataset/manifest.json') != data.CORPUS_MANIFEST or env.digest(package / 'package-receipt.json') != data.PACKAGE_RECEIPT:
        raise ValueError('Accepted corpus identity changed')
    if env.digest(independent) != data.INDEPENDENT_RECEIPT or read(independent)['status'] != 'passed':
        raise ValueError('Independent source audit differs')
    destination = Path('/tmp') / ('grounding-verified-' + split)
    data.unpack_verified(package / read(package / 'package-receipt.json')[split]['path'],
                         read(package / 'package-receipt.json')[split], split, destination)
    return destination


def source_bytes(row, root, originals):
    proof = row['provenance']
    if row['source_id'].startswith('floorplancad:'):
        path = originals / (row['source_id'].split(':')[1] + '.png')
        expected = read(env.safe_file(root, proof['annotation_path']))['source_png_sha256']
    else:
        path = env.safe_file(root, row['images'][0])
        expected = proof['source_image_sha256']
    if env.digest(path) != expected:
        raise ValueError('Original source hash mismatch')
    return path.read_bytes()


def extract_originals(ids):
    archive = mounted('real-data-stage/train-00.tar.xz')
    if env.digest(archive) != corpus.CAD_ARCHIVE_SHA256:
        raise ValueError('Official original raster archive changed')
    destination = Path('/tmp/grounding-native-cad')
    destination.mkdir(exist_ok=False)
    wanted = {identity.split(':')[1] + '.png' for identity in ids if identity.startswith('floorplancad:')}
    with tarfile.open(archive, 'r|xz') as stream:
        for member in stream:
            name = PurePosixPath(member.name)
            if member.isfile() and len(name.parts) == 1 and name.name in wanted:
                (destination / name.name).write_bytes(stream.extractfile(member).read())
    if {p.name for p in destination.iterdir()} != wanted:
        raise ValueError('An original input raster is missing; overlays are never a substitute')
    return destination


def write_views(row, source, destination):
    from PIL import Image
    with Image.open(io.BytesIO(source)) as image:
        context = context_for(row, g.sha(source), list(image.size))
    # Global router contract is identical across both image-policy arms.
    prompt = corpus.public_router_prompt(row['question'], row['provenance'], row['query_region'], corpus.contract())
    entry = {key: row[key] for key in ('id', 'group_id', 'source_id', 'split', 'task', 'language')}
    original_path = 'sources/' + rank(row['id'])[:32] + '.png'
    (destination / original_path).parent.mkdir(parents=True, exist_ok=True)
    (destination / original_path).write_bytes(source)
    entry.update(dataset=row['provenance']['dataset'], context=context, router_prompt=prompt, arms={}, source=original_path)
    for arm in ('full', 'crop'):
        views = []
        for index, region in enumerate(g.choose_views(context, arm)):
            encoded, view = g.execute_crop(source, context, region, f'{row["id"]}-{arm}-{index}')
            relative = 'images/' + rank(view['view_id'])[:32] + '.png'
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encoded)
            task = 'locate' if row['task'] == 'count' else row['task']
            views.append({'image': relative, 'view': view, 'messages': g.vision_prompt(context, view, task=task)})
        entry['arms'][arm] = views
    return entry


def contained(inner, outer, epsilon=0.01):
    return inner[0] >= outer[0]-epsilon and inner[1] >= outer[1]-epsilon and inner[2] <= outer[2]+epsilon and inner[3] <= outer[3]+epsilon


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def training_bank(plans, root, originals, out):
    """Training-only annotated crop choices; these are never evaluation policy."""
    from PIL import Image
    examples, seen, audit = [], set(), []
    audit_counts = Counter()
    for row in plans:
        raw = source_bytes(row, root, originals)
        with Image.open(io.BytesIO(raw)) as image:
            size = list(image.size)
        annotation = read(env.safe_file(root, row['provenance']['annotation_path']))
        objects = sorted(annotation['objects'], key=lambda o: rank(o['bbox']))
        valid = [obj for obj in objects if obj['category'] in g.CATEGORIES]
        context = context_for(row, g.sha(raw), size)
        cells = []
        for obj in valid[:6]:
            for margin in (0.35, 1.0):
                cells.append((g.context_region(obj['bbox'], size, margin=margin), obj))
        # Include deterministic tile inventories, plus explicit absent-class
        # supervision. No clipped requested-class object is taught as absent.
        cells += [(bounds, None) for bounds in ([0, 0, 550, 1000], [450, 0, 1000, 1000], [0, 0, 1000, 1000])]
        for bounds, query in cells:
            key = (row['source_id'], tuple(g.pixel_bounds(bounds, size)))
            if key in seen:
                continue
            seen.add(key)
            identity = 'bank-' + rank(key)[:24]
            encoded, view = g.execute_crop(raw, context, bounds, identity)
            view['annotations_used_for_crop_selection'] = True
            path = 'bank/images/' + identity + '.png'
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            (out / path).write_bytes(encoded)
            language = ('en', 'de')[int(rank(identity)[0], 16) % 2]
            # Classifier target bbox is queried publicly; label remains unknown.
            candidates = []
            if query is not None:
                query_box = g.map_box(query['bbox'], view, inverse=True)
                question = ('Identify the annotated object whose bounding box is ' if language == 'en'
                            else 'Bestimme die Klasse des annotierten Objekts mit Rahmen ') + corpus.canonical(query_box) + '.'
                target = corpus.answer('classify', query['category'], query['category'], context['coverage'],
                                       [{'category': query['category'], 'bbox': query_box}])
                candidates.append((question, query_box, target, 'na'))
            categories = sorted({obj['category'] for obj in valid})
            positives = [c for c in categories if any(contained(o['bbox'], view['source_bbox']) for o in valid if o['category'] == c)]
            absent = [c for c in (corpus.ROOMS if row['provenance']['dataset'] == 'ResPlan' else tuple(corpus.CAD_CLASSES[i] for i in range(1, 31)))
                      if not any(intersects(o['bbox'], view['source_bbox']) for o in valid if o['category'] == c)]
            for c in positives[:1] + absent[:1]:
                same = [o for o in valid if o['category'] == c and intersects(o['bbox'], view['source_bbox'])]
                if any(not contained(o['bbox'], view['source_bbox']) for o in same):
                    continue
                boxes = [{'category': c, 'bbox': g.map_box(o['bbox'], view, inverse=True, clip=True)} for o in same]
                if len(boxes) > 12:
                    continue
                question = ('Locate every annotated ' + c.replace('_', ' ') + ' instance. Return all bounding boxes.'
                            if language == 'en' else 'Lokalisiere alle annotierten Instanzen der Klasse ' + corpus.DE.get(c, c) + ' und gib alle Rahmen zurück.')
                candidates.append((question, None, corpus.answer('locate', c, c, context['coverage'], boxes), 'positive' if boxes else 'zero'))
            for index, (question, region, target, polarity) in enumerate(candidates):
                ctx = g.public_context(question, region, source_id=identity, source_image_sha256=view['raster_sha256'],
                                       image_size=view['image_size'], source_kind=context['source_kind'], coverage=context['coverage'])
                local_view = {**view, 'source_bbox': [0, 0, 1000, 1000], 'image_size': view['image_size']}
                messages = g.vision_prompt(ctx, local_view) + [{'role': 'assistant', 'content': corpus.canonical(target)}]
                examples.append({'id': identity + '-' + str(index), 'group_id': row['group_id'], 'source_id': row['source_id'],
                                 'split': 'train', 'task': target['kind'], 'language': language,
                                 'images': [path], 'messages': messages, 'target': target,
                                 'polarity': polarity, 'dataset': row['provenance']['dataset'],
                                 'view': view, 'label_status': 'derived_publisher_annotation',
                                 'qualified': False})
            if audit_counts[row['provenance']['dataset']] < 15 and row['source_id'] not in {a['source_id'] for a in audit}:
                # Automated round trips are separate from pending human review.
                errors = []
                for obj in valid:
                    if contained(obj['bbox'], view['source_bbox']):
                        restored = g.map_box(g.map_box(obj['bbox'], view, inverse=True), view)
                        errors.append(max(abs(x-y) for x, y in zip(restored, obj['bbox'])))
                audit.append({'source_id': row['source_id'], 'dataset': row['provenance']['dataset'],
                              'group_id': row['group_id'], 'source_image_sha256': g.sha(raw), 'source_size': size,
                              'annotation_sha256': row['provenance']['annotation_sha256'],
                              'maximum_roundtrip_error': max(errors, default=0),
                              'human_reviewed': False, 'overlay': reviewer_overlay(raw, valid, view, out, row['source_id'])})
                audit_counts[row['provenance']['dataset']] += 1
    if len(seen) < 1000 or len(seen) > 3000 or dict(audit_counts) != dict.fromkeys(data.SOURCES, 15):
        raise ValueError(f'Crop/audit size gate failed: {len(seen)}views/{dict(audit_counts)}')
    cohort = []
    for source in data.SOURCES:
        for task, polarity in (('classify', 'na'), ('locate', 'positive'), ('locate', 'zero')):
            for language in ('en', 'de'):
                count = 64 if task == 'classify' else 32
                options = sorted((r for r in examples if r['dataset'] == source and r['task'] == task
                                  and r['polarity'] == polarity and r['language'] == language), key=lambda r: rank(r['id']))
                if len(options) < count:
                    raise ValueError('Insufficient declared crop curriculum stratum')
                cohort.extend(options[:count])
    if len(cohort) != 512:
        raise ValueError('512-example cohort size differs')
    data.write_rows(out / 'bank/all.jsonl', examples)
    data.write_rows(out / 'bank/cohort-512.jsonl', cohort)
    env.dump(out / 'review/registration.json', audit)
    return {'distinct_views': len(seen), 'examples': len(examples), 'cohort': len(cohort),
            'cohort_cells': dict(Counter('/'.join((r['dataset'], r['task'], r['language'], r['polarity'])) for r in cohort)),
            'plans': len(plans), 'registration_plans': len(audit),
            'maximum_roundtrip_error': max(a['maximum_roundtrip_error'] for a in audit),
            'human_reviewed': False}


def reviewer_overlay(raw, objects, view, out, identity):
    from PIL import Image, ImageDraw
    with Image.open(io.BytesIO(raw)) as image:
        image = visible_rgb(image)
        image.thumbnail((1000, 1000))
        draw = ImageDraw.Draw(image)
        for obj in objects:
            draw.rectangle(g.pixel_bounds(obj['bbox'], image.size), outline='#e00028', width=1)
        draw.rectangle(g.pixel_bounds(view['source_bbox'], image.size), outline='#00a050', width=3)
        path = 'review/' + rank(identity)[:20] + '.png'
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        image.save(out / path)
    return path


def prepare(out):
    env.remote_guard()
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    receipt = {'protocol': g.PROTOCOL, 'status': 'preparing', 'paid_spend_eur': 0, 'qualified': False}
    try:
        roots = {split: unpack(split) for split in ('train', 'validation')}
        old = mounted('external-pilot-admission')
        excluded = {r['group_id'] for task in data.TASKS for r in read(old / task / 'public-validation.json')['inputs']}
        validation = list(data.read_rows(roots['validation'] / 'qa/validation.jsonl'))
        packet_a = select_packet(validation, excluded, 'A')
        packet_b = select_packet(validation, excluded | {r['group_id'] for r in packet_a}, 'B')
        by_source = {}
        for row in data.read_rows(roots['train'] / 'qa/train.jsonl'):
            by_source.setdefault(row['source_id'], row)
        plans = []
        for source in data.SOURCES:
            options = sorted((r for r in by_source.values() if r['provenance']['dataset'] == source), key=lambda r: rank(r['source_id']))
            plans.extend(options[:80])
        groups = {r['group_id'] for r in plans}
        if groups & ({r['group_id'] for r in packet_a+packet_b} | excluded):
            raise ValueError('Source group leakage')
        originals = extract_originals({r['source_id'] for r in plans+packet_a+packet_b})
        for phase, rows in (('A', packet_a), ('B', packet_b)):
            public = out / ('packet-' + phase)
            inputs = [write_views(r, source_bytes(r, roots['validation'], originals), public) for r in rows]
            env.dump(public / 'inputs.json', {'protocol': g.PROTOCOL, 'phase': phase, 'inputs': inputs,
                                            'selection_seed': SEED, 'selection_uses_predictions': False,
                                            'stratification_uses_labels': True, 'heldout_gold_included': False})
        receipt['bank'] = training_bank(plans, roots['train'], originals, out)
        for notice in (roots['train'] / 'licenses').rglob('*'):
            if notice.is_file():
                path = out / 'licenses' / notice.relative_to(roots['train'] / 'licenses')
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(notice, path)
        env.dump(out / 'progress-gate.json', GATE)
        env.dump(out / 'source-groups.json', {'excluded_old': sorted(excluded), 'training': sorted(groups),
                                            'A': sorted(r['group_id'] for r in packet_a),
                                            'B': sorted(r['group_id'] for r in packet_b)})
        # All held-out targets remain only in the original, separately mounted
        # CPU corpus. Review overlays cover training plans exclusively.
        receipt.update(status='prepared_cpu_only', packet_sizes={'A': len(packet_a), 'B': len(packet_b)},
                       corpus_manifest_sha256=data.CORPUS_MANIFEST, independent_audit_sha256=data.INDEPENDENT_RECEIPT,
                       heldout_gold_included=False, internal_test_used=False,
                       files={p.relative_to(out).as_posix(): env.digest(p) for p in out.rglob('*') if p.is_file()})
    except BaseException as exc:
        import traceback
        receipt.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt['seconds'] = time.monotonic()-start
        env.dump(out / 'receipt.json', receipt)
    return receipt
