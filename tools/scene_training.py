"""Research-only CubiCasa detector experiments; original annotations never changed.

Run in an isolated training container. No app credentials or production mounts.
Each experiment is killed after its recorded wall-clock limit, including setup.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

GENERAL = ['window', 'door', 'toilet', 'sink', 'shower', 'bathtub', 'sauna', 'kitchen', 'bedroom', 'wc_room', 'bathroom', 'balcony', 'floor']
SYMBOLS = ['window', 'door', 'toilet', 'sink', 'shower', 'bathtub', 'doorway']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def classify(tokens):
    if 'Window' in tokens:
        return 'window'
    if 'Door' in tokens:
        return 'doorway' if tokens & {'Opening', 'Empty'} else 'door'
    if 'FixedFurniture' in tokens:
        for label, classes in [('toilet', {'Toilet'}), ('sink', {'Sink', 'DoubleSink'}), ('shower', {'Shower'}), ('bathtub', {'Bathtub'})]:
            if tokens & classes:
                return label
    if 'Space' in tokens:
        for label, classes in [('sauna', {'Sauna'}), ('kitchen', {'Kitchen'}), ('bedroom', {'Bedroom'}), ('wc_room', {'Toilet'}), ('bathroom', {'Bath'}), ('balcony', {'Outdoor'})]:
            if tokens & classes:
                return label
    # Floor has no reliable direct instance annotation in this adapter. Keep
    # the requested output taxonomy, but explicitly report unsupported classes.
    return None


def identity():
    return (1., 0., 0., 1., 0., 0.)


def multiply(a, b):
    aa, ab, ac, ad, ae, af = a
    ba, bb, bc, bd, be, bf = b
    return (aa*ba+ac*bb, ab*ba+ad*bb, aa*bc+ac*bd, ab*bc+ad*bd, aa*be+ac*bf+ae, ab*be+ad*bf+af)


def transform(text):
    out = identity()
    for kind, body in re.findall(r'([a-zA-Z]+)\(([^)]+)\)', text or ''):
        args = [float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', body)]
        if kind == 'matrix' and len(args) == 6:
            m = tuple(args)
        elif kind == 'translate' and len(args) in (1, 2):
            m = (1, 0, 0, 1, args[0], args[1] if len(args) == 2 else 0)
        elif kind == 'scale' and len(args) in (1, 2):
            m = (args[0], 0, 0, args[-1], 0, 0)
        elif kind == 'rotate' and len(args) in (1, 3):
            c, s = math.cos(math.radians(args[0])), math.sin(math.radians(args[0]))
            m = (c, s, -s, c, 0, 0)
            if len(args) == 3:
                m = multiply(multiply((1,0,0,1,args[1],args[2]), m), (1,0,0,1,-args[1],-args[2]))
        else:
            raise ValueError('Unsupported SVG transform: ' + kind)
        out = multiply(out, m)
    return out


def annotations(svg, raster_size=None):
    root = ET.parse(svg).getroot()
    view = [float(x) for x in root.get('viewBox', '').split()]
    if len(view) != 4 or view[2] <= 0 or view[3] <= 0:
        raise ValueError('Missing SVG viewBox')
    result = []
    # CubiCasa labels use F1_scaled raster PIXELS. The SVG viewBox can be stale;
    # it must never be used to rescale annotations onto this publisher raster.
    width,height=raster_size or view[2:]

    def visit(element, matrix):
        matrix = multiply(matrix, transform(element.get('transform')))
        cls = classify(set(element.get('class', '').split()))
        if cls:
            points = []

            def polygons(node, mat):
                # Semantic object outer polygon only, not label/decorative text
                # or nested furniture. Curved-only objects are recorded missing.
                for child in node:
                    cm = multiply(mat, transform(child.get('transform')))
                    if child.tag.rsplit('}', 1)[-1] == 'polygon':
                        vals = [float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', child.get('points', ''))]
                        if len(vals) % 2:
                            raise ValueError('Odd polygon coordinate list')
                        for x, y in zip(vals[::2], vals[1::2]):
                            points.append((cm[0]*x+cm[2]*y+cm[4], cm[1]*x+cm[3]*y+cm[5]))
                    elif child.tag.rsplit('}', 1)[-1] == 'g' and child.get('class', '') in ('BoundaryPolygon',):
                        polygons(child, cm)
            polygons(element, matrix)
            if points:
                xs, ys = zip(*points)
                box = [max(0,min(xs)/width),max(0,min(ys)/height),min(1,max(xs)/width),min(1,max(ys)/height)]
                if box[0] < box[2] and box[1] < box[3]:
                    result.append({'category': cls, 'bbox': box, 'source_element': element.get('id', ''), 'label': ' '.join(element.get('class','').split())})
        for child in element:
            visit(child, matrix)
    visit(root, identity())
    return result


def prepare(source, output):
    from PIL import Image
    output.mkdir(parents=True, exist_ok=True)
    seen, records, rejected = {}, [], []
    # Test is inventoried first so twins are excluded from training, never moved.
    for split in ['test', 'val', 'train']:
        for relative in (source / (split + '.txt')).read_text().splitlines():
            relative = relative.strip().strip('/')
            folder = source / relative
            image = folder / 'F1_scaled.png'
            svg = folder / 'model.svg'
            try:
                image_hash = sha(image)
                annotation_hash = sha(svg)
                with Image.open(image) as opened:
                    raster_size=opened.size
                    decoded_hash = hashlib.sha256(str(opened.size).encode() + opened.convert('RGB').tobytes()).hexdigest()
                rows = annotations(svg,raster_size)
                twin = seen.get(decoded_hash)
                if twin:
                    rejected.append({'source': relative, 'reason': 'decoded image twin', 'twin': twin})
                    continue
                seen[decoded_hash] = relative
                rid = hashlib.sha256(relative.encode()).hexdigest()[:24]
                records.append({'id': rid, 'group_id': relative, 'publisher_split': split, 'image': str(image),
                                'image_sha256': image_hash, 'decoded_sha256': decoded_hash, 'annotation_sha256': annotation_hash,
                                'annotations': rows, 'annotation_origin': 'publisher SVG, independent adapter',
                                'coordinate_space':'F1_scaled pixel edges; SVG viewport ignored', 'raster_size':list(raster_size),
                                'pretraining_overlap': 'unknown for imported peer weights'})
                for name, classes in [('general', GENERAL), ('symbols', SYMBOLS)]:
                    image_dir, label_dir = output / name / 'images' / split, output / name / 'labels' / split
                    image_dir.mkdir(parents=True, exist_ok=True)
                    label_dir.mkdir(parents=True, exist_ok=True)
                    link = image_dir / (rid + '.png')
                    if not link.exists():
                        link.symlink_to(image)
                    labels = []
                    for row in rows:
                        if row['category'] not in classes:
                            continue
                        x0,y0,x1,y1 = row['bbox']
                        labels.append(f"{classes.index(row['category'])} {(x0+x1)/2:.8f} {(y0+y1)/2:.8f} {x1-x0:.8f} {y1-y0:.8f}")
                    (label_dir / (rid + '.txt')).write_text('\n'.join(labels) + '\n')
            except (OSError, ValueError, ET.ParseError) as exc:
                rejected.append({'source': relative, 'reason': type(exc).__name__})
    manifest = output / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in records))
    for name, classes in [('general', GENERAL), ('symbols', SYMBOLS)]:
        (output / (name + '.yaml')).write_text(json.dumps({'path': str(output / name), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'names': dict(enumerate(classes))}, indent=2))
    counts = {s: Counter(a['category'] for r in records if r['publisher_split'] == s for a in r['annotations']) for s in ['train','val','test']}
    report = {'manifest_sha256': sha(manifest), 'drawings': Counter(r['publisher_split'] for r in records), 'instances': counts,
              'rejected': rejected, 'unsupported_classes': [c for c in GENERAL if not counts['train'][c]],
              'limits': ['No reliable building IDs beyond publisher drawing groups', 'No floor outline annotation mapped', 'Outdoor is broader than balcony', 'DoubleSink is one fixture unit', 'SVG paths without polygons omitted; adapter requires review'],
              'license': 'CubiCasa5k CC BY-NC 4.0; research only', 'source': 'https://github.com/CubiCasa/CubiCasa5k'}
    (output / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'rejected'}), flush=True)


def train(args):
    from ultralytics import YOLO
    model = YOLO(f'yolo11{args.size}.pt')
    start = time.monotonic()
    result = model.train(data=str(args.data), epochs=300, time=args.minutes/60, imgsz=1280, batch=8 if args.size=='l' else 16,
                         device=0, workers=4, seed=args.seed, deterministic=True, project=str(args.output), name=args.name,
                         exist_ok=False, patience=20, save=True, plots=False, cache=False, amp=True, verbose=False)
    run = Path(result.save_dir)
    best = run / 'weights/best.pt'
    (run / 'receipt.json').write_text(json.dumps({'seconds': time.monotonic()-start, 'seed': args.seed, 'initial_weights': f'yolo11{args.size}.pt',
        'best_sha256': sha(best), 'data_sha256': sha(args.data), 'minutes_limit': args.minutes, 'qualified': False}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare','train','bounded-train'])
    p.add_argument('--source', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path)
    p.add_argument('--size', choices=['s','m','l'], default='s')
    p.add_argument('--name', default='yolo11s-seed49')
    p.add_argument('--seed', type=int, default=49)
    p.add_argument('--minutes', type=float, default=75)
    args = p.parse_args()
    if not 0 < args.minutes <= 75:
        p.error('Each experiment must be <=75 minutes')
    if args.action == 'prepare':
        prepare(args.source, args.output)
    elif args.action == 'train':
        train(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, __file__, 'train', '--output', str(args.output), '--data', str(args.data), '--size', args.size, '--name', args.name, '--seed', str(args.seed), '--minutes', str(args.minutes)]
        env = {**os.environ, 'YOLO_AUTOINSTALL': 'false', 'WANDB_DISABLED': 'true'}
        started = time.time()
        with (args.output / (args.name + '.log')).open('w') as log:
            try:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=args.minutes*60).returncode
                status = 'completed' if code == 0 else 'failed'
            except subprocess.TimeoutExpired:
                code, status = None, 'wall_clock_limit'
        (args.output / (args.name + '-process.json')).write_text(json.dumps({'status': status, 'exit_code': code, 'seconds': time.time()-started, 'command': command}, indent=2))


if __name__ == '__main__':
    main()
