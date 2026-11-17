"""Independent native-PDF and detector readers in canonical page pixels."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon

from scene_contracts import Coverage, DrawingScene, Fact, fingerprint, object_id
from scene_native import dimension_lines, tables, visible_lines
from scene_native_rooms import areas, assign_membership, printed_area_basis, read_rooms
from scene_scale import declared_scale_areas

VERSION = "scene-readers-2"


def recipe(model_specs=(), structural=False):
    specs = []
    for spec in model_specs:
        p = Path(spec)
        body = json.loads(p.read_text(encoding="utf-8"))
        weights = p.parent / body["model"]
        if Path(body["model"]).name != body["model"]:
            raise ValueError("Model file must be next to its serving specification")
        if body.get('weights_sha256') and body['weights_sha256']!=digest(weights):
            raise ValueError('Model does not match its serving specification hash')
        specs.append({"spec_sha256": fingerprint(body), "weights_sha256": digest(weights)})
    result = {"reader": VERSION, "models": specs, "structural": bool(structural),
              "implementation_sha256":fingerprint({name:digest(Path(__file__).with_name(name)) for name in ('scene_readers.py','scene_native.py','scene_refinement.py','scene_geometry.py','scene_native_rooms.py','scene_ocr.py','scene_scale.py')})}
    from scene_ocr import recipe as ocr_recipe
    result['ocr'] = ocr_recipe()
    if structural:
        from algorithm_jobs import recipe as structural_recipe
        from planproof_feedback.pipeline import PipelineSettings
        result['structural_recipe'] = structural_recipe(PipelineSettings.from_env())
    return result


def digest(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scene_key(page, page_index, config):
    return fingerprint([page.source_sha256, page.raster_sha256, page_index, page.width, page.height, config])


def build_scene(page, page_index, config, model_specs=(), detector=None, structure=None):
    start = time.monotonic()
    scene = DrawingScene(key=scene_key(page, page_index, config), source_sha256=page.source_sha256,
                         raster_sha256=page.raster_sha256, page_index=page_index,
                         width=page.width, height=page.height, recipe=config)
    scene.objects.append(Fact(id="page", category="page", bbox=[0, 0, page.width, page.height],
                              label="Selected drawing page", method="vector", reader="source"))
    native(page, scene)
    if detector or model_specs:
        try:
            detections = detector(page) if detector else detect(page.png, model_specs)
            for row in detections["objects"]:
                scene.objects.append(Fact.model_validate(row))
            scene.coverage.extend(Coverage(category=c, status="searched", reader=detections["reader"])
                                  for c in detections["coverage"])
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            scene.warnings.append("Detector unavailable: " + type(exc).__name__)
    if structure:
        try:
            job = structure(page)
            for row in job.document.get('observations', []):
                if row.get('class') not in {'wall', 'room', 'stairs'}:
                    continue
                # Structural proposals remain proposals; do not overwrite native
                # room facts or claim complete detection/scale from a mask.
                category = row['class'] + '_proposal'
                bbox = row.get('bbox')
                if bbox and 0 <= bbox[0] < bbox[2] <= page.width and 0 <= bbox[1] < bbox[3] <= page.height:
                    scene.objects.append(Fact(id=object_id('structural',category,bbox),category=category,bbox=bbox,
                                              method='detected',reader='existing-structural',attributes={'proposal_only':True}))
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            scene.warnings.append('Structural proposals unavailable: ' + type(exc).__name__)
    assign_membership(scene)
    symbol_clusters(page, scene)
    scene.seconds = time.monotonic() - start
    return DrawingScene.model_validate(scene.model_dump())


def native(page, scene):
    spans = []
    span_ids = set()
    object_ids = {fact.id for fact in scene.objects}
    try:
        visible = visible_lines(page)
    except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
        visible = ()
        scene.warnings.append('Native text visibility audit unavailable: ' + type(exc).__name__)
    from scene_ocr import read as read_ocr
    ocr = read_ocr(page)
    if ocr['status'] != 'disabled':
        scene.coverage.append(Coverage(category='text', status=ocr['status'], reader=ocr.get('reader', 'local-ocr'), reason=ocr['reason']))
        if ocr['status'] == 'unavailable':
            scene.warnings.append(ocr['reason'])
    combined = list(visible)
    for line in ocr['lines']:
        # Native text has priority over OCR of the same source word/line. Do
        # not let an OCR duplicate create an ambiguous second printed quantity.
        from shapely.geometry import box as geometry_box
        region = geometry_box(*line['bbox'])
        duplicate = any(''.join(existing['text'].casefold().split()) == ''.join(line['text'].casefold().split())
                        and geometry_box(*existing['bbox']).intersection(region).area >= region.area * .5 for existing in visible)
        if not duplicate:
            combined.append(line)
    for line in combined:
        if not line.get('visible') or not isinstance(line.get('text'), str):
            continue
        if len(line.get('bbox', [])) != 4 or not 0 <= line['bbox'][0] < line['bbox'][2] <= 1000 or not 0 <= line['bbox'][1] < line['bbox'][3] <= 1000:
            continue
        # OCR provenance is explicit even though the source marks are printed.
        reader = ocr.get('reader', 'local-ocr') if line.get('ocr') else 'native-pdf'
        attributes = {'ocr_proposal': True} if line.get('ocr') else {}
        for flag in ('text_truncated', 'source_clipped'):
            if line.get(flag):
                attributes[flag] = True
        if line.get('confidence') is not None:
            attributes['ocr_confidence'] = line['confidence']
        box = [v * (page.width if i % 2 == 0 else page.height) / 1000 for i, v in enumerate(line["bbox"])]
        fact = Fact(id=object_id(reader, "text", box, line["text"]), category="text", bbox=box,
                    label=line["text"], method="printed", reader=reader, attributes=attributes, evidence_ids=['page'])
        if fact.id not in span_ids:
            scene.objects.append(fact)
            spans.append(fact)
            span_ids.add(fact.id)
            object_ids.add(fact.id)
        if not line.get('ocr'):
            for word in line.get('words', []):
                word_box = [value * (page.width if index % 2 == 0 else page.height) / 1000
                            for index, value in enumerate(word['bbox'])]
                word_fact = Fact(id=object_id('pdf-word', 'text_word', word_box, word['text']), category='text_word',
                                 bbox=word_box, label=word['text'], method='printed', reader='native-pdf-word',
                                 evidence_ids=[fact.id, 'page'], attributes={'source_span_id': fact.id})
                if word_fact.id not in object_ids:
                    scene.objects.append(word_fact)
                    object_ids.add(word_fact.id)
    if visible:
        scene.coverage.append(Coverage(category="text", status="partial", reader="native-pdf", reason="Visible PDF text layer only; text embedded in raster images may be absent"))
    if any(fact.category == 'text_word' for fact in scene.objects):
        scene.coverage.append(Coverage(category='text_word', status='partial', reader='native-pdf-word',
                                       reason='Visible native trace words only; not a complete OCR or all-page text claim'))
    try:
        for cell in tables(page,visible):
            quantity={}
            found = areas(cell['label'])
            if len(found) == 1:
                area = found[0]
                value=float(area[1].replace(',','.'))
                quantity['m2']=value if area[2].lower().startswith('m') else value/10.76391041671
            scene.objects.append(Fact(id=object_id("pdf-table", "table_cell", cell["bbox"], cell["label"]),
                                      category="table_cell", bbox=cell["bbox"], label=cell["label"],
                                      quantities=quantity,
                                      method="printed", reader="native-pdf-table",
                                      attributes={"row": cell["row"], "column": cell["column"],
                                                  **({'area_basis': printed_area_basis(cell['label'])} if quantity else {})}))
    except (RuntimeError, ValueError):
        scene.warnings.append("Native table extraction unavailable")
    read_rooms(page, scene, spans)
    rectangular_dimensions(page,scene,spans)
    declared_scale_areas(page, scene, spans)


def rectangular_dimensions(page,scene,spans):
    measurements=[]
    for span in spans:
        match=re.fullmatch(r'(\d+(?:[.,]\d+)?)\s*(m|cm|mm|ft|feet)',span.label.strip(),re.I)
        if match:
            value=float(match[1].replace(',','.'))*{'m':1,'cm':.01,'mm':.001,'ft':.3048,'feet':.3048}[match[2].lower()]
            if value>0:
                measurements.append((span,value))
    if len(measurements)<2:
        return
    lines=dimension_lines(page)
    for room in [o for o in scene.objects if o.category=='room' and not o.quantities and o.polygon and not o.attributes.get('quantity_ambiguous')]:
        shape=Polygon(room.polygon)
        x0,y0,x1,y1=room.bbox
        width,height=x1-x0,y1-y0
        if abs(shape.area-width*height)>shape.area*.005:
            continue
        found={'h':[],'v':[]}
        for a,b in lines:
            tolerance=max(2,min(width,height)*.02)
            horizontal=abs(a[1]-b[1])<tolerance and abs(min(a[0],b[0])-x0)<tolerance and abs(max(a[0],b[0])-x1)<tolerance
            vertical=abs(a[0]-b[0])<tolerance and abs(min(a[1],b[1])-y0)<tolerance and abs(max(a[1],b[1])-y1)<tolerance
            if not horizontal and not vertical:
                continue
            axis='h' if horizontal else 'v'
            if horizontal and min(abs(a[1]-y0),abs(a[1]-y1))>height*.15:
                continue
            if vertical and min(abs(a[0]-x0),abs(a[0]-x1))>width*.15:
                continue
            mx,my=(a[0]+b[0])/2,(a[1]+b[1])/2
            for span,value in measurements:
                cx,cy=(span.bbox[0]+span.bbox[2])/2,(span.bbox[1]+span.bbox[3])/2
                if abs(cx-mx)<max(8,width*.12) and abs(cy-my)<max(8,height*.12):
                    found[axis].append((span,value))
        h={s.id:(s,v) for s,v in found['h']}
        v={s.id:(s,n) for s,n in found['v']}
        if len(h)==len(v)==1 and h.keys()!=v.keys():
            hs,hv=next(iter(h.values()))
            vs,vv=next(iter(v.values()))
            room.quantities['m2']=hv*vv
            room.method='geometry'
            room.attributes['area_basis']='derived'
            room.evidence_ids=list(dict.fromkeys([*room.evidence_ids,hs.id,vs.id]))
            room.attributes['quantity_basis']='Product of two unit-bearing printed dimensions on matching rectangular side segments'


def symbol_clusters(page, scene):
    """Group similar detected crops for inspection; never label unseen symbols."""
    import numpy as np
    image = Image.open(io.BytesIO(page.png)).convert('L')
    clusters = {}
    for obj in scene.objects:
        if obj.method != 'detected' or obj.attributes.get('proposal_only'):
            continue
        patch = np.asarray(image.crop(obj.bbox).resize((16,16)),dtype=np.float32)
        bits = np.packbits(patch < patch.mean()).tobytes().hex()
        key = (obj.category,bits)
        clusters.setdefault(key,[]).append(obj)
    for (category,bits), objects in clusters.items():
        if len(objects)>1:
            cluster_id = fingerprint([category,bits])[:16]
            for obj in objects:
                obj.attributes['repeated_symbol_cluster'] = cluster_id


_sessions = {}


def detect(png, specs):
    import numpy as np
    import onnxruntime as ort

    if hasattr(ort,'disable_telemetry_events'):
        ort.disable_telemetry_events()

    image = Image.open(io.BytesIO(png)).convert("RGB")
    width, height = image.size
    result, coverage, readers = [], set(), []
    for spec_path in specs:
        spec_path = Path(spec_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        weights = spec_path.parent / spec["model"]
        key = (str(weights.resolve()), digest(weights))
        if key not in _sessions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            _sessions[key] = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])
        from scene_refinement import iou, tiles
        regions = [[0,0,width,height]]
        if spec.get('tile_size') and max(width,height) > spec['tile_size']:
            extra = tiles(width,height,size=spec['tile_size'],overlap=spec.get('tile_overlap',128))
            if len(extra)>12:
                raise ValueError('Detector tile budget exceeded; no complete inventory')
            regions += extra
        rows = []
        size = spec['input']['shape'][2]
        for view_index,region in enumerate(regions):
            view = image.crop(region)
            vw,vh = view.size
            scale = min(size/vw,size/vh)
            w,h = round(vw*scale),round(vh*scale)
            left,top = (size-w)//2,(size-h)//2
            canvas = Image.new('RGB',(size,size),(114,114,114))
            canvas.paste(view.resize((w,h),Image.Resampling.BILINEAR),(left,top))
            data = np.asarray(canvas,dtype=np.float32).transpose(2,0,1)[None]/255
            raw = _sessions[key].run([spec['output']['name']],{spec['input']['name']:data})[0].reshape(-1,6)
            for x0,y0,x1,y1,score,clsid in raw:
                if score <= 0:
                    continue
                rows.append([region[0]+(float(x0)-left)/scale,region[1]+(float(y0)-top)/scale,
                             region[0]+(float(x1)-left)/scale,region[1]+(float(y1)-top)/scale,float(score),float(clsid),view_index])
        reader = "onnx:" + key[1]
        readers.append(reader)
        # Class routing is explicit in a sidecar. First configured model owns
        # a class unless later sidecars explicitly name their served classes.
        served = spec.get("serve_classes", [c for c in spec["classes"] if c not in coverage])
        for cls in served:
            result = [o for o in result if o["category"] != cls]
            coverage.add(cls)
        accepted = []
        for x0, y0, x1, y1, score, clsid, view_index in sorted(rows,key=lambda r:-r[4]):
            import math
            if not all(math.isfinite(v) for v in (x0,y0,x1,y1,score,clsid)) or clsid != int(clsid) or not 0<=score<=1:
                raise ValueError('Invalid detector output')
            if int(clsid) < 0 or int(clsid) >= len(spec["classes"]):
                raise ValueError("Invalid detector class")
            cls = spec["classes"][int(clsid)]
            thresholds = spec.get('thresholds_onnx_path', spec['thresholds'])
            if cls not in served or score < thresholds.get(cls, 1.1):
                continue
            box = [max(0,min(width,x0)),max(0,min(height,y0)),max(0,min(width,x1)),max(0,min(height,y1))]
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            if any(view_index!=view and o['category']==cls and iou(o['bbox'],box)>=.5 for o,view in accepted):
                continue
            accepted.append((Fact(id=object_id(reader, cls, box), category=cls, bbox=box,
                               method="detected", reader=reader, confidence=float(score),
                               attributes={"membership_unresolved": True}).model_dump(),view_index))
        result.extend(o for o,_ in accepted)
    return {"objects": result, "coverage": sorted(coverage), "reader": "+".join(readers)}
