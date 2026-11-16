"""Independent native-PDF and detector readers in canonical page pixels."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

from PIL import Image
from shapely.geometry import Point, Polygon

from scene_contracts import Coverage, DrawingScene, Fact, fingerprint, object_id
from scene_native import dimension_lines, tables, visible_lines

VERSION = "scene-readers-1"
ROOM_NUMBER = re.compile(r"^(?:[A-Z]?\d+[.]\d+|(?:room|raum)\s+\d+[A-Z]?)$", re.I)
ROOM_NAME = re.compile(r"^(?:kitchen|bedroom|bath(?:room)?|office|living room|dining room|hall|wc|sauna|balkon|balcony|terrace|loggia|küche|bad|zimmer|schlafzimmer|wohnzimmer)$", re.I)
AREA = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(m[²2]|sq\.?\s*ft|SF|ft[²2])\b", re.I)
OUTDOOR = re.compile(r"balkon|balcon|terrass|terrace|loggia|parveke", re.I)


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
              "implementation_sha256":fingerprint({name:digest(Path(__file__).with_name(name)) for name in ('scene_readers.py','scene_native.py','scene_refinement.py')})}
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
    visible=visible_lines(page)
    for line in visible:
        box = [v * (page.width if i % 2 == 0 else page.height) / 1000 for i, v in enumerate(line["bbox"])]
        fact = Fact(id=object_id("pdf-text", "text", box, line["text"]), category="text", bbox=box,
                    label=line["text"], method="printed", reader="native-pdf")
        if fact.id not in {s.id for s in spans}:
            scene.objects.append(fact)
            spans.append(fact)
    if spans:
        scene.coverage.append(Coverage(category="text", status="partial", reader="native-pdf", reason="Visible PDF text layer only; text embedded in raster images may be absent"))
    try:
        for cell in tables(page,visible):
            quantity={}
            area=AREA.fullmatch(cell['label'].strip())
            if area:
                value=float(area[1].replace(',','.'))
                quantity['m2']=value if area[2].lower().startswith('m') else value/10.76391041671
            scene.objects.append(Fact(id=object_id("pdf-table", "table_cell", cell["bbox"], cell["label"]),
                                      category="table_cell", bbox=cell["bbox"], label=cell["label"],
                                      quantities=quantity,
                                      method="printed", reader="native-pdf-table",
                                      attributes={"row": cell["row"], "column": cell["column"]}))
    except (RuntimeError, ValueError):
        scene.warnings.append("Native table extraction unavailable")
    numbered = [s for s in spans if ROOM_NUMBER.fullmatch(s.label.strip())]
    named = [s for s in spans if ROOM_NAME.fullmatch(s.label.strip())]
    candidates = []
    regions=list(page.vector_regions)
    # Split a filled enclosing polygon at explicit full-width wall strokes when
    # it contains several labels. No raster flood-fill or inferred wall extension.
    from shapely.geometry import LineString
    from shapely.ops import split
    wall_segments=dimension_lines(page,walls=True)
    for region in page.vector_regions[:300]:
        poly=Polygon([[x*page.width/1000,y*page.height/1000] for x,y in region['polygon']])
        anchors=[s for s in numbered+named if poly.covers(Point((s.bbox[0]+s.bbox[2])/2,(s.bbox[1]+s.bbox[3])/2))]
        if not poly.is_valid or not 1<len(anchors)<=32:
            continue
        cutters=[LineString(line) for line in wall_segments if poly.covers(LineString(line)) and poly.boundary.distance(Point(line[0]))<.01 and poly.boundary.distance(Point(line[1]))<.01]
        if len(cutters)>32:
            continue
        faces=[poly]
        for cutter in cutters:
            faces=[piece for face in faces for piece in split(face,cutter).geoms]
        if len(faces)>1:
            regions.extend({'polygon':[[x*1000/page.width,y*1000/page.height] for x,y in face.exterior.coords]} for face in faces if not face.interiors)
    for r in regions:
        polygon = [[x * page.width / 1000, y * page.height / 1000] for x, y in r["polygon"]]
        shape = Polygon(polygon)
        if not shape.is_valid:
            continue
        contained = [s for s in numbered if shape.covers(Point((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2))]
        if not contained:
            contained = [s for s in named if shape.covers(Point((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2))]
        if len(contained) == 1:
            candidates.append((shape.area, r, polygon, shape, contained[0]))
    used = set()
    for _, r, polygon, shape, anchor in sorted(candidates, key=lambda x: x[0]):
        if anchor.id in used:
            continue
        used.add(anchor.id)
        local = [s for s in spans if shape.covers(Point((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2))]
        # Room names/numbers/printed areas are associated only inside one explicit
        # closed boundary. Larger containing polygons are never also counted.
        names = [s.label for s in local if s.id != anchor.id and not AREA.search(s.label)
                 and not re.search(r"(?:whg|app|wohnung|apartment)\.?\s+[A-Z]\b", s.label, re.I)]
        label = anchor.label if anchor in named else (min(names, key=len) if names else "")
        quantities = {}
        printed = [(s, AREA.search(s.label)) for s in local if AREA.search(s.label)]
        if len(printed) == 1:
            value = float(printed[0][1][1].replace(",", "."))
            quantities["m2"] = value if printed[0][1][2].lower().startswith("m") else value / 10.76391041671
        box = list(shape.bounds)
        attributes={}
        if OUTDOOR.search(label):
            attributes['outdoor']=True
        elif ROOM_NAME.fullmatch(label):
            attributes['outdoor']=False
        scene.objects.append(Fact(id=object_id("pdf-room", "room", box, anchor.label), category="room",
                                  bbox=box, polygon=polygon, label=label, number=anchor.label if anchor in numbered else '',
                                  quantities=quantities, method="printed" if quantities else "vector",
                                  reader="native-pdf-room", evidence_ids=[s.id for s in local],
                                  attributes=attributes))
    if numbered:
        scene.coverage.append(Coverage(category="room", status="partial",
                                       reader="native-pdf-room", reason="Numbered rooms with one closed boundary; unnumbered spaces are not included"))
        # Even matching every numbered anchor does not establish all-room coverage.
        if len(used) != len(numbered):
            scene.warnings.append("Some printed room numbers lack an unambiguous closed boundary")
    relationships(page, scene, spans)
    rectangular_dimensions(page,scene,spans)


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
    for room in [o for o in scene.objects if o.category=='room' and not o.quantities and o.polygon]:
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
            room.evidence_ids=list(dict.fromkeys([*room.evidence_ids,hs.id,vs.id]))
            room.attributes['quantity_basis']='Product of two unit-bearing printed dimensions on matching rectangular side segments'


def relationships(page, scene, spans):
    rooms = [o for o in scene.objects if o.category == "room"]
    anchors = [s for s in spans if re.fullmatch(r"(?:whg|app|wohnung|apartment)\.?\s+[A-Z0-9]+", s.label, re.I)]
    scopes = []
    for anchor in anchors:
        choices = []
        for region in page.vector_regions:
            shape = Polygon([[x * page.width / 1000, y * page.height / 1000] for x, y in region["polygon"]])
            if shape.is_valid and shape.covers(Point((anchor.bbox[0] + anchor.bbox[2]) / 2, (anchor.bbox[1] + anchor.bbox[3]) / 2)):
                contained = [r for r in rooms if shape.covers(Polygon(r.polygon))]
                if contained:
                    choices.append((shape.area, shape))
        if choices:
            shape = min(choices, key=lambda item: item[0])[1]
            fact = Fact(id=object_id("pdf-scope", "apartment", list(shape.bounds), anchor.label), category="apartment",
                        bbox=list(shape.bounds), polygon=[list(p) for p in shape.exterior.coords], label=anchor.label,
                        method="vector", reader="native-pdf-scope", evidence_ids=[anchor.id])
            scene.objects.append(fact)
            scopes.append((fact, shape))
    for room in rooms:
        parents = [f.id for f, shape in scopes if shape.covers(Polygon(room.polygon))]
        if len(parents) == 1:
            room.parent = parents[0]
        elif len(parents) > 1:
            room.attributes["membership_unresolved"] = True
    assign_membership(scene)


def assign_membership(scene):
    rooms = [o for o in scene.objects if o.category == 'room' and o.polygon]
    # Symbol membership requires a full box inside exactly one closed room.
    for obj in scene.objects:
        if obj.method != "detected":
            continue
        from shapely.geometry import box
        parents = [r.id for r in rooms if Polygon(r.polygon).covers(box(*obj.bbox))]
        if len(parents) == 1:
            obj.parent = parents[0]
            obj.attributes["membership_unresolved"] = False
            parent=next(r for r in rooms if r.id==parents[0])
            if 'outdoor' in parent.attributes:
                obj.attributes['outdoor']=parent.attributes['outdoor']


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
