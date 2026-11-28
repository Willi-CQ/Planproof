"""Compare room proposals at a single anchor in the unmodified drawing."""

from dataclasses import dataclass
import math

from shapely.geometry import Point, Polygon, box

from room_boundary_evidence import OriginalWallScan


METHOD = "junction_and_original_pixels_v2"

PROVENANCE = {
    "junction": ("Junction-Raummaske", "Junction room mask"),
    "junction_crop": ("Junction-Raummaske im Grundrissausschnitt", "Junction room mask in the floor-plan crop"),
    "native": ("Kontur aus Originalpixeln", "Outline from original pixels"),
    "page": ("Bisherige Ganzblattkontur", "Earlier whole-sheet outline"),
    "junction_snap": ("Junction mit nachgelesenen Wandkanten", "Junction adjusted to scanned wall faces"),
}


@dataclass(frozen=True)
class Proposal:
    source: str
    shape: Polygon
    wall_support: float
    lines: list
    shares_anchors: bool = False


def compare(a, b):
    if not a.intersects(b):
        return 0.
    return a.intersection(b).area/a.union(b).area


def rings(shape):
    def xy(ring):
        return [[round(x,2),round(y,2)] for x,y in ring.coords[:-1]]
    return {"polygon":xy(shape.exterior),"holes":[xy(h) for h in shape.interiors]}


def mark_geometry(identifier, kind, text, size, **geometry):
    key = next(k for k in ("polygon", "line", "point", "rect") if k in geometry)
    points = [geometry[key]] if key == "point" else geometry[key]
    xs,ys = zip(*points)
    w,h = size
    bbox = [max(0,min(xs)-1),max(0,min(ys)-1),min(w,max(xs)+1),min(h,max(ys)+1)]
    if key == "rect":
        return {"id":identifier,"kind":kind,"text":text,"bbox":[min(xs),min(ys),max(xs),max(ys)]}
    return {"id":identifier,"kind":kind,"text":text,"bbox":bbox,**geometry}


class RoomRecognition:
    """One reader per source sheet. ML is an optional independent source of candidates."""

    def __init__(self, image, model=None):
        from room_local_pixels import NativeRoomReader

        self.image = image
        self.size = image.size
        self.envelope = box(0,0,*self.size)
        self.model = model
        self.native = NativeRoomReader(image)
        self.scan = OriginalWallScan(image)
        self.layout = None

    def junction_layout(self):
        if self.layout is None:
            if self.model:
                predictions = self.model.infer_layout(self.image)
                rooms = [{**room,"source":"junction" if i==0 else "junction_crop"}
                         for i,pred in enumerate(predictions) for room in pred.rooms]
                doors = [m for m in predictions[0].instances if m["class"] == "door"]
                self.layout = {"rooms":rooms,"doors":doors,"provenance":{"views":[p.provenance for p in predictions]}}
            else:
                self.layout = {"rooms":[]}
        return self.layout

    def inventory(self, labels):
        """Keep full-sheet model outlines separate from point-based geometry decisions."""
        rooms = []
        for region in self.junction_layout()["rooms"]:
            if region["source"]!="junction":
                continue
            shape = Polygon(region["polygon"],region["holes"])
            if shape.is_empty or not shape.is_valid or not self.envelope.covers(shape):
                continue
            rooms.append(shape.simplify(max(1.,.04*self.scan.radius),preserve_topology=True))
        marks = []
        for i, shape in enumerate(sorted(rooms,key=lambda p:(p.centroid.y,p.centroid.x)),1):
            names = set()
            for hit in labels:
                x,y,X,Y = hit["bbox"]
                if shape.covers(Point((x+X)/2,(y+Y)/2)):
                    names.add(hit["text"].strip().upper())
            title = (next(iter(names)) if len(names)==1 else
                     "Mehrere Planbeschriftungen" if names else f"Raumvorschlag {i}")
            marks.append(mark_geometry(f"M{i}","room_inventory",title,self.size,**rings(shape)))
        return marks

    def proposal(self, kind, points, holes, point, neighbors):
        if not points or len(points)<3:
            return None
        shape = Polygon(points,holes or [])
        if shape.is_empty or not shape.is_valid or not shape.covers(point) or not self.envelope.covers(shape):
            return None
        if min(shape.bounds[2]-shape.bounds[0],shape.bounds[3]-shape.bounds[1]) < max(10,self.scan.radius):
            return None
        shape = shape.simplify(max(1.,self.scan.radius*.05),preserve_topology=True)
        encoded = rings(shape)
        shape = Polygon(encoded["polygon"],encoded["holes"])
        if not shape.is_valid or not shape.covers(point):
            return None
        shared = any(not p.equals(point) and shape.covers(p)
                     and p.distance(point) > self.scan.radius*2 for p in neighbors)
        scanned = self.scan.inspect(shape)
        return Proposal(kind,shape,scanned["wall_support"],scanned["lines"],shared)

    def inspect(self, point, *, label_bbox=None, neighbors=(), opening_lines=(), baseline=None, lang="de", prefix="R",
                inspect_openings=False):
        """Return a ranked hypothesis plus the observed alternatives and native evidence."""
        de = lang.lower().startswith("de")
        native = self.native.inspect(point,label_bbox=label_bbox,opening_lines=opening_lines)
        parsed = Point(native.get("seed") or point)
        others = [Point(p) for p in neighbors]
        layout = self.junction_layout()
        proposed = []
        native_proposal = self.proposal("native",native.get("polygon"),native.get("holes"),parsed,others)
        if native_proposal:
            proposed.append(native_proposal)
        for region in layout["rooms"]:
            candidate = self.proposal(region["source"],region.get("polygon"),region.get("holes"),parsed,others)
            if candidate:
                proposed.append(candidate)
        junction = [max(same,key=lambda p:p.wall_support) for kind in ("junction","junction_crop")
                    if (same:=[p for p in proposed if p.source==kind])]
        proposed = ([native_proposal] if native_proposal else []) + junction
        if baseline is not None:
            old = self.proposal("page",baseline.get("polygon"),baseline.get("holes"),parsed,others)
            if old:
                proposed.append(old)

        for item in sorted(junction,key=lambda item:item.wall_support,reverse=True)[:1]:
            snapped = self.scan.snap_rectangle(item.shape,tuple(parsed.coords[0]))
            if snapped is None:
                continue
            corrected = self.proposal("junction_snap",list(snapped.exterior.coords[:-1]),[],parsed,others)
            if corrected and corrected.wall_support >= item.wall_support + .045:
                proposed.append(corrected)

        def family(p):
            return "junction" if p.source.startswith("junction") else p.source

        def corroboration(p):
            return max((compare(p.shape,other.shape) for other in proposed
                        if family(p)!=family(other) and not other.shares_anchors),default=0.)

        ranked = sorted(proposed, key=lambda p: (not p.shares_anchors,
                                                p.wall_support+.32*corroboration(p)), reverse=True)
        disputed = bool(native.get("metrics",{}).get("competing_divider")) and not native_proposal
        winner = next((p for p in ranked if not p.shares_anchors
                       and p.wall_support>=.18
                       and not (disputed and family(p)=="junction" and corroboration(p)<.70)
                       and (p.wall_support >= (.43 if family(p)=="junction" else .30)
                            or corroboration(p)>=.70)),None)
        result = self.visual_result(ranked,winner,native,label_bbox,point,layout,de,prefix,disputed)
        if winner is not None:
            result.update(rings(winner.shape),method=winner.source)
        if inspect_openings:
            from opening_profile import review_openings

            checks = review_openings(self.image,native.get("segments",[]),layout.get("doors",[]),opening_lines)
            if checks:
                self.add_opening_marks(result,checks,de,prefix)
        return result

    def add_opening_marks(self, result, checks, de, prefix):
        from opening_profile import overlaps_profile

        confirmed = [check for check in checks if check["line"]]
        marks = result["marks"]
        marks[:] = [m for m in marks if m["kind"] not in {"native_gap","native_threshold","scan_gap"}
                    or not any(overlaps_profile(m["line"],check) for check in confirmed)]
        side_names = {"north":("Nordwand","North wall"),"south":("Südwand","South wall"),
                      "west":("Westwand","West wall"),"east":("Ostwand","East wall")}
        entries = []
        for i, check in enumerate(sorted(checks,key=lambda c:not c["line"]),1):
            tag = f"{prefix}.D{i}"
            axis = check["axis"]
            a,b = check["extent"]
            offset = (a[axis]+b[axis])/2-result["used_point"][axis]
            position = ""
            if abs(offset) > .6*(b[axis]-a[axis]):
                position = (("oben","upper") if offset<0 else ("unten","lower")) if axis else (
                    ("links","left") if offset<0 else ("rechts","right"))
            name = side_names[check["side"]][0 if de else 1]
            if position:
                name += " · " + position[0 if de else 1]
            band_name = "Suchstreifen an der Wand" if de else "Search strip along the wall"
            items = [mark_geometry(tag+".S","opening_band",band_name,self.size,polygon=check["band"])]
            jamb_names = ("Oben","Unten") if axis else ("Links","Rechts")
            if not de:
                jamb_names = ("Top","Bottom") if axis else ("Left","Right")
            for j, (point, end, end_name) in enumerate(zip(check["jambs"],check["extent"],jamb_names),1):
                kind = "opening_jamb" if point else "opening_jamb_missing"
                state = ("Pfosten belegt" if point else "Pfosten offen") if de else (
                    "Jamb supported" if point else "Jamb unresolved")
                items.append(mark_geometry(f"{tag}.J{j}",kind,f"{end_name} · {state}",self.size,point=point or end))
            line = check["line"]
            description = ("Türschwelle mit zwei geprüften Pfosten" if line else "Mögliche Lücke · Zuordnung offen") if de else (
                "Door sill with both jambs checked" if line else "Possible gap with unresolved classification")
            items.append(mark_geometry(tag+".T","native_threshold" if line else "opening_unresolved",description,
                                       self.size,line=line or check["extent"]))
            marks.extend(items)
            entries.append({"id":tag,"label":name,"status":"confirmed" if line else "unresolved",
                            "door_evidence":check["door_evidence"],"jambs":[p is not None for p in check["jambs"]],
                            "jamb_names":list(jamb_names),"source":check["source"],
                            "mark_ids":[m["id"] for m in items]})
        result["opening_checks"] = entries

    def visual_result(self, ranked, winner, native, label_bbox, point, layout, de, prefix, disputed):
        language = 0 if de else 1
        candidates = []
        for i, proposed in enumerate(ranked,1):
            label = PROVENANCE[proposed.source][language]
            polygon = mark_geometry(f"{prefix}.P{i}","room_proposal",label,self.size,**rings(proposed.shape))
            candidates.append({"source":proposed.source,"label":label,"mark":polygon,
                               "wall_support":proposed.wall_support,"shares_anchors":proposed.shares_anchors})
        selected = next((item for p,item in zip(ranked,candidates) if p is winner),None)
        marks = []
        used_point = native.get("seed") or point
        if label_bbox is not None:
            x,y,X,Y = label_bbox
            marks.append(mark_geometry(f"{prefix}.L","room_label","Beschriftung im Original" if de else "Printed label",
                                       self.size,rect=[[x,y],[X,Y]]))
        marks.append(mark_geometry(f"{prefix}.S","room_anchor","Prüfpunkt im Original" if de else "Anchor in the original",
                                   self.size,point=list(used_point)))
        if math.dist(point,used_point)>1:
            marks.append(mark_geometry(f"{prefix}.O","room_origin","Ursprünglicher Bezugspunkt" if de else "Original selection point",
                                       self.size,point=list(point)))
        lines = list(winner.lines) if winner else []
        kinds = {"wall":"native_wall","gap":"native_gap","unsupported":"native_gap","threshold":"native_threshold"}
        for part in native.get("segments",[]):
            kind = "native_weak" if part.get("source")=="parallel_strokes" else kinds.get(part["kind"])
            if kind:
                lines.append({**part,"kind":kind})
        for i, part in enumerate(lines,1):
            key = part["kind"]
            text = {"scan_wall":("Wandflanke in den Originalpixeln","Wall face in the original pixels"),
                    "scan_gap":("Grenze hier nicht sicher ablesbar","Boundary inconclusive here"),
                    "native_wall":("Vom Prüfpunkt gelesene Wandflanke","Wall face traced from the anchor"),
                    "native_gap":("Unterbrechung zwischen gelesenen Wandstücken","Gap between observed wall segments"),
                    "native_weak":("Parallele Striche mit offener Zuordnung","Parallel strokes with unresolved purpose"),
                    "native_threshold":("Schwelle an gelesenen Wandenden","Sill attached to observed wall ends")}[key][language]
            marks.append(mark_geometry(f"{prefix}.W{i}",key,text,self.size,line=part["line"]))
        if winner:
            reason = (("Der Vorschlag umschließt den Prüfpunkt. Die Wandspur zeigt die am Bild lesbaren Abschnitte. "
                       "Gestrichelte Strecken bleiben ungeklärt.") if de else
                      "The proposed outline surrounds the anchor. The edge scan shows readable segments and dashed gaps.")
        elif any(p.shares_anchors for p in ranked):
            reason = ("Eine gemeinsame Kontur enthält mehrere Prüfpunkte. Die Trennung der Räume bleibt offen." if de else
                      "An outline includes multiple anchors. Their room separation remains unresolved.")
        elif disputed and ranked:
            reason = ("Die Raummaske greift über mögliche Trennwände hinaus. Die lesbaren Wandstücke bleiben sichtbar."
                      if de else "The room mask extends beyond possible dividing walls. The readable wall segments are shown.")
        else:
            reason = ("Um diesen Prüfpunkt fehlt eine ausreichend belegte Raumkontur." if de else
                      "There is insufficient boundary evidence around this anchor.")
        result = {"status":"proposal" if winner else "unresolved","reason":reason,"polygon":None,
                  "selected_id":selected["mark"]["id"] if selected else None,
                  "candidates":candidates,"marks":marks,"anchor":list(point),"used_point":list(used_point),
                  "native_status":native.get("status","unresolved"),"recognition_contract":METHOD}
        if self.model:
            result["junction"] = layout.get("provenance", {})
        return result
