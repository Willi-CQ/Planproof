"""Source-bound room and apartment proposals from explicit PDF enclosures."""
import json
import re
import unicodedata

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import split
from shapely.errors import ShapelyError

from scene_contracts import Coverage, Fact, object_id
from scene_geometry import BOUNDARY_LIMITS, BoundaryBudgetExceeded, boundary_regions
from scene_native import dimension_lines

ROOM_NUMBER = re.compile(r'^(?:(?:room|raum|huone|tila|pi[eè]ce)\s+)?([a-z]?\d+[.]\d+[a-z]?|\d+[a-z])$', re.I)
ROOM_NAME = re.compile(r'^(?:kitchen(?:ette)?|bedroom|bath(?:room)?|washroom|office|living(?: room)?|dining room|hall(?:way)?|corridor|wc|toilet|sauna|balcon(?:y)?|balkon|terrace|loggia|reduit|zimmer|schlafzimmer|wohnzimmer|küche|bad|flur|gang|korridor|esszimmer|abstellraum|kylpyhuone|makuuhuone|olohuone|keittiö|eteinen|parveke|salle de bains|chambre|cuisine|séjour|couloir|balcon|réduit|bain|douche)$', re.I)
AREA = re.compile(r'(?<![\d.])(\d+(?:[.,]\d+)?)\s*(m\s*2|sq\.?\s*ft|sf|ft\s*2)(?!\w)', re.I)
APARTMENT = re.compile(r'^(?:whg|app|wohnung|apartment|asunto|huoneisto|appartement)\.?\s+([a-z0-9][a-z0-9.-]*)$', re.I)
OUTDOOR = re.compile(r'balkon|balcon|terrass|terrace|loggia|parveke', re.I)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def areas(text):
    return list(AREA.finditer(normalized(text)))


def printed_area_basis(text):
    """Source words on the measurement line, never inferred from room geometry."""
    text = normalized(text).casefold()
    net = bool(re.search(r'\b(?:net|netto|nette|nettonutzfl[aä]che|nutzfl[aä]che)\b', text))
    gross = bool(re.search(r'\b(?:gross|brutto|brute|bruttogrundfl[aä]che)\b', text))
    return 'net' if net and not gross else 'gross' if gross and not net else 'generic'


def _center(fact):
    return Point((fact.bbox[0] + fact.bbox[2]) / 2, (fact.bbox[1] + fact.bbox[3]) / 2)


def _regions(page, scene):
    candidates = []
    try:
        native = boundary_regions(page)
        candidates.extend(native)
        for diagnostic in getattr(native, 'diagnostics', ()):
            scene.warnings.append('Native boundary fallback unavailable; explicit paths retained: ' + json.dumps(diagnostic, sort_keys=True))
    except BoundaryBudgetExceeded as exc:
        scene.warnings.append('Native boundary extraction unavailable: ' + json.dumps(exc.diagnostic(), sort_keys=True))
    except (RuntimeError, ValueError, TypeError, OverflowError, ShapelyError) as exc:
        diagnostic = {'schema': 'planproof-native-boundary-diagnostic-v1', 'status': 'unavailable',
                      'reason_code': 'native_boundary_geometry_error', 'error_type': type(exc).__name__}
        scene.warnings.append('Native boundary extraction unavailable: ' + json.dumps(diagnostic, sort_keys=True))
    # Original bytes supersede cached legacy fill proposals: they do not retain
    # clipping scope or all path components. Never restore them after a refusal.
    if not getattr(page, 'pdf_bytes', b''):
        candidates.extend(getattr(page, 'vector_regions', ()))
    result, seen = [], set()
    for region in candidates:
        polygon = [[x * page.width / 1000, y * page.height / 1000] for x, y in region['polygon']]
        shape = Polygon(polygon)
        if not shape.is_valid or shape.interiors or shape.area <= 0:
            continue
        if any(not (0 <= x <= page.width and 0 <= y <= page.height) for x, y in polygon):
            continue
        key = shape.normalize().wkb
        if key in seen:
            continue
        seen.add(key)
        clip_attributes = {key: region[key] for key in ('clip_containment', 'clip_bounds_json') if key in region}
        result.append((shape, region.get('boundary_basis', 'Explicit filled PDF polygon'), clip_attributes))
    if len(result) > BOUNDARY_LIMITS['candidates']:
        diagnostic = BoundaryBudgetExceeded('candidates', len(result)).diagnostic()
        scene.warnings.append('Native boundary extraction unavailable: ' + json.dumps(diagnostic, sort_keys=True))
        return []
    return result


def _name(local, anchor):
    known = [fact for fact in local if fact.id != anchor.id and ROOM_NAME.fullmatch(normalized(fact.label))]
    if ROOM_NAME.fullmatch(normalized(anchor.label)):
        return anchor.label
    choices = known
    if not choices:
        height = max(1, anchor.bbox[3] - anchor.bbox[1])
        choices = [fact for fact in local if fact.id != anchor.id and not areas(fact.label)
                   and not ROOM_NUMBER.fullmatch(normalized(fact.label))
                   and not APARTMENT.fullmatch(normalized(fact.label))
                   and re.search(r'[a-zA-ZÀ-ž]', fact.label)
                   and not re.search(r'\d|legend|scale|massstab|maßstab|échelle', fact.label, re.I)
                   and abs(_center(fact).x - _center(anchor).x) <= max(height * 2, (fact.bbox[2] - fact.bbox[0]) / 2)
                   and abs(_center(fact).y - _center(anchor).y) <= height * 4]
    if not choices:
        return ''
    choices.sort(key=lambda fact: _center(fact).distance(_center(anchor)))
    if len(choices) > 1 and _center(choices[1]).distance(_center(anchor)) <= _center(choices[0]).distance(_center(anchor)) * 1.1:
        return ''
    return choices[0].label


def read_rooms(page, scene, spans):
    numbered = [fact for fact in spans if ROOM_NUMBER.fullmatch(normalized(fact.label))]
    named = [fact for fact in spans if ROOM_NAME.fullmatch(normalized(fact.label))]
    regions = _regions(page, scene)
    walls = dimension_lines(page, walls=True)
    for shape, _, clip_attributes in list(regions)[:300]:
        anchors = [fact for fact in numbered + named if shape.covers(_center(fact))]
        if not 1 < len(anchors) <= 32:
            continue
        cutters = [LineString(line) for line in walls if shape.covers(LineString(line))
                   and shape.boundary.distance(Point(line[0])) < .01 and shape.boundary.distance(Point(line[1])) < .01]
        if not 0 < len(cutters) <= 32:
            continue
        faces = [shape]
        for cutter in cutters:
            faces = [piece for face in faces for piece in split(face, cutter).geoms]
        regions.extend((face, 'Explicit enclosing path split at complete PDF wall segments', clip_attributes) for face in faces if not face.interiors)
    candidates = []
    for shape, basis, clip_attributes in regions:
        contained = [fact for fact in numbered if shape.covers(_center(fact))]
        if not contained:
            contained = [fact for fact in named if shape.covers(_center(fact))]
        if len(contained) != 1:
            continue
        anchor = contained[0]
        if shape.area < (anchor.bbox[2] - anchor.bbox[0]) * (anchor.bbox[3] - anchor.bbox[1]) * 4:
            continue  # A small number/name tag is not a room boundary.
        local = [fact for fact in spans if shape.covers(_center(fact))]
        candidates.append((shape.area, shape, basis, anchor, local, clip_attributes))
    used, room_shapes = set(), []
    for _, shape, basis, anchor, local, clip_attributes in sorted(candidates, key=lambda item: item[0]):
        if anchor.id in used or any(shape.equals(previous) for previous in room_shapes):
            continue
        # Overlapping non-nested proposals cannot assign a reliable enclosure.
        if any(shape.intersection(previous).area > .001 and not shape.covers(previous) and not previous.covers(shape) for previous in room_shapes):
            scene.warnings.append('Overlapping room boundaries remain unresolved')
            continue
        used.add(anchor.id)
        room_shapes.append(shape)
        boundary = Fact(id=object_id('pdf-boundary', 'boundary', list(shape.bounds), shape.wkt), category='boundary',
                        bbox=list(shape.bounds), polygon=[list(point) for point in shape.exterior.coords],
                        label='Original PDF enclosure', method='vector', reader='native-pdf-boundary', evidence_ids=['page'],
                        attributes={'boundary_basis': basis, **clip_attributes})
        if not any(fact.id == boundary.id for fact in scene.objects):
            scene.objects.append(boundary)
        quantities, attributes = {}, {'boundary_basis': basis}
        printed = [(fact, match) for fact in local for match in areas(fact.label)]
        if len(printed) == 1:
            area = float(printed[0][1][1].replace(',', '.'))
            quantities['m2'] = area if printed[0][1][2].lower().startswith('m') else area / 10.76391041671
            attributes['quantity_basis'] = 'Explicit unit-bearing area printed inside the selected enclosure'
            attributes['area_basis'] = printed_area_basis(printed[0][0].label)
        elif printed:
            attributes['quantity_ambiguous'] = True
        label = _name(local, anchor)
        if OUTDOOR.search(label):
            attributes['outdoor'] = True
        elif ROOM_NAME.fullmatch(normalized(label)):
            attributes['outdoor'] = False
        number = ROOM_NUMBER.fullmatch(normalized(anchor.label))
        scene.objects.append(Fact(id=object_id('pdf-room', 'room', list(shape.bounds), anchor.label), category='room',
                                  bbox=list(shape.bounds), polygon=[list(point) for point in shape.exterior.coords],
                                  label=label, number=number[1] if number else '', quantities=quantities,
                                  method='printed' if quantities else 'vector', reader='native-pdf-room',
                                  evidence_ids=[boundary.id, *(fact.id for fact in local)], attributes=attributes))
    if numbered or named:
        scene.coverage.append(Coverage(category='room', status='partial', reader='native-pdf-room',
                                       reason='Explicit labelled enclosures only; unlabeled or open spaces may be missing'))
        if any(fact.id not in used for fact in numbered):
            scene.warnings.append('Some printed room numbers lack an unambiguous closed boundary')
    _apartments(scene, spans, regions)


def _apartments(scene, spans, regions):
    rooms = [fact for fact in scene.objects if fact.category == 'room']
    anchors = [fact for fact in spans if APARTMENT.fullmatch(normalized(fact.label))]
    scopes = []
    for anchor in anchors:
        choices = [(shape.area, shape, basis, clip_attributes) for shape, basis, clip_attributes in regions if shape.covers(_center(anchor))
                   and sum(shape.covers(_center(other)) for other in anchors) == 1
                   and any(shape.covers(Polygon(room.polygon)) for room in rooms)]
        if not choices:
            continue
        _, shape, basis, clip_attributes = min(choices, key=lambda item: item[0])
        fact = Fact(id=object_id('pdf-scope', 'apartment', list(shape.bounds), anchor.label), category='apartment',
                    bbox=list(shape.bounds), polygon=[list(point) for point in shape.exterior.coords], label=anchor.label,
                    number=APARTMENT.fullmatch(normalized(anchor.label))[1], method='vector', reader='native-pdf-scope',
                    evidence_ids=[anchor.id, 'page'], attributes={'boundary_basis': basis, **clip_attributes})
        if not any(existing.id == fact.id for existing in scene.objects):
            scene.objects.append(fact)
            scopes.append((fact, shape))
    for room in rooms:
        parents = [fact.id for fact, shape in scopes if shape.covers(Polygon(room.polygon))]
        room.attributes['membership_unresolved'] = len(parents) != 1
        if len(parents) == 1:
            room.parent = parents[0]
    if anchors:
        scene.coverage.append(Coverage(category='apartment', status='partial', reader='native-pdf-scope',
                                       reason='Explicit labelled apartment enclosures only'))


def assign_membership(scene):
    rooms = [fact for fact in scene.objects if fact.category == 'room' and fact.polygon]
    apartments = [fact for fact in scene.objects if fact.category == 'apartment' and fact.polygon]
    for obj in scene.objects:
        if obj.method != 'detected' or obj.attributes.get('proposal_only'):
            continue
        geometry = box(*obj.bbox)
        parents = [room for room in rooms if Polygon(room.polygon).covers(geometry)]
        if len(parents) == 1:
            obj.parent = parents[0].id
            obj.attributes['membership_unresolved'] = False
            if 'outdoor' in parents[0].attributes:
                obj.attributes['outdoor'] = parents[0].attributes['outdoor']
        else:
            units = [unit for unit in apartments if Polygon(unit.polygon).covers(geometry)]
            obj.parent = units[0].id if len(units) == 1 and not parents else None
            obj.attributes['membership_unresolved'] = obj.parent is None
            if obj.category in ('door', 'doorway'):
                touched = [room.id for room in rooms if Polygon(room.polygon).intersects(geometry)]
                if 1 <= len(touched) <= 2:
                    obj.relations['opens_to'] = touched
    # These are positive geometric proposals, not proof of every room/opening.
    for relation in ('opens_to',):
        if any(relation in obj.relations for obj in scene.objects):
            scene.coverage.append(Coverage(category='relation:' + relation, status='partial', reader='native-pdf-membership',
                                           reason='Positive boundary-overlap proposals; not a complete opening inventory'))
