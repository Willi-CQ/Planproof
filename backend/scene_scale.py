"""Conservative, source-declared PDF paper scale; never independent calibration.

Only audited native text establishes a declaration. Physical PDF points and the
full MediaBox establish the stated paper format; crop/rotation affect neither
paper size nor area after the canonical transform determinant is removed.
"""
import json
import math
import re
import unicodedata

import pymupdf
from shapely.geometry import Polygon

from scene_contracts import Fact, object_id
from scene_geometry import transform

PAPER_MM = {'A0': (841, 1189), 'A1': (594, 841), 'A2': (420, 594),
            'A3': (297, 420), 'A4': (210, 297), 'A5': (148, 210)}
PAPER_TOLERANCE_MM = 1.0  # Fixed exporter rounding allowance, not a calibration.
SCALE = re.compile(r'\b(?:scale|massstab|maßstab|echelle|échelle|mittakaava)\s*[:=]?\s*1\s*:\s*([0-9]+(?:[.,][0-9]+)?)\b', re.I)
RATIO = re.compile(r'(?<![\d.,])1\s*:\s*([0-9]+(?:[.,][0-9]+)?)\b')
PAPER = re.compile(r'\b(?:paper(?:\s+size)?|format|papierformat|papier|sheet(?:\s+size)?|formaatti|arkkikoko)\s*[:=]?\s*(A[0-5])\b', re.I)
PAREN_PAPER = re.compile(r'\s*\(\s*(A[0-5])\s*\)', re.I)
NTS = re.compile(r'\b(?:n\.?\s*t\.?\s*s\.?|not\s+to\s+scale|do\s+not\s+scale|nicht\s+ma[ßs]+st[aä]blich|nicht\s+im\s+ma[ßs]+stab|sans\s+[eé]chelle|hors\s+[eé]chelle|ei\s+mittakaavassa)\b', re.I)
BOUNDARIES = {'explicit closed PDF path', 'closed face from explicit PDF line segments',
              'Explicit enclosing path split at complete PDF wall segments'}


def _text(fact):
    return ' '.join(unicodedata.normalize('NFKC', fact.label).split())


def _warning(scene, code):
    scene.warnings.append('Source-declared PDF scale unavailable: ' + code)


def declared_scale_areas(page, scene, spans):
    """Add deterministic geometric area only for a uniquely declared page scale."""
    if not getattr(page, 'pdf_bytes', b''):
        return
    eligible = [fact for fact in spans if fact.reader == 'native-pdf' and fact.method == 'printed'
                and not any(fact.attributes.get(key) for key in
                            ('ocr_proposal', 'source_clipped', 'text_truncated', 'evidence_invalidated'))]
    scales = [(fact, match) for fact in eligible for match in SCALE.finditer(_text(fact))]
    if not scales:
        return
    ratios = [match for fact in eligible for match in RATIO.finditer(_text(fact))]
    papers = [(fact, match[1]) for fact in eligible for match in PAPER.finditer(_text(fact))]
    for fact, scale_match in scales:
        position = scale_match.end()
        while (paper_match := PAREN_PAPER.match(_text(fact), position)) is not None:
            papers.append((fact, paper_match[1]))
            position = paper_match.end()
    if any(NTS.search(_text(fact)) for fact in eligible):
        _warning(scene, 'not_to_scale_disclaimer')
        return
    if len(scales) != 1 or len(ratios) != 1:
        _warning(scene, 'multiple_or_ambiguous_scale_declarations')
        return
    if len(papers) != 1:
        _warning(scene, 'missing_or_ambiguous_paper_declaration')
        return
    scale_text, scale_match = scales[0]
    paper_text, paper_declaration = papers[0]
    denominator = float(scale_match[1].replace(',', '.'))
    paper_format = paper_declaration.upper()
    if not math.isfinite(denominator) or denominator <= 0:
        _warning(scene, 'invalid_scale_denominator')
        return
    try:
        with pymupdf.open(stream=page.pdf_bytes, filetype='pdf') as doc:
            pdf = doc[page.page_index]
            unit_type, unit_value = doc.xref_get_key(pdf.xref, 'UserUnit')
            if unit_type != 'null' and (unit_type not in ('int', 'float') or float(unit_value) != 1):
                _warning(scene, 'unsupported_pdf_user_unit')
                return
            if doc.xref_get_key(pdf.xref, 'VP')[0] != 'null':
                _warning(scene, 'unsupported_pdf_viewport_scope')
                return
            media = pdf.mediabox
            width_pt, height_pt = float(media.width), float(media.height)
            if not all(math.isfinite(value) and value > 0 for value in (width_pt, height_pt)):
                _warning(scene, 'invalid_media_box')
                return
            actual_mm = sorted([width_pt * 25.4 / 72, height_pt * 25.4 / 72])
            if any(abs(actual - expected) > PAPER_TOLERANCE_MM
                   for actual, expected in zip(actual_mm, PAPER_MM[paper_format])):
                _warning(scene, 'declared_paper_media_box_mismatch')
                return
            matrix = transform(page, pdf)
            determinant = abs(matrix.a * matrix.d - matrix.b * matrix.c)
            if not math.isfinite(determinant) or determinant <= 0:
                _warning(scene, 'invalid_canonical_transform')
                return
            page_fact = next((fact for fact in scene.objects if fact.id == 'page' and fact.reader == 'source'), None)
            if page_fact is None:
                _warning(scene, 'missing_source_page_anchor')
                return
            page_fact.attributes.update({'pdf_media_box_width_pt': width_pt, 'pdf_media_box_height_pt': height_pt,
                                         'pdf_user_unit': 1.0, 'pdf_view_width_pt': float(pdf.rect.width),
                                         'pdf_view_height_pt': float(pdf.rect.height),
                                         'pdf_to_canonical_determinant': determinant})
    except (RuntimeError, ValueError, TypeError, OverflowError):
        _warning(scene, 'invalid_pdf_scale_geometry')
        return
    bbox = [min(scale_text.bbox[0], paper_text.bbox[0]), min(scale_text.bbox[1], paper_text.bbox[1]),
            max(scale_text.bbox[2], paper_text.bbox[2]), max(scale_text.bbox[3], paper_text.bbox[3])]
    anchor = Fact(id=object_id('pdf-scale', 'scale_anchor', bbox, scale_text.id + paper_text.id),
                  category='scale_anchor', bbox=bbox, label='Source-declared PDF scale and paper format',
                  method='printed', reader='native-pdf-scale', evidence_ids=list(dict.fromkeys(['page', scale_text.id, paper_text.id])),
                  attributes={'kind': 'source_declared_pdf_scale', 'denominator': denominator,
                              'paper_format': paper_format, 'media_box_width_pt': width_pt,
                              'media_box_height_pt': height_pt, 'user_unit': 1.0,
                              'pdf_to_canonical_determinant': determinant,
                              'scale_text_id': scale_text.id, 'paper_text_id': paper_text.id,
                              'paper_tolerance_mm': PAPER_TOLERANCE_MM})
    scene.objects.append(anchor)
    scene.warnings.append('PDF geometric areas use source-declared scale and matching paper format; not independently calibrated')
    by_id = {fact.id: fact for fact in scene.objects}
    metres_per_point = denominator * .0254 / 72
    for room in scene.objects:
        if room.category != 'room' or room.quantities or not room.polygon or room.attributes.get('quantity_ambiguous'):
            continue
        shape = Polygon(room.polygon)
        if not shape.is_valid or shape.interiors or not 16 < shape.area < page.width * page.height * .98:
            continue
        if any(not math.isfinite(value) for point in room.polygon for value in point):
            continue
        if any(not (0 <= x <= page.width and 0 <= y <= page.height) for x, y in room.polygon):
            continue
        boundaries = [by_id[identity] for identity in room.evidence_ids if identity in by_id
                      and by_id[identity].category == 'boundary'
                      and by_id[identity].reader == 'native-pdf-boundary'
                      and by_id[identity].attributes.get('boundary_basis') in BOUNDARIES
                      and by_id[identity].polygon and Polygon(by_id[identity].polygon).equals(shape)]
        if len(boundaries) != 1:
            continue
        value = shape.area / determinant * metres_per_point ** 2
        if not math.isfinite(value) or value <= 0:
            continue
        room.quantities['m2'] = value
        room.method = 'geometry'
        room.attributes.update({'area_basis': 'derived', 'scale_source': 'source_declared_scale',
                                'scale_anchor_id': anchor.id,
                                'quantity_basis': 'Closed visible source polygon area times source-declared PDF paper scale squared',
                                'area_derivation': json.dumps({'kind': 'source_declared_pdf_scale',
                                    'scale_anchor_id': anchor.id, 'boundary_id': boundaries[0].id,
                                    'polygon_area_px2': shape.area, 'pdf_to_canonical_determinant': determinant,
                                    'denominator': denominator, 'metres_per_pdf_point': metres_per_point,
                                    'result_m2': value}, sort_keys=True, separators=(',', ':'))})
        room.evidence_ids = list(dict.fromkeys([*room.evidence_ids, anchor.id, scale_text.id, paper_text.id]))
