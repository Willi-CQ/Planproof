"""Synthetic source-only PDF scale regressions; remote execution only."""
from hashlib import sha256
from dataclasses import replace
import json

import pymupdf
import pytest

from app import Page
from scene_geometry import BOUNDARY_LIMITS, _path_rings, boundary_regions
from scene_readers import build_scene, recipe


def scaled_pdf(rotation=0, crop=True, scale='Scale 1:100', paper='Format A3',
               size=(297, 420), unit=None, hidden=False, kind='closed', printed=None):
    with pymupdf.open() as doc:
        pdf = doc.new_page(width=size[0] * 72 / 25.4, height=size[1] * 72 / 25.4)
        if kind in ('closed', 'clip_scope', 'clip_contained', 'clip_intersect'):
            pdf.draw_rect([80, 80, 280, 230], color=(0, 0, 0))
            if kind == 'clip_scope':
                content = pdf.get_contents()[-1]
                doc.update_stream(content, b'q 0 0 50 50 re W n\n' + doc.xref_stream(content) + b'\nQ')
            elif kind in ('clip_contained', 'clip_intersect'):
                content = pdf.get_contents()[-1]
                width = 220 if kind == 'clip_contained' else 110
                clip = f'q 70 {pdf.mediabox.height - 240} {width} 170 re W n\n'.encode('ascii')
                doc.update_stream(content, clip + doc.xref_stream(content) + b'\nQ')
        elif kind == 'filled':
            shape = pdf.new_shape()
            shape.draw_polyline([(80, 80), (280, 80), (280, 230), (80, 230)])
            shape.finish(color=None, fill=(.9, .9, .9), closePath=False)
            shape.commit()
        elif kind == 'clipped':
            pdf.draw_rect([0, 80, 280, 230], color=(0, 0, 0))
        elif kind == 'hole':
            shape = pdf.new_shape()
            shape.draw_rect([80, 80, 280, 230])
            shape.draw_rect([190, 160, 240, 190])
            shape.finish(color=(0, 0, 0), fill=(.8, .8, .8), even_odd=True)
            shape.commit()
        elif kind == 'curved':
            pdf.draw_oval([80, 80, 280, 230], color=(0, 0, 0))
        elif kind == 'open':
            for first, last in [((80, 80), (280, 80)), ((280, 80), (280, 230)), ((280, 230), (80, 230))]:
                pdf.draw_line(first, last)
        pdf.insert_text((110, 120), '1.01')
        pdf.insert_text((110, 140), 'Office')
        if printed:
            pdf.insert_text((110, 160), printed)
        if scale:
            pdf.insert_text((60, 300), scale, render_mode=3 if hidden else 0)
        if paper:
            pdf.insert_text((60, 320), paper)
        if unit is not None:
            doc.xref_set_key(pdf.xref, 'UserUnit', str(unit))
        if crop:
            pdf.set_cropbox(pymupdf.Rect(10, 20, pdf.mediabox.width - 10, pdf.mediabox.height - 20))
        pdf.set_rotation(rotation)
        raw = doc.tobytes()
        raster = pdf.get_pixmap()
        return Page(raster.tobytes('png'), {}, raster.width, raster.height,
                    sha256(raw).hexdigest(), sha256(raster.samples).hexdigest(), pdf_bytes=raw)


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
@pytest.mark.parametrize('size', [(297, 420), (420, 297)])
def test_source_declared_area_removes_original_rotation_crop_and_pixel_rounding(rotation, size):
    page = scaled_pdf(rotation=rotation, size=size)
    result = build_scene(page, 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    anchor = next(fact for fact in result.objects if fact.category == 'scale_anchor')
    source = next(fact for fact in result.objects if fact.id == 'page')
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (100 * .0254 / 72) ** 2, rel=1e-6)
    assert room.method == 'geometry' and room.attributes['area_basis'] == 'derived'
    derivation = json.loads(room.attributes['area_derivation'])
    assert len(room.attributes['area_derivation']) <= 4096
    assert derivation['scale_anchor_id'] == anchor.id and derivation['kind'] == 'source_declared_pdf_scale'
    assert anchor.attributes['paper_format'] == 'A3' and anchor.attributes['user_unit'] == 1
    assert source.attributes['pdf_media_box_width_pt'] == pytest.approx(size[0] * 72 / 25.4)
    assert source.attributes['pdf_to_canonical_determinant'] == pytest.approx(
        page.width * page.height / source.attributes['pdf_view_width_pt'] / source.attributes['pdf_view_height_pt'])
    assert {anchor.id, anchor.attributes['scale_text_id'], anchor.attributes['paper_text_id'], derivation['boundary_id']} <= set(room.evidence_ids)
    assert any('not independently calibrated' in warning for warning in result.warnings)
    assert next(row for row in result.coverage if row.category == 'room').status == 'partial'


@pytest.mark.parametrize('paper,size', [('A0', (841, 1189)), ('A1', (594, 841)), ('A2', (420, 594)),
                                      ('A3', (297, 420)), ('A4', (210, 297)), ('A5', (148, 210))])
def test_all_supported_iso_paper_formats_use_physical_media_box(paper, size):
    result = build_scene(scaled_pdf(paper='Paper ' + paper, size=size, scale='Scale 1:50', unit=1), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (50 * .0254 / 72) ** 2, rel=1e-6)


@pytest.mark.parametrize('declaration,paper,size,denominator', [
    ('Scale 1:200 (A4)', 'A4', (210, 297), 200),
    ('Massstab 1:50 (A2)', 'A2', (420, 594), 50),
])
def test_labelled_scale_parenthesis_is_explicit_paper_declaration(declaration, paper, size, denominator):
    result = build_scene(scaled_pdf(scale=declaration, paper=None, size=size), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    anchor = next(fact for fact in result.objects if fact.category == 'scale_anchor')
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (denominator * .0254 / 72) ** 2, rel=1e-6)
    assert anchor.attributes['paper_format'] == paper
    assert anchor.attributes['paper_text_id'] == anchor.attributes['scale_text_id']


@pytest.mark.parametrize('scale,paper,reason', [
    ('Scale 1:100 (A4)', None, 'declared_paper_media_box_mismatch'),
    ('Scale 1:100 (A3)', 'Format A4', 'missing_or_ambiguous_paper_declaration'),
    ('Scale 1:100 (A3)', 'Format A3', 'missing_or_ambiguous_paper_declaration'),
    ('Scale 1:100 (A3) (A4)', None, 'missing_or_ambiguous_paper_declaration'),
    ('Scale 1:100 A3', None, 'missing_or_ambiguous_paper_declaration'),
    ('Scale 1:100 (A3) NTS', None, 'not_to_scale_disclaimer'),
])
def test_scale_parenthesis_does_not_relax_paper_or_uniqueness_guards(scale, paper, reason):
    result = build_scene(scaled_pdf(scale=scale, paper=paper), 0, recipe())
    assert not any(fact.quantities for fact in result.objects if fact.category == 'room')
    assert any(reason in warning for warning in result.warnings)


@pytest.mark.parametrize('options,reason', [
    ({'paper': 'Format A4'}, 'declared_paper_media_box_mismatch'),
    ({'paper': 'A3'}, 'missing_or_ambiguous_paper_declaration'),
    ({'paper': None}, 'missing_or_ambiguous_paper_declaration'),
    ({'scale': 'Scale 1:100 Detail 1:20'}, 'multiple_or_ambiguous_scale_declarations'),
    ({'scale': 'Scale 1:100 Scale 1:100'}, 'multiple_or_ambiguous_scale_declarations'),
    ({'scale': 'Scale 1:100 NTS'}, 'not_to_scale_disclaimer'),
    ({'scale': 'Scale 1:100 N.T.S.'}, 'not_to_scale_disclaimer'),
    ({'scale': 'Scale 1:100 Do not scale'}, 'not_to_scale_disclaimer'),
    ({'unit': 2}, 'unsupported_pdf_user_unit'),
])
def test_unsupported_declared_scale_is_explicit_refusal(options, reason):
    result = build_scene(scaled_pdf(**options), 0, recipe())
    assert not any(fact.quantities for fact in result.objects if fact.category == 'room')
    assert any(reason in warning for warning in result.warnings)
    assert not any(fact.category == 'scale_anchor' for fact in result.objects)


@pytest.mark.parametrize('options', [{'scale': None}, {'hidden': True}])
def test_missing_or_hidden_scale_never_establishes_metric_area(options):
    result = build_scene(scaled_pdf(**options), 0, recipe())
    assert not any(fact.quantities for fact in result.objects if fact.category == 'room')
    assert not any(fact.category == 'scale_anchor' for fact in result.objects)


@pytest.mark.parametrize('kind', ['clipped', 'clip_scope', 'clip_intersect', 'hole', 'curved', 'open'])
def test_scale_does_not_repair_unsupported_boundaries(kind):
    result = build_scene(scaled_pdf(kind=kind), 0, recipe())
    assert not any(fact.quantities for fact in result.objects if fact.category == 'room')


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
@pytest.mark.parametrize('kind', ['closed', 'clip_contained'])
def test_crop_clip_and_content_clip_accept_only_wholly_contained_original_paths(rotation, kind):
    page = scaled_pdf(rotation=rotation, kind=kind)
    result = build_scene(page, 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    boundary = next(fact for fact in result.objects if fact.category == 'boundary' and fact.id in room.evidence_ids)
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (100 * .0254 / 72) ** 2, rel=1e-6)
    assert boundary.attributes['boundary_basis'] == 'explicit closed PDF path'
    assert 'contained in every active' in boundary.attributes['clip_containment']
    clip_bounds = json.loads(boundary.attributes['clip_bounds_json'])
    assert len(clip_bounds) >= (2 if kind == 'clip_contained' else 1)
    assert all(len(row['bbox']) == 4 and isinstance(row['level'], int) for row in clip_bounds)


def test_clip_bounds_do_not_replace_unknown_curved_or_holed_clip_geometry():
    from scene_geometry import _clip_shape
    rectangle = ('re', pymupdf.Rect(0, 0, 500, 500), 1)
    hole = ('re', pymupdf.Rect(200, 200, 300, 300), -1)
    curved = ('c', pymupdf.Point(0, 0), pymupdf.Point(10, 30), pymupdf.Point(30, 10), pymupdf.Point(50, 50))
    assert _clip_shape({'items': [rectangle, hole], 'scissor': pymupdf.Rect(0, 0, 500, 500)}, pymupdf.Matrix(1, 1)) is None
    assert _clip_shape({'items': [curved], 'scissor': pymupdf.Rect(0, 0, 500, 500)}, pymupdf.Matrix(1, 1)) is None


def test_real_pdf_fill_implicitly_closes_without_inventing_a_stroked_side():
    result = build_scene(scaled_pdf(kind='filled'), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (100 * .0254 / 72) ** 2, rel=1e-6)


def test_ocr_only_scale_is_not_a_native_paper_calibration():
    from scene_contracts import DrawingScene, Fact
    from scene_scale import declared_scale_areas
    page = scaled_pdf(scale=None)
    scene = DrawingScene(key='synthetic', source_sha256=page.source_sha256, raster_sha256=page.raster_sha256,
                         page_index=0, width=page.width, height=page.height, recipe={})
    spans = [Fact(id='ocr', category='text', bbox=[10, 10, 200, 30], label='Scale 1:100 Format A3',
                  method='printed', reader='local-ocr', evidence_ids=['page'], attributes={'ocr_proposal': True})]
    declared_scale_areas(page, scene, spans)
    assert not scene.objects


@pytest.mark.parametrize('printed,basis', [('12.5 m2', 'generic'), ('Net floor area 12.5 m2', 'net'),
                                          ('Gross floor area 12.5 m2', 'gross')])
def test_printed_measurement_basis_is_explicit_and_never_overwritten_by_scale(printed, basis):
    result = build_scene(scaled_pdf(printed=printed), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert room.quantities['m2'] == 12.5 and room.method == 'printed'
    assert room.attributes['area_basis'] == basis and 'area_derivation' not in room.attributes


@pytest.mark.parametrize('resource', ['segments', 'faces'])
def test_explicit_room_survives_only_polygonization_fallback_budget(resource, monkeypatch):
    import scene_geometry
    original_open = scene_geometry.pymupdf.open
    page = scaled_pdf()
    if resource == 'faces':
        from shapely.geometry import Polygon
        monkeypatch.setattr(scene_geometry, 'polygonize', lambda *unused: [Polygon([(1, 1), (2, 1), (2, 2), (1, 2)])] * (BOUNDARY_LIMITS['faces'] + 1))
    else:
        class PDFProxy:
            def __init__(self, pdf):
                self.pdf = pdf
            def __getattr__(self, key):
                return getattr(self.pdf, key)
            def get_drawings(self, **kwargs):
                paths = self.pdf.get_drawings(**kwargs)
                paths.append({'type': 's', 'stroke_opacity': 1, 'closePath': False,
                              'items': [('l', pymupdf.Point(400, 400), pymupdf.Point(450, 400))] * (BOUNDARY_LIMITS['segments'] + 1)})
                return paths
        class DocumentProxy:
            def __init__(self, *args, **kwargs):
                self.doc = original_open(*args, **kwargs)
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                self.doc.close()
            def __getitem__(self, index):
                return PDFProxy(self.doc[index])
            def __getattr__(self, key):
                return getattr(self.doc, key)
        monkeypatch.setattr(scene_geometry.pymupdf, 'open', DocumentProxy)
    # Supply one open segment for the face fallback: PDF rect operators themselves
    # are preserved explicit shapes, rather than line-polygonization input.
    if resource == 'faces':
        with original_open(stream=page.pdf_bytes, filetype='pdf') as doc:
            doc[0].draw_line((400, 400), (450, 400))
            raw = doc.tobytes()
            raster = doc[0].get_pixmap()
        page = replace(page, png=raster.tobytes('png'), pdf_bytes=raw, source_sha256=sha256(raw).hexdigest(),
                       raster_sha256=sha256(raster.samples).hexdigest())
    regions = boundary_regions(page)
    assert any(region['boundary_basis'] == 'explicit closed PDF path' for region in regions)
    assert regions.diagnostics[0]['resource'] == resource
    result = build_scene(page, 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert room.quantities['m2'] == pytest.approx(200 * 150 * (100 * .0254 / 72) ** 2, rel=1e-6)
    assert any('explicit paths retained' in warning for warning in result.warnings)
    assert all(row.status != 'searched' for row in result.coverage if row.category == 'room')


def test_filled_disconnected_subpaths_implicitly_close_but_open_strokes_do_not():
    items = [('l', pymupdf.Point(*a), pymupdf.Point(*b)) for a, b in
             [((0, 0), (20, 0)), ((20, 0), (20, 20)), ((20, 20), (0, 20)),
              ((30, 0), (50, 0)), ((50, 0), (50, 20)), ((50, 20), (30, 20))]]
    assert len(_path_rings({'type': 'f', 'items': items, 'closePath': False})) == 2
    assert _path_rings({'type': 's', 'items': items, 'closePath': False}) == []
