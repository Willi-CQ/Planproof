"""Native-source and optional OCR invariants; execute on remote workers only."""
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pymupdf
import pytest

from app import Page
from scene_contracts import DrawingScene, Fact
from scene_geometry import BOUNDARY_LIMITS, BoundaryBudgetExceeded, boundary_regions
from scene_native_rooms import assign_membership
from scene_ocr import read as read_ocr, recipe as ocr_recipe
from scene_query import MissingEvidence, QueryPlan, execute
from scene_readers import build_scene, recipe


def pdf_page(draw, rotate=0, crop=None):
    with pymupdf.open() as doc:
        pdf = doc.new_page(width=300, height=240)
        draw(pdf)
        if crop:
            pdf.set_cropbox(crop)
        pdf.set_rotation(rotate)
        raw = doc.tobytes()
        raster = pdf.get_pixmap()
        return Page(raster.tobytes('png'), {}, raster.width, raster.height,
                    sha256(raw).hexdigest(), sha256(raster.samples).hexdigest(), pdf_bytes=raw)


def printed_room(pdf):
    pdf.draw_rect([20, 30, 200, 200], color=(0, 0, 0), width=.8)
    pdf.insert_text((50, 80), '2.09')
    pdf.insert_text((50, 100), 'Reduit')
    pdf.insert_text((50, 120), '12.5 m2')


def numbered_area(number):
    return QueryPlan.model_validate({'queries': {'q': {'operation': 'sum', 'selection': {'category': 'room', 'number': number},
                                                      'quantity': 'm2'}}, 'unit': 'm2'})


def test_outline_only_room_has_printed_quantity_and_original_boundary():
    page = pdf_page(printed_room)
    assert not page.vector_regions  # No cached legacy fill-path proposals.
    result = build_scene(page, 0, recipe())
    rooms = [fact for fact in result.objects if fact.category == 'room']
    assert len(rooms) == 1
    assert rooms[0].number == '2.09' and rooms[0].label == 'Reduit'
    assert execute(result, numbered_area('2.09'))['value'] == 12.5
    assert any(fact.category == 'boundary' and fact.id in rooms[0].evidence_ids for fact in result.objects)
    assert next(row for row in result.coverage if row.category == 'room').status == 'partial'


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_outline_room_survives_rotation_and_crop_in_original_frame(rotation):
    page = pdf_page(printed_room, rotate=rotation, crop=pymupdf.Rect(10, 20, 270, 220))
    result = build_scene(page, 0, recipe())
    assert execute(result, numbered_area('2.09'))['value'] == 12.5
    for fact in result.objects:
        assert 0 <= fact.bbox[0] < fact.bbox[2] <= page.width
        assert 0 <= fact.bbox[1] < fact.bbox[3] <= page.height
    assert result.source_sha256 == page.source_sha256


def test_compound_disjoint_stroke_paths_produce_two_distinct_rooms():
    def draw(pdf):
        shape = pdf.new_shape()
        shape.draw_rect([10, 20, 130, 210])
        shape.draw_rect([160, 20, 290, 210])
        shape.finish(color=(0, 0, 0), width=.8)
        shape.commit()
        for x, number, name, area in [(35, '1.01', 'Office', '18 m2'), (180, '1.02', 'Kitchen', '24 m2')]:
            pdf.insert_text((x, 70), number)
            pdf.insert_text((x, 90), name)
            pdf.insert_text((x, 110), area)
    page = pdf_page(draw)
    result = build_scene(page, 0, recipe())
    assert execute(result, numbered_area('1.01'))['value'] == 18
    assert execute(result, numbered_area('1.02'))['value'] == 24
    assert len([fact for fact in result.objects if fact.category == 'room']) == 2


def test_concave_outline_keeps_actual_polygon_and_no_invented_scale():
    def draw(pdf):
        shape = pdf.new_shape()
        shape.draw_polyline([(20, 20), (250, 20), (250, 100), (120, 100), (120, 210), (20, 210), (20, 20)])
        shape.finish(color=(0, 0, 0), width=.8)
        shape.commit()
        pdf.insert_text((45, 60), '1.01')
        pdf.insert_text((45, 80), 'Office')
    result = build_scene(pdf_page(draw), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert len(room.polygon) >= 7 and not room.quantities
    with pytest.raises(MissingEvidence):
        execute(result, numbered_area('1.01'))


def test_open_outline_does_not_invent_closure_or_room_area():
    def draw(pdf):
        for first, last in [((20, 20), (250, 20)), ((250, 20), (250, 210)), ((250, 210), (20, 210))]:
            pdf.draw_line(first, last)
        pdf.insert_text((60, 80), '1.01')
        pdf.insert_text((60, 100), 'Office')
        pdf.insert_text((60, 120), '18 m2')
    result = build_scene(pdf_page(draw), 0, recipe())
    assert not any(fact.category == 'room' for fact in result.objects)


def test_holed_compound_path_is_not_filled_as_a_solid_room():
    def draw(pdf):
        shape = pdf.new_shape()
        shape.draw_rect([10, 20, 290, 220])
        shape.draw_rect([100, 90, 180, 150])
        shape.finish(color=(0, 0, 0), fill=(.9, .9, .9), even_odd=True)
        shape.commit()
    page = pdf_page(draw)
    regions = boundary_regions(page)
    assert regions == []


def test_two_printed_quantities_in_one_room_remain_ambiguous():
    def draw(pdf):
        printed_room(pdf)
        pdf.insert_text((50, 145), '14.0 m2')
    result = build_scene(pdf_page(draw), 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    assert not room.quantities and room.attributes['quantity_ambiguous']
    with pytest.raises(MissingEvidence):
        execute(result, numbered_area('2.09'))


def test_split_pdf_numeric_and_unit_spans_form_one_printed_quantity():
    def draw(pdf):
        pdf.draw_rect([20, 30, 200, 200], color=(0, 0, 0), width=.8)
        pdf.insert_text((50, 80), '2.09')
        pdf.insert_text((50, 100), 'Reduit')
        pdf.insert_text((50, 120), '12.5')
        pdf.insert_text((76, 120), 'm2')
    result = build_scene(pdf_page(draw), 0, recipe())
    assert execute(result, numbered_area('2.09'))['value'] == 12.5
    assert any(fact.label == '12.5 m2' for fact in result.objects)


def test_distant_unit_does_not_convert_a_room_number_into_area():
    def draw(pdf):
        pdf.draw_rect([20, 30, 280, 210], color=(0, 0, 0), width=.8)
        pdf.insert_text((50, 80), '2.09')
        pdf.insert_text((50, 100), 'Reduit')
        pdf.insert_text((50, 120), '12.5')
        pdf.insert_text((230, 120), 'm2')
    result = build_scene(pdf_page(draw), 0, recipe())
    assert not any(fact.quantities for fact in result.objects if fact.category == 'room')


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_native_words_preserve_tight_region_reading_across_same_baseline_gaps_and_frames(rotation):
    def draw(pdf):
        pdf.draw_rect([20, 30, 260, 210], color=(0, 0, 0), width=.8)
        writer = pymupdf.TextWriter(pdf.rect)
        writer.append((50, 80), '2.09')
        writer.append((180, 80), 'NOTES')
        writer.write_text(pdf)
        pdf.insert_text((50, 105), 'Reduit')
        pdf.insert_text((50, 130), '12.5')
        pdf.insert_text((76, 130), 'm2')
    page = pdf_page(draw, rotate=rotation, crop=pymupdf.Rect(10, 20, 270, 220))
    result = build_scene(page, 0, recipe())
    words = [fact for fact in result.objects if fact.category == 'text_word']
    token = next(fact for fact in words if fact.label == '2.09')
    other = next(fact for fact in words if fact.label == 'NOTES')
    assert token.id != other.id and token.evidence_ids[-1] == 'page'
    parent = next(fact for fact in result.objects if fact.id == token.attributes['source_span_id'])
    assert parent.category == 'text' and parent.id in token.evidence_ids
    region = [value * 1000 / (page.width if index % 2 == 0 else page.height) for index, value in enumerate(token.bbox)]
    region = [max(0, region[0] - .1), max(0, region[1] - .1), min(1000, region[2] + .1), min(1000, region[3] + .1)]
    plan = QueryPlan.model_validate({'queries': {'q': {'operation': 'select', 'selection': {
        'category': 'text_word', 'ids': [token.id], 'normalized_bbox': region}}}, 'unit': 'text'})
    calculation = execute(result, plan)
    assert calculation['value'] == '2.09' and other.id not in calculation['object_ids']
    assert execute(result, numbered_area('2.09'))['value'] == 12.5
    assert any(fact.category == 'text' and fact.label == '12.5 m2' for fact in result.objects)
    assert next(row for row in result.coverage if row.category == 'text_word').status == 'partial'
    assert result.source_sha256 == page.source_sha256


def test_multiple_room_numbers_inside_one_boundary_do_not_get_shared_quantity():
    def draw(pdf):
        printed_room(pdf)
        pdf.insert_text((120, 150), '2.10')
    result = build_scene(pdf_page(draw), 0, recipe())
    assert not any(fact.category == 'room' for fact in result.objects)


def test_fixture_membership_refuses_overlap_and_records_boundary_proposals():
    result = DrawingScene(key='fixture', source_sha256='source', raster_sha256='raster', page_index=0,
                          width=100, height=100, recipe={}, objects=[
                              Fact(id='left', category='room', bbox=[0, 0, 50, 100], polygon=[[0, 0], [50, 0], [50, 100], [0, 100]], reader='fixture', method='vector'),
                              Fact(id='right', category='room', bbox=[50, 0, 100, 100], polygon=[[50, 0], [100, 0], [100, 100], [50, 100]], reader='fixture', method='vector'),
                              Fact(id='door', category='door', bbox=[45, 40, 55, 55], reader='fixture', method='detected'),
                              Fact(id='sink', category='sink', bbox=[10, 10, 20, 20], reader='fixture', method='detected')])
    assign_membership(result)
    door = next(fact for fact in result.objects if fact.id == 'door')
    sink = next(fact for fact in result.objects if fact.id == 'sink')
    assert door.parent is None and door.attributes['membership_unresolved']
    assert door.relations['opens_to'] == ['left', 'right']
    assert sink.parent == 'left' and not sink.attributes['membership_unresolved']
    assert next(row for row in result.coverage if row.category == 'relation:opens_to').status == 'partial'


def image_page():
    stream = BytesIO()
    Image.new('RGB', (300, 200), 'white').save(stream, format='PNG')
    return Page(stream.getvalue(), {}, 300, 200, 'source', 'raster')


def ocr_capsule(tmp_path):
    executable = tmp_path / 'tesseract'
    executable.write_bytes(b'not executable; injected runner only')
    data = tmp_path / 'tessdata'
    data.mkdir()
    language = data / 'eng.traineddata'
    language.write_bytes(b'synthetic resource for hash checks')
    body = {'task': 'drawing-ocr-v1', 'engine': 'tesseract', 'executable': 'tesseract', 'languages': ['eng'],
            'files': {'tesseract': sha256(executable.read_bytes()).hexdigest(),
                      'tessdata/eng.traineddata': sha256(language.read_bytes()).hexdigest()}}
    (tmp_path / 'capsule.json').write_text(json.dumps(body))
    return tmp_path


def tsv(text='Office', confidence='96', x='20', y='30', width='45', height='12'):
    return 'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n' + \
           f'5\t1\t1\t1\t1\t1\t{x}\t{y}\t{width}\t{height}\t{confidence}\t{text}\n'


def test_ocr_is_explicitly_disabled_without_capsule(monkeypatch):
    monkeypatch.delenv('PLANPROOF_SCENE_OCR_CAPSULE', raising=False)
    def forbidden(*args, **kwargs):
        pytest.fail('Disabled OCR invoked executable')
    assert read_ocr(image_page(), runner=forbidden)['status'] == 'disabled'


def test_pinned_ocr_is_source_bound_partial_and_does_not_inherit_credentials(tmp_path, monkeypatch):
    capsule = ocr_capsule(tmp_path)
    monkeypatch.setenv('GEMINI_API_KEY', 'synthetic credential')
    def runner(command, **kwargs):
        assert command[0] == str(capsule / 'tesseract')
        assert 'GEMINI_API_KEY' not in kwargs['env']
        assert kwargs['timeout'] == 30 and kwargs.get('shell') is None
        assert command[-2:] == ['-c', 'tessedit_create_tsv=1']
        assert ['-c', 'tessedit_create_txt=0'] == command[-4:-2]
        assert 'tsv' not in command  # No unpinned tessdata/configs/tsv dependency.
        return SimpleNamespace(returncode=0, stdout=tsv())
    result = read_ocr(image_page(), capsule, runner)
    assert result['status'] == 'partial' and result['source_sha256'] == 'source'
    assert result['raster_sha256'] == 'raster' and result['lines'][0]['text'] == 'Office'
    assert result['lines'][0]['bbox'] == pytest.approx([20 / 300 * 1000, 150, 65 / 300 * 1000, 210])
    assert ocr_recipe(capsule)['enabled']


def test_ocr_changed_resource_invalidates_recipe_and_never_executes(tmp_path):
    capsule = ocr_capsule(tmp_path)
    original = ocr_recipe(capsule)
    (capsule / 'tessdata/eng.traineddata').write_bytes(b'changed')
    def forbidden(*args, **kwargs):
        pytest.fail('Unverified OCR resource executed')
    assert read_ocr(image_page(), capsule, forbidden)['status'] == 'unavailable'
    assert ocr_recipe(capsule) != original


def test_non_object_ocr_capsule_is_unavailable_instead_of_crashing(tmp_path):
    (tmp_path / 'capsule.json').write_text('[]')
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid OCR capsule invoked executable')
    assert read_ocr(image_page(), tmp_path, forbidden)['status'] == 'unavailable'
    assert ocr_recipe(tmp_path)['status'] == 'unavailable'


@pytest.mark.parametrize('output', ['OFFICE\nROOM 2.09\n24 m2\n', '', 'level\ttext\n5\tOFFICE\n'])
def test_plain_text_or_incomplete_ocr_header_is_sanitized_protocol_failure(tmp_path, output):
    capsule = ocr_capsule(tmp_path)
    result = read_ocr(image_page(), capsule, lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output))
    assert result['status'] == 'unavailable' and result['lines'] == []
    assert result['error_type'] == 'OCRProtocolError'
    assert result['reason'] == 'Local OCR protocol unavailable: required TSV header missing'
    assert 'OFFICE' not in result['reason']


def test_truncated_ocr_row_is_protocol_failure_not_a_partial_inventory(tmp_path):
    capsule = ocr_capsule(tmp_path)
    output = tsv().splitlines()[0] + '\n5\t1\n'
    result = read_ocr(image_page(), capsule, lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output))
    assert result['status'] == 'unavailable' and result['lines'] == []
    assert result['error_type'] == 'OCRProtocolError'
    assert result['reason'] == 'Local OCR protocol unavailable: malformed TSV row'


@pytest.mark.parametrize('output', [tsv(confidence='15'), tsv(x='-3'), tsv(width='400')])
def test_ocr_low_confidence_or_out_of_source_output_never_claims_complete(tmp_path, output):
    capsule = ocr_capsule(tmp_path)
    result = read_ocr(image_page(), capsule, lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output))
    assert result['status'] in ('partial', 'unavailable')
    assert result['lines'] == []


def test_ocr_does_not_establish_zero_or_complete_text_inventory(tmp_path, monkeypatch):
    capsule = ocr_capsule(tmp_path)
    monkeypatch.setenv('PLANPROOF_SCENE_OCR_CAPSULE', str(capsule))
    monkeypatch.setattr('scene_ocr.subprocess.run', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=tsv()))
    result = build_scene(image_page(), 0, recipe())
    text = next(fact for fact in result.objects if fact.category == 'text')
    assert text.attributes['ocr_proposal'] and text.evidence_ids == ['page']
    assert all(row.status != 'searched' for row in result.coverage if row.category == 'text')
    assert not any(row.category == 'room' and row.status == 'searched' for row in result.coverage)


def test_apartment_label_and_room_enclosure_create_transitive_membership():
    def draw(pdf):
        pdf.draw_rect([10, 10, 290, 230], color=(.8, 0, 0))
        pdf.draw_rect([30, 50, 250, 210], color=(0, 0, 0))
        pdf.insert_text((35, 35), 'App. B')
        pdf.insert_text((60, 95), '1.01')
        pdf.insert_text((60, 115), 'Kitchen')
        pdf.insert_text((60, 135), '24 m2')
    page = pdf_page(draw)
    result = build_scene(page, 0, recipe())
    room = next(fact for fact in result.objects if fact.category == 'room')
    apartment = next(fact for fact in result.objects if fact.category == 'apartment')
    assert apartment.number == 'B' and room.parent == apartment.id
    assert not room.attributes['membership_unresolved']


def test_native_cache_recipe_includes_ocr_and_boundary_implementation(monkeypatch):
    monkeypatch.delenv('PLANPROOF_SCENE_OCR_CAPSULE', raising=False)
    original = recipe()
    assert original['reader'] == 'scene-readers-2' and original['ocr'] == {'enabled': False}
    monkeypatch.setenv('PLANPROOF_SCENE_OCR_CAPSULE', '/missing/explicit-capsule')
    assert recipe() != original


@pytest.mark.parametrize('resource', ['paths', 'segments', 'faces'])
def test_native_boundary_budget_refusal_identifies_fixed_limit_and_observed_count(resource, monkeypatch):
    import scene_geometry
    from shapely.geometry import Polygon
    observed = BOUNDARY_LIMITS[resource] + 1
    path = {'type': 's', 'stroke_opacity': 1, 'closePath': False,
            'items': [('l', pymupdf.Point(1, 1), pymupdf.Point(99, 1))]}
    paths = [path] * observed if resource == 'paths' else [path]
    if resource == 'segments':
        paths = [{**path, 'items': path['items'] * observed}]
    if resource == 'faces':
        shape = Polygon([[1, 1], [99, 1], [99, 99], [1, 99]])
        monkeypatch.setattr(scene_geometry, 'polygonize', lambda *unused: [shape] * observed)
    pdf = SimpleNamespace(rect=pymupdf.Rect(0, 0, 100, 100), rotation_matrix=pymupdf.Matrix(1, 1),
                          get_drawings=lambda **kwargs: paths)
    class Document:
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            return False
        def __getitem__(self, index):
            return pdf
    monkeypatch.setattr(scene_geometry.pymupdf, 'open', lambda *args, **kwargs: Document())
    page = SimpleNamespace(pdf_bytes=b'Synthetic boundary budget fixture', page_index=0, width=100, height=100)
    if resource == 'paths':
        with pytest.raises(BoundaryBudgetExceeded) as raised:
            boundary_regions(page)
        diagnostic = raised.value.diagnostic()
    else:
        result = boundary_regions(page)
        assert result == []  # Only a single open stroke was provided.
        diagnostic = result.diagnostics[0]
    assert diagnostic['resource'] == resource and diagnostic['observed'] == observed
    assert diagnostic['limit'] == BOUNDARY_LIMITS[resource]
    assert diagnostic['reason_code'] == 'native_boundary_' + resource + '_budget_exceeded'


def test_boundary_budget_warning_is_structured_and_does_not_invent_room_coverage(monkeypatch):
    def unavailable(*unused):
        raise BoundaryBudgetExceeded('segments', BOUNDARY_LIMITS['segments'] + 5)
    monkeypatch.setattr('scene_native_rooms.boundary_regions', unavailable)
    result = build_scene(image_page(), 0, recipe())
    diagnostic = json.loads(next(warning.split(': ', 1)[1] for warning in result.warnings
                                 if warning.startswith('Native boundary extraction unavailable: ')))
    assert diagnostic['reason_code'] == 'native_boundary_segments_budget_exceeded'
    assert diagnostic['observed'] == 12005 and diagnostic['limit'] == 12000
    assert not any(coverage.category == 'room' and coverage.status == 'searched' for coverage in result.coverage)


def test_combined_boundary_candidate_budget_is_sanitized_with_original_limit():
    regions = []
    for index in range(BOUNDARY_LIMITS['candidates'] + 1):
        x, y = (index % 32) * 30, (index // 32) * 30
        regions.append({'polygon': [[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10]]})
    page = SimpleNamespace(**{**image_page().__dict__, 'vector_regions': tuple(regions)})
    result = build_scene(page, 0, recipe())
    warning = next(warning for warning in result.warnings if warning.startswith('Native boundary extraction unavailable: '))
    diagnostic = json.loads(warning.split(': ', 1)[1])
    assert diagnostic['reason_code'] == 'native_boundary_candidates_budget_exceeded'
    assert diagnostic['observed'] == 1001 and diagnostic['limit'] == 1000
    assert not any(fact.category == 'room' for fact in result.objects)


def test_unknown_boundary_geometry_error_does_not_echo_source_text(monkeypatch):
    def invalid(*unused):
        raise ValueError('Synthetic secret source text must never enter a diagnostic')
    monkeypatch.setattr('scene_native_rooms.boundary_regions', invalid)
    result = build_scene(image_page(), 0, recipe())
    warning = next(warning for warning in result.warnings if warning.startswith('Native boundary extraction unavailable: '))
    diagnostic = json.loads(warning.split(': ', 1)[1])
    assert diagnostic['reason_code'] == 'native_boundary_geometry_error' and diagnostic['error_type'] == 'ValueError'
    assert 'secret' not in warning and 'observed' not in diagnostic
