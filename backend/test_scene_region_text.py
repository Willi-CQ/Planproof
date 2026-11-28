"""Synthetic source-bound regional transcription checks, never final data."""
import pytest

from scene_contracts import DrawingScene,Fact
from scene_intent import guard_plan,region_request,region_text_plan,source_value_plan
from scene_offline_planner import local_plan
from scene_planner import known_form
from scene_query import MissingEvidence,execute


def scene(*objects,width=1000,height=1000):
    page=Fact(id='page',category='page',bbox=[0,0,width,height],reader='simulated',method='vector')
    return DrawingScene(key='simulated',source_sha256='simulated',raster_sha256='simulated',
                        page_index=0,width=width,height=height,recipe={},objects=[page,*objects])


def printed(identifier,label,box,category='text',**fields):
    return Fact(id=identifier,category=category,label=label,bbox=box,reader='simulated-visible-pdf',
                method='printed',evidence_ids=['page'],**fields)


def question(kind='room number',box='[100, 100, 200, 200]',suffix='? Return only the number'):
    return f'What {kind} is printed inside page region {box} (normalized 0..1000){suffix}'


def test_exact_authored_format_reads_single_fact_and_source_anchor():
    s=scene(printed('room-number','2.09',[110,110,190,190]))
    request=question()
    result=execute(s,source_value_plan(request,s,'text'))
    assert result['value']=='2.09' and result['unit']=='text'
    assert {'room-number','page'}<=set(result['object_ids'])
    assert result['plan']['queries']['q']['selection']['ids']==['room-number']
    # The serving pipeline still enters through known_form for this exact wording.
    assert execute(s,guard_plan(request,s,known_form(request),'text'))['value']=='2.09'


@pytest.mark.parametrize('kind,label,suffix',[
    ('text','Kitchen','? Return only the text'),
    ('text','Kitchen','?'),
    ('number','42','? Return only the number'),
    ('number','12.50','?'),
])
def test_generic_text_and_number_requests(kind,label,suffix):
    s=scene(printed('printed',label,[110,110,190,190]))
    request=question(kind,suffix=suffix)
    assert execute(s,local_plan(request,s,'text'))['value']==label


@pytest.mark.parametrize('box',[
    '[0, 0, 1001, 200]','[-1, 0, 200, 200]','[200, 100, 100, 200]',
    '[100, 200, 200, 100]','[100, 100, 100, 200]','[100, 100, 200]',
    '[100, 100, 200, 200, 300]','[NaN, 100, 200, 200]','[Infinity, 100, 200, 200]',
    '[1e309, 100, 200, 200]',
    '[true, 100, 200, 200]','["100", 100, 200, 200]',
])
def test_region_coordinates_require_finite_ordered_normalized_four_tuple(box):
    assert region_request(question(box=box)) is None
    assert region_text_plan(question(box=box),scene()) is None


@pytest.mark.parametrize('suffix',[
    '? Return only the number and exclude the smallest one',
    '? Return only the text',
    '? Then guess the missing room number',
])
def test_extra_or_contradictory_conditions_are_not_discarded(suffix):
    s=scene(printed('printed','2.09',[110,110,190,190]))
    assert region_text_plan(question(suffix=suffix),s) is None


def test_ambiguous_numbers_refuse_including_the_legacy_broad_bbox_route():
    s=scene(printed('a','2.09',[110,110,140,130]),printed('b','2.10',[150,110,190,130]))
    assert region_text_plan(question(),s) is None
    with pytest.raises(MissingEvidence,match='unique'):
        guard_plan(question(),s,known_form(question()))


def test_equal_numbers_at_distinct_positions_are_still_ambiguous():
    s=scene(printed('a','2.09',[110,110,140,130]),printed('b','2.09',[150,110,190,130]))
    assert region_text_plan(question(),s) is None


def test_no_number_or_partial_span_is_never_guessed():
    assert region_text_plan(question(),scene(printed('name','Kitchen',[110,110,190,190]))) is None
    s=scene(printed('line','2.09 Kitchen',[50,110,250,190]))
    assert region_text_plan(question(),s) is None
    assert region_text_plan(question(),s,unit='count') is None


def test_word_fact_preserves_room_number_when_parent_line_exceeds_region():
    line=printed('line','2.09 Kitchen',[50,110,250,190])
    word=printed('word','2.09',[110,110,145,190],category='text_word')
    word.evidence_ids=['page','line']
    s=scene(line,word)
    result=execute(s,region_text_plan(question(),s))
    assert result['value']=='2.09'
    assert {'word','line','page'}<=set(result['object_ids'])


def test_room_number_does_not_relabel_a_number_followed_by_an_area_unit():
    line=printed('line','12.50 m²',[105,110,260,190])
    word=printed('word','12.50',[110,110,145,190],category='text_word')
    word.evidence_ids=['page','line']
    s=scene(line,word)
    assert region_text_plan(question(),s) is None
    assert execute(s,region_text_plan(question('number'),s))['value']=='12.50'


def test_region_rounding_tolerance_is_bounded_and_keeps_original_coordinate_frame():
    # Canonical source2000x1000: normalized authored left100 rounded from99.998.
    inside=printed('word','2.09',[199.996,110,390,190],category='text_word')
    s=scene(inside,width=2000)
    result=execute(s,region_text_plan(question(),s))
    assert result['value']=='2.09'
    assert result['plan']['queries']['q']['selection']['normalized_bbox']==[99.995,99.995,200.005,200.005]
    outside=printed('outside','2.09',[199.98,110,390,190],category='text_word')
    assert region_text_plan(question(),scene(outside,width=2000)) is None


def test_ocr_proposals_and_invalidated_text_are_not_certified_by_region_selection():
    ocr=printed('ocr','2.09',[110,110,190,190],attributes={'ocr_proposal':True})
    stale=printed('stale','2.09',[110,110,190,190],attributes={'evidence_invalidated':True})
    assert region_text_plan(question(),scene(ocr)) is None
    assert region_text_plan(question(),scene(stale)) is None


@pytest.mark.parametrize('flag',['source_clipped','text_truncated'])
def test_clipped_or_truncated_span_is_not_a_complete_transcription(flag):
    incomplete=printed('incomplete','2.09',[110,110,190,190],attributes={flag:True})
    assert region_text_plan(question(),scene(incomplete)) is None


def test_generic_text_refuses_another_word_from_a_partially_enclosed_line():
    complete=printed('complete','Kitchen',[110,110,190,130])
    partial=printed('partial','2.09 Hall',[50,150,250,180])
    word=printed('word','2.09',[110,150,145,180],category='text_word')
    word.evidence_ids=['partial','page']
    assert region_text_plan(question('text',suffix='?'),scene(complete,partial,word)) is None
