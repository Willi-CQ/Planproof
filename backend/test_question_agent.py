"""Scripted provider tests exercise host behavior; these are not accuracy scores."""

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from google.genai import types
from PIL import Image

from app import app
from question_agent import (
    AgentRequest, DrawingAgent, TextAnswerRequired, TextEvidenceRequired,
    declarations, requested_text_region,
)


def response(name, args, *, signature=None):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason="STOP",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name=name, args=args, id="call-1"
                            ),
                            thought_signature=signature,
                        )
                    ],
                ),
            )
        ]
    )


def final(image="overview", box=None):
    return {
        "status": "answered",
        "answer": 2,
        "unit": "count",
        "explanation": "Two visible symbols.",
        "citations": [{"image_id": image, "bbox": box or [1, 1, 20, 20]}],
        "coverage": "Entire supplied page inspected.",
        "uncertainties": [],
    }


def agent(*responses, mode="auto", allow=True, local=False):
    stream = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(stream, format="PNG")
    page = SimpleNamespace(
        png=stream.getvalue(), width=200, height=100, raster_sha256="a" * 64, labels={}
    )
    transport = Mock(model="scripted-fixture", is_local=local)
    transport.generate.side_effect = list(responses)
    algorithm = Mock()
    algorithm.return_value.catalog = {
        "rooms": [
            {"id": "long-registered-room", "bbox": [10, 10, 80, 80], "neighbor_ids": []}
        ],
        "observations": [{"id": "observation-1", "class": "window"}],
        "openings": [],
        "wall_roles": {},
        "warnings": [],
    }
    specialist = Mock()
    specialist.return_value.answer.return_value = {
        "status": "ok",
        "result": {"answer": 1},
        "canonical_citations": [],
    }
    specialist.return_value.review.return_value = {
        "status": "ok",
        "result": {"verdict": "supported"},
        "canonical_citations": [],
    }
    return DrawingAgent(
        page,
        AgentRequest(
            question="How many bathtubs?",
            mode=mode,
            allow_gemini=True,
            allow_nemotron=allow,
        ),
        transport,
        algorithm,
        specialist,
    )


def test_direct_answer_never_initializes_algorithms_or_specialist():
    a = agent(response("submit_answer", final()))
    result = a.run()
    assert result["status"] == "ok" and not result["algorithm_used"]
    a.algorithm_factory.assert_not_called()
    a.specialist_factory.assert_not_called()


def test_original_text_answer_preserves_significant_leading_zero():
    value=agent(mode='direct')
    value.request=AgentRequest(question='Read the source room identifier.',unit='text',mode='direct')
    assert value.finish({**final(),'answer':'010.01','unit':'text'})['answer']=='010.01'
    with pytest.raises(TextAnswerRequired,match='original source transcription as a JSON string'):
        value.finish({**final(),'answer':10.01,'unit':'text'})


def test_numeric_text_rejection_has_actionable_tool_feedback_and_no_coercion():
    value=agent(response('submit_answer',{**final(),'answer':10.01,'unit':'text'}),
                response('submit_answer',{**final(),'answer':'010.01','unit':'text'}),mode='direct')
    value.request=AgentRequest(question='Read the source room identifier.',unit='text',mode='direct')
    result=value.run()
    assert result['answer']['answer']=='010.01' and result['stop_reason']=='answered'
    rejected=result['tool_trace'][0]['result']
    assert rejected['error_code']=='TextAnswerRequired'
    assert 'original source transcription as a JSON string' in rejected['instruction']
    assert 'leading zeros' in rejected['instruction']


@pytest.mark.parametrize('answer,unit',[(3,'count'),(18.75,'m2')])
def test_original_numeric_count_and_direct_printed_area_answers_remain_numeric(answer,unit):
    value=agent(mode='direct')
    value.request=AgentRequest(question='Read the requested source value.',unit=unit,mode='direct')
    result=value.finish({**final(),'answer':answer,'unit':unit})
    assert result['answer']==answer and isinstance(result['answer'],(int,float))


def text_copy_agent(monkeypatch, *, question=None):
    monkeypatch.setenv('PLANPROOF_OPEN_TEXT_EVIDENCE', 'true')
    value = agent(local=True)
    value.request = AgentRequest(
        question=question or 'Read the text in region [100,200,500,600] (normalized 0..1000).',
        unit='text', allow_open_model=True,
    )
    # DrawingAgent.crop receives canonical page pixels; tool execute performs
    # normalized-to-pixel conversion before calling it (page is200x100 here).
    _, images = value.crop([20, 20, 100, 60])
    return value, images[0].image_id


def text_observation(value, image_id, text='007.04', *, box=None, supplied=None):
    result = {'status': 'ok', 'result': {'status': 'observed', 'answer': text,
        'findings': ['A printed label is visible; semantic reading remains fallible.'],
        'verdict': 'uncertain', 'objects': [],
        'citations': [{'image_id': image_id, 'bbox': box or [5, 5, 30, 15]}]}}
    value.record_inspection(result, image_ids=supplied if supplied is not None else [image_id])
    return result


def text_copy_submission(identity, **changes):
    return {**final(), 'answer': None, 'unit': 'text', 'citations': [],
            'text_evidence_id': identity, **changes}


def test_text_evidence_is_explicitly_opt_in_and_old_schemas_stay_identical(monkeypatch):
    monkeypatch.delenv('PLANPROOF_OPEN_TEXT_EVIDENCE', raising=False)
    default = declarations('auto', True)[0].parameters_json_schema
    assert 'text_evidence_id' not in default['properties']
    monkeypatch.setenv('PLANPROOF_OPEN_TEXT_EVIDENCE', 'true')
    assert declarations('auto', True)[0].parameters_json_schema == default
    hosted = agent(local=False)
    assert not hosted.text_evidence_enabled
    assert 'text_evidence_id' not in hosted.finish(final())
    with pytest.raises(TextEvidenceRequired):
        hosted.finish(text_copy_submission('unknown'))
    local = agent(local=True)
    assert local.text_evidence_enabled
    assert 'text_evidence_id' in declarations('auto', True, text_evidence=True)[0].parameters_json_schema['properties']
    monkeypatch.setenv('PLANPROOF_OPEN_TEXT_EVIDENCE', 'yes')
    with pytest.raises(ValueError, match='true or false'):
        agent(local=True)


@pytest.mark.parametrize('literal', ['007.04', '"Room A"', ' Café d’art '])
def test_text_evidence_copies_exact_original_string_and_source_citation(monkeypatch, literal):
    value, image_id = text_copy_agent(monkeypatch)
    observation = text_observation(value, image_id, literal)
    issued = observation['text_evidence'][0]
    assert issued['canonical_bbox'] == [25, 25, 50, 35]
    assert issued['coordinate_frame'] == 'original_page_pixels'
    assert issued['semantic_status'].startswith('model_proposed')
    result = value.finish(text_copy_submission(issued['text_evidence_id']))
    assert result['answer'] == literal
    assert result['citations'] == observation['result']['citations']
    assert result['text_evidence_id'] == issued['text_evidence_id']
    assert value.finish(text_copy_submission(issued['text_evidence_id'], answer=literal))['answer'] == literal


@pytest.mark.parametrize('change', [
    {'answer': 7.04}, {'answer': '7.04'}, {'answer': '"007.04"'},
    {'unit': 'count'}, {'measurement_id': 'M1'}, {'count_basis': {}},
    {'status': 'abstain'}, {'citations': [{'image_id': 'overview', 'bbox': [1, 1, 5, 5]}]},
])
def test_text_evidence_rejects_mismatched_fields_without_normalization(monkeypatch, change):
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission(identity, **change))


def test_text_evidence_missing_stale_and_cross_agent_ids_fail_closed(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    other, other_image = text_copy_agent(monkeypatch)
    text_observation(other, other_image)
    for invalid in ('not-issued', identity):
        with pytest.raises(TextEvidenceRequired):
            other.finish(text_copy_submission(invalid))
    # A reference-free null answer still fails the original text contract.
    with pytest.raises(TextAnswerRequired):
        value.finish({key: val for key, val in text_copy_submission(None).items() if key != 'text_evidence_id'})


def test_text_evidence_rejects_mutated_image_or_page_identity(monkeypatch):
    from dataclasses import replace
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    original = value.images[image_id]
    value.images[image_id] = replace(original, data_url=original.data_url + 'changed')
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission(identity))
    value.images[image_id] = original
    value.page.raster_sha256 = 'b' * 64
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission(identity))


def test_text_evidence_rejects_wrong_supplied_image_and_invalid_citation(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    assert 'text_evidence' not in text_observation(value, 'overview', supplied=[image_id])
    assert 'text_evidence' not in text_observation(value, image_id, box=[-1, 5, 10, 15])
    assert 'text_evidence' not in text_observation(value, image_id, text=7.04)
    assert not value.text_evidence


@pytest.mark.parametrize('question', [
    'Read the text in region [100,200,500,600].',
    'Read the text in region [100,200,500,600] (normalized 0..1000) except the first line.',
    'Read the text in room Kitchen.',
    'Read the text in region [100,200,500,Infinity] (normalized 0..1000).',
    'Read the text in region [500,200,100,600] (normalized 0..1000).',
    'Read the text in region [100,200,1500,600] (normalized 0..1000).',
])
def test_text_evidence_refuses_ambiguous_coordinate_frames_and_unknown_scope(monkeypatch, question):
    value, image_id = text_copy_agent(monkeypatch, question=question)
    assert 'text_evidence' not in text_observation(value, image_id)
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission('not-issued'))


def test_text_evidence_explicit_pixel_frame_never_rescales_by_value_range(monkeypatch):
    question = 'Read the text in region [20,20,100,60] (original page pixels).'
    value, image_id = text_copy_agent(monkeypatch, question=question)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    assert value.finish(text_copy_submission(identity))['answer'] == '007.04'
    assert requested_text_region(question, 200, 100) == [20, 20, 100, 60]
    assert requested_text_region(question.replace('original page pixels', 'normalized 0..1000'), 200, 100) == [4, 2, 20, 6]


def test_text_evidence_recomputes_sent_image_scale_and_ignores_provider_canonical_box(monkeypatch):
    value, _ = text_copy_agent(monkeypatch)
    value.image_config['max_edge'] = 20
    value.crop_cache.clear()
    _, images = value.crop([20, 20, 100, 60])
    image_id = images[0].image_id
    assert images[0].metadata['sent_to_source_render'] == [4, 4]
    observation = text_observation(value, image_id, box=[2, 2, 8, 4])
    observation['canonical_citations'] = [{'image_id': image_id, 'canonical_bbox': [0, 0, 1, 1]}]
    value.record_inspection(observation, image_ids=[image_id])
    issued = observation['text_evidence'][0]
    assert issued['canonical_bbox'] == [28, 28, 52, 36]
    assert value.finish(text_copy_submission(issued['text_evidence_id']))['answer'] == '007.04'


@pytest.mark.parametrize('question', [
    'Lies die Raumnummer im Bereich [100,200,500,600] (normalized 0..1000).',
    'What text is printed inside page region [100,200,500,600] (normalized 0..1000)? Return only the text',
])
def test_text_evidence_reuses_explicit_declared_region_contracts(monkeypatch, question):
    value, image_id = text_copy_agent(monkeypatch, question=question)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    assert value.finish(text_copy_submission(identity))['answer'] == '007.04'


def test_text_evidence_competing_literals_and_partial_scope_fail_closed(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    first = text_observation(value, image_id)
    identity = first['text_evidence'][0]['text_evidence_id']
    assert text_observation(value, image_id)['text_evidence'][0]['text_evidence_id'] == identity
    text_observation(value, image_id, text='008.04')
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission(identity))
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    _, outside = value.crop([0, 0, 40, 40])
    outside_result = text_observation(value, outside[0].image_id, text='outside', box=[0, 0, 10, 10])
    outside_id = outside_result['text_evidence'][0]['text_evidence_id']
    with pytest.raises(TextEvidenceRequired):
        value.finish(text_copy_submission(outside_id))
    assert value.finish(text_copy_submission(identity))['answer'] == '007.04'


def test_text_evidence_does_not_bypass_existing_specialist_and_numeric_guards(monkeypatch):
    from specialist_routing import DelegationRequired
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id)['text_evidence'][0]['text_evidence_id']
    value.require_specialist = True
    value.inspected_images.clear()
    with pytest.raises(DelegationRequired):
        value.finish(text_copy_submission(identity))
    for number, unit in ((3, 'count'), (12.5, 'm2')):
        numeric = agent(local=True, mode='direct')
        numeric.request.unit = unit
        result = numeric.finish({**final(), 'answer': number, 'unit': unit})
        assert result['answer'] == number and 'text_evidence_id' not in result


def test_text_evidence_scripted_tool_repair_selects_issued_id_without_retyping(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    identity = text_observation(value, image_id, '"005.09"')['text_evidence'][0]['text_evidence_id']
    value.transport.specialist_events = []
    value.transport.generate.side_effect = [
        response('submit_answer', text_copy_submission('not-issued')),
        response('submit_answer', text_copy_submission(identity)),
    ]
    result = value.run()
    assert result['answer']['answer'] == '"005.09"'
    assert result['text_evidence_finalization_enabled'] and result['hosted_calls'] == 0
    rejected = result['tool_trace'][0]['result']
    assert rejected['error_code'] == 'TextEvidenceRequired'
    assert 'answer=null' in rejected['instruction']
    assert 'inspect_regions' in rejected['instruction']
    assert 'Image IDs such as crop-1 cannot substitute' in rejected['instruction']


@pytest.mark.parametrize('literal', ['10.01', '010.01', '"007.04"', ' 007.04\t'])
@pytest.mark.parametrize('verdict', ['supported', 'uncertain'])
def test_real_visual_specialist_observation_issues_exact_literal_for_finalization(monkeypatch, literal, verdict):
    """Exercise real observation validation and normalized-to-pixel conversion."""
    from copy import deepcopy
    from visual_specialist import VisualSpecialist

    value, image_id = text_copy_agent(monkeypatch, question=(
        'Read the room number in region [100,200,500,600] (normalized 0..1000).'))
    raw = {'status': 'observed', 'answer': literal,
           'findings': ['Room number label is clearly visible in the image.'],
           'verdict': verdict, 'objects': [],
           'citations': [{'image_id': image_id, 'bbox': [0, 0, 1000, 1000]}]}
    original = deepcopy(raw)
    backend = Mock()
    backend.complete.return_value = {'content': json.dumps(raw), 'usage': {'total_tokens': 20}}
    specialist = VisualSpecialist(SimpleNamespace(backends={'feedback': backend}))
    observation = specialist.answer('What room number label is visible in this region?', [value.images[image_id]])
    assert observation['status'] == 'ok'
    assert observation['result']['status'] == 'observed'
    assert observation['result']['answer'] == literal
    assert 'explanation' not in observation['result']
    assert raw == original
    value.record_inspection(observation, image_ids=[image_id])
    issued = observation['text_evidence'][0]
    assert issued['text'] == literal and issued['canonical_bbox'] == [20, 20, 100, 60]
    answer = value.finish(text_copy_submission(issued['text_evidence_id']))
    assert answer['answer'] == literal
    assert answer['citations'] == [{'image_id': image_id, 'bbox': [0.0, 0.0, 80.0, 40.0]}]
    assert observation['result']['status'] == 'observed'


@pytest.mark.parametrize('text', [
    'The room number is 007.04', '007.04 or 008.04', '007.04 m2', '7 rooms',
    '007.04\n008.04', 'A' * 81,
])
def test_scoped_room_number_copy_never_extracts_identifier_from_prose_or_ambiguity(monkeypatch, text):
    value, image_id = text_copy_agent(monkeypatch, question=(
        'Read the room number in region [100,200,500,600] (normalized 0..1000).'))
    observation = text_observation(value, image_id, text)
    assert 'text_evidence' not in observation and not value.text_evidence


def test_review_and_count_routes_cannot_register_a_text_proposal(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    observation = {'status': 'ok', 'result': {
        'status': 'observed', 'answer': '007.04', 'findings': ['Visible room identifier'],
        'verdict': 'supported', 'objects': [],
        'citations': [{'image_id': image_id, 'bbox': [5, 5, 30, 15]}]}}
    value.record_inspection(observation, image_ids=[image_id], text_reading=False)
    assert 'text_evidence' not in observation and not value.text_evidence
    value.specialist = Mock()
    value.specialist.review.return_value = observation
    result, _ = value.execute('review_answer', {'image_ids': [image_id], 'candidate': '007.04'})
    assert result['status'] == 'ok'
    assert 'text_evidence' not in result and not value.text_evidence
    value.specialist.answer.return_value = observation
    result, _ = value.execute('inspect_nemotron', {
        'image_ids': [image_id], 'question': 'Count the marks.', 'purpose': 'count'})
    assert result['status'] == 'ok'
    assert 'text_evidence' not in result and not value.text_evidence


def test_generic_scoped_text_copy_certifies_identity_not_printed_correctness(monkeypatch):
    value, image_id = text_copy_agent(monkeypatch)
    proposed = ' This may be descriptive prose or genuinely printed text.\t'
    observation = text_observation(value, image_id, proposed)
    issued = observation['text_evidence'][0]
    assert issued['semantic_status'].startswith('model_proposed')
    assert 'printed correctness is not verified' in issued['identity_guarantee']
    assert value.finish(text_copy_submission(issued['text_evidence_id']))['answer'] == proposed


@pytest.mark.parametrize('change', [
    {'status': 'uncertain'}, {'status': 'answered'}, {'answer': 7.04},
    {'answer': None}, {'unit': 'm2'}, {'unit': 'count'}, {'verdict': 'revise'},
    {'answer': None, 'explanation': '007.04', 'suggested_answer': '007.04'},
    {'findings': []}, {'findings': 'A visible label'}, {'findings': [17]},
    {'objects': [{'image_id': 'crop-1', 'bbox': [0, 0, 10, 10]}]},
    {'citations': [{'image_id': 'crop-1', 'bbox': [0, 0, 10, 10]},
                   {'image_id': 'crop-1', 'bbox': [10, 10, 20, 20]}]},
])
def test_text_registry_refuses_nontext_or_uncertain_observation_contracts(monkeypatch, change):
    value, image_id = text_copy_agent(monkeypatch)
    observation = {'status': 'ok', 'result': {
        'status': 'observed', 'answer': '007.04', 'findings': ['Visible room identifier'],
        'verdict': 'uncertain', 'objects': [],
        'citations': [{'image_id': image_id, 'bbox': [5, 5, 30, 15]}], **change}}
    value.record_inspection(observation, image_ids=[image_id])
    assert 'text_evidence' not in observation and not value.text_evidence


@pytest.mark.parametrize('status', ['uncertain', 'answered'])
def test_real_specialist_uncertain_or_invented_answer_shape_cannot_issue_id(monkeypatch, status):
    from visual_specialist import VisualSpecialist

    value, image_id = text_copy_agent(monkeypatch)
    backend = Mock()
    backend.complete.return_value = {'content': json.dumps({
        'status': status, 'answer': '007.04', 'findings': ['Identifier may be unreadable'],
        'verdict': 'uncertain', 'citations': [{'image_id': image_id, 'bbox': [0, 0, 1000, 1000]}]})}
    specialist = VisualSpecialist(SimpleNamespace(backends={'feedback': backend}))
    observation = specialist.answer('Read the visible identifier.', [value.images[image_id]])
    value.record_inspection(observation, image_ids=[image_id])
    assert 'text_evidence' not in observation and not value.text_evidence


@pytest.mark.parametrize("unit", ["rooms", " floors ", "door openings", "bathtubs"])
def test_explicit_count_contract_preserves_value_citations_and_entity_prose(unit):
    from copy import deepcopy

    value = agent()
    value.request.unit = "count"
    raw = {**final(), "unit": unit, "explanation": "Two rooms are visible."}
    original = deepcopy(raw)
    result = value.finish(raw)
    assert result["unit"] == "count"
    assert result["answer"] == original["answer"]
    assert result["citations"] == original["citations"]
    assert result["explanation"] == original["explanation"]
    assert raw == original


@pytest.mark.parametrize(
    "unit,requested", [("m2", "count"), ("unknown", "count"), ("rooms", None)]
)
def test_count_contract_does_not_relabel_physical_or_unknown_units(unit, requested):
    value = agent(mode="direct")
    value.request.unit = requested
    assert value.finish({**final(), "unit": unit})["unit"] == unit


def test_observation_does_not_change_tools_answers_or_provider_inputs():
    scripted = [
        response("crop_region", {"bbox": [0, 0, 500, 500]}),
        response(
            "inspect_nemotron",
            {"question": "Inspect this crop", "image_ids": ["crop-1"]},
        ),
        response("submit_answer", final("crop-1")),
    ]
    baseline = agent(*scripted)
    observed = agent(*scripted)
    events = []
    observed.observer = lambda stage, state, **data: events.append((stage, state, data))
    first, second = baseline.run(), observed.run()
    assert first["answer"] == second["answer"]
    assert first["canonical_citations"] == second["canonical_citations"]
    assert [e["name"] for e in first["tool_trace"]] == [
        e["name"] for e in second["tool_trace"]
    ]
    assert (
        baseline.transport.generate.call_count == observed.transport.generate.call_count
    )
    assert (
        baseline.specialist_factory.return_value.answer.call_count
        == observed.specialist_factory.return_value.answer.call_count
        == 1
    )
    assert any(
        stage == "crop_region" and state == "completed" for stage, state, _ in events
    )
    broken = agent(response("submit_answer", final()))
    broken.observer = lambda *args, **kwargs: (_ for _ in ()).throw(
        OSError("Telemetry failure")
    )
    assert broken.run()["status"] == "ok"


def test_boolean_cannot_be_promoted_to_numeric_answer():
    a = agent()
    with pytest.raises(ValueError):
        a.finish({**final(), "answer": True})


@pytest.mark.parametrize("image_ids", [None, 3, [{}], [None]])
def test_observation_preserves_invalid_argument_validation(image_ids):
    args = {"image_ids": image_ids, "question": "Inspect"}
    baseline, observed = agent(), agent()
    observed.observer = Mock()
    with pytest.raises(Exception) as original:
        baseline.execute("inspect_nemotron", args)
    with pytest.raises(type(original.value)) as tracked:
        observed.execute("inspect_nemotron", args)
    assert str(tracked.value) == str(original.value)
    observed.specialist_factory.assert_not_called()


def test_observation_projection_failure_preserves_successful_tool_result():
    a = agent()
    a.observer = Mock()
    # A future result schema unknown to the inspector must remain usable.
    output = ({"status": "ok", "observations": None}, [])
    with patch.object(a, "_execute", return_value=output):
        assert a.execute("get_algorithms", {"classes": ["room"]}) == output


def test_uncooperative_model_stops_at_turn_budget():
    a = agent(*[response("crop_region", {"bbox": [0, 0, 500, 500]}) for _ in range(8)])
    result = a.run()
    assert result["answer"]["status"] == "abstain"
    assert a.transport.generate.call_count == 8 and a.crop_count == 1


def test_specialist_call_budget_is_enforced():
    a = agent()
    a.execute("crop_region", {"bbox": [0, 0, 500, 500]})
    for i in range(3):
        a.execute(
            "inspect_nemotron",
            {"image_ids": ["crop-1"], "question": f"Inspect area {i}"},
        )
    with pytest.raises(ValueError):
        a.execute("inspect_nemotron", {"image_ids": ["crop-1"], "question": "Another"})
    assert a.specialist_factory.return_value.answer.call_count == 3


def test_visual_feedback_independent_of_algorithms_and_signatures_preserved():
    first = response(
        "crop_region", {"bbox": [500, 0, 1000, 1000]}, signature=b"opaque-signature"
    )
    a = agent(
        first,
        response(
            "inspect_nemotron",
            {"image_ids": ["crop-1"], "question": "Count tubs in this crop only"},
        ),
        response(
            "review_answer",
            {
                "image_ids": ["crop-1"],
                "candidate": "Two tubs; check duplicates",
            },
        ),
        response("submit_answer", final("crop-1")),
        mode="visual_only",
    )
    result = a.run()
    assert result["status"] == "ok" and result["nemotron_calls"] == 2
    assert result["canonical_citations"][0]["canonical_bbox"] == [101, 1, 120, 20]
    a.algorithm_factory.assert_not_called()
    history = a.transport.generate.call_args.args[0]
    assert history[1] is first.candidates[0].content
    assert history[1].parts[0].thought_signature == b"opaque-signature"
    assert history[2].parts[0].function_response.id == "call-1"


def test_algorithms_are_search_aids_and_filtered_not_bathtub_detector():
    a = agent(
        response("get_algorithms", {"classes": ["room"]}),
        response("crop_room", {"room_id": "R1"}),
        response("submit_answer", final("crop-1")),
    )
    a.algorithm_factory.return_value.catalog["observations"].append(
        {"id": "unclassified-pixel-cue", "bbox": [1, 2, 3, 4]}
    )
    result = a.run()
    catalog = result["tool_trace"][0]["result"]
    assert result["algorithm_used"]
    assert catalog["rooms"][0]["id"] == "R1" and not catalog["observations"]
    assert "bathtub" in catalog["capabilities"]["not_detected"]
    assert a.algorithm_factory.call_count == 1


@pytest.mark.parametrize(
    "name,args",
    [
        ("get_algorithms", {"classes": ["bathtub"]}),
        ("crop_room", {"room_id": "../../secret"}),
        ("crop_region", {"bbox": [-1, 0, 30, 30]}),
        ("crop_region", {"bbox": [0, 0, float("nan"), 30]}),
        ("inspect_nemotron", {"image_ids": ["unknown"], "question": "Tubs?"}),
        ("execute_shell", {"command": "whoami"}),
    ],
)
def test_invalid_tools_fail_closed_without_factories(name, args):
    a = agent()
    with pytest.raises((ValueError, TypeError)):
        a.execute(name, args)
    a.algorithm_factory.assert_not_called()
    a.specialist_factory.assert_not_called()


def test_permission_and_mode_are_host_enforced():
    a = agent(mode="visual_only", allow=False)
    for name, args in [
        ("get_algorithms", {"classes": ["room"]}),
        ("inspect_nemotron", {"image_ids": ["overview"], "question": "tubs"}),
    ]:
        with pytest.raises(ValueError):
            a.execute(name, args)
    assert [t.name for t in declarations("direct", True)] == ["submit_answer"]


def test_crop_cache_and_budget():
    a = agent()
    args = {"bbox": [0, 0, 500, 500]}
    first = a.execute("crop_region", args)[0]
    second = a.execute("crop_region", args)[0]
    assert first["image"] == second["image"] and a.crop_count == 1
    for i in range(1, 6):
        a.execute("crop_region", {"bbox": [i * 10, 0, 600, 600]})
    with pytest.raises(ValueError):
        a.execute("crop_region", {"bbox": [100, 0, 600, 600]})


def test_algorithm_evidence_is_incremental_and_provenance_stays_host_side():
    a = agent()
    first, _ = a.execute("get_algorithms", {"classes": ["room", "window"]})
    second, _ = a.execute("get_algorithms", {"classes": ["room", "window", "door"]})
    assert first["rooms"] and first["observations"][0]["id"] == "O1"
    assert not second["rooms"] and not second["observations"]
    assert second["already_supplied_classes"] == ["room", "window"]
    assert a.algorithm_registry["R1"] == "long-registered-room"
    assert a.algorithm_registry["O1"] == "observation-1"


def test_invalid_citation_can_be_repaired_without_publishing_invalid_answer():
    a = agent(
        response("submit_answer", final("made-up")), response("submit_answer", final())
    )
    result = a.run()
    assert result["status"] == "ok"
    assert result["tool_trace"][0]["result"]["status"] == "unavailable"
    assert result["canonical_citations"][0]["image_id"] == "overview"


def test_algorithm_failure_allows_visual_fallback():
    a = agent(
        response("get_algorithms", {"classes": ["room"]}),
        response("crop_region", {"bbox": [0, 0, 500, 500]}),
        response("submit_answer", final("crop-1")),
    )
    a.algorithm_factory.side_effect = RuntimeError("private path or key")
    result = a.run()
    assert result["status"] == "ok" and not result["algorithm_used"]
    assert "private path" not in str(result)


def test_provider_failure_is_sanitized_and_abstains():
    a = agent()
    a.transport.generate.side_effect = RuntimeError("secret token")
    result = a.run()
    assert (
        result["answer"]["answer"] is None and result["stop_reason"] == "provider_error"
    )
    assert "secret token" not in str(result)


def test_duplicate_specialist_request_cached_and_review_bounded():
    call = response(
        "inspect_nemotron", {"image_ids": ["crop-1"], "question": "How many tubs?"}
    )
    a = agent(call, call, response("submit_answer", final()))
    a.execute("crop_region", {"bbox": [0, 0, 500, 500]})
    assert a.run()["nemotron_calls"] == 1
    a.execute("review_answer", {"image_ids": ["crop-1"], "candidate": "2"})
    with pytest.raises(ValueError):
        a.execute("review_answer", {"image_ids": ["crop-1"], "candidate": "3"})


@pytest.mark.parametrize(
    "name,extra",
    [
        ("inspect_nemotron", {"question": "Inspect"}),
        ("review_answer", {"candidate": "2"}),
    ],
)
def test_specialist_never_receives_overview_or_page_sized_crop(name, extra):
    a = agent()
    a.execute("crop_region", {"bbox": [0, 0, 1000, 1000]})
    for image_id in ("overview", "crop-1"):
        with pytest.raises(ValueError):
            a.execute(name, {"image_ids": [image_id], **extra})
    a.specialist_factory.assert_not_called()
    assert a.nemotron_calls == 0


def test_optional_reflection_is_recorded_without_models_and_bounded():
    a = agent()
    args = {
        "draft": "Two candidate objects",
        "checks": ["Overlapping crop may duplicate one object"],
        "unresolved": ["Check the shared boundary"],
        "next_action": "inspect",
    }
    result, images = a.execute("reflect", args)
    assert result["status"] == "recorded" and images == []
    a.algorithm_factory.assert_not_called()
    a.specialist_factory.assert_not_called()
    with pytest.raises(ValueError):
        a.execute("reflect", args)


def test_api_missing_configuration_and_permission_do_not_run_models():
    a = agent()
    with TestClient(app) as client:
        doc = client.post(
            "/api/documents", files={"file": ("test.png", a.page.png, "image/png")}
        ).json()
        path = f"/api/v1/documents/{doc['document_id']}/ask"
        with (
            patch("question_agent.settings", side_effect=ValueError("private config")),
            patch("agent_pipeline.get_job") as factory,
        ):
            assert (
                client.post(path, json={"question": "Floors?"}).json()["status"]
                == "not_authorized"
            )
            result = client.post(
                path,
                json={
                    "question": "Floors?",
                    "allow_gemini": True,
                    "allow_nemotron": True,
                },
            )
            assert result.json()["status"] == "not_configured"
            assert "private config" not in result.text
            factory.assert_not_called()
        assert client.post(path, json={"question": "  "}).status_code == 422
