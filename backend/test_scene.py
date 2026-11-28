"""Scene invariants, deterministic evidence, cache recovery and provider boundaries."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import threading
import time

from PIL import Image
import pymupdf
import pytest

from app import Page
from question_agent import AgentRequest
from scene_agent import answer_scene
from scene_budget import BudgetExceeded, SpendLedger
from scene_contracts import Coverage, DrawingScene, Fact
from scene_planner import known_form, hosted_plan
from scene_query import MissingEvidence, QueryPlan, calculate, execute
from scene_readers import build_scene, recipe, scene_key
from scene_refinement import refine, tiles
from scene_store import RevisionConflict, SceneStore


def drawing():
    stream = BytesIO()
    Image.new('RGB',(200,100),'white').save(stream,format='PNG')
    png = stream.getvalue()
    return Page(png,{},200,100,'a'*64,sha256(png).hexdigest())


def fact(oid='d1', category='door', **kwargs):
    return Fact(id=oid,category=category,bbox=[10,10,20,20],method='detected',reader='test',**kwargs)


def scene():
    page = drawing()
    result = build_scene(page,0,recipe())
    result.objects += [fact(),fact('d2')]
    result.coverage += [Coverage(category='door',status='searched',reader='test')]
    return result


def plan(operation='count', category='door', **kwargs):
    return QueryPlan.model_validate({'queries':{'q':{'operation':operation,'selection':{'category':category,**kwargs}}}})


def test_count_evidence_and_exact_zero():
    s = scene()
    result = execute(s,plan())
    assert result['value'] == 2
    assert result['object_ids'] == ['d1','d2']
    s.objects = [s.objects[0]]
    assert execute(s,plan())['object_ids'] == ['page']
    assert execute(s,plan())['value'] == 0
    s.coverage[0].status = 'partial'
    with pytest.raises(MissingEvidence):
        execute(s,plan())


def test_unknown_scope_missing_quantities_and_conflicts_refuse():
    s = scene()
    with pytest.raises(MissingEvidence):
        execute(s,plan(within='invented'))
    s.conflicts = ['overlapping inventory']
    with pytest.raises(MissingEvidence):
        execute(s,plan())
    s.conflicts = []
    p = plan('sum')
    p.queries['q'].quantity = 'm2'
    p.unit = 'm2'
    with pytest.raises(MissingEvidence):
        execute(s,p)


@pytest.mark.parametrize('expression', ['__import__("os")','q.__class__','q[0]','q**100','999','q+2','round(q,1)','q/0','q-q+float("nan")'])
def test_formula_rejects_injection_invented_constants_or_invalid_math(expression):
    with pytest.raises((ValueError,ZeroDivisionError,SyntaxError)):
        calculate(expression,{'q':10})


def test_dimensions_assumptions_and_conversion():
    s = scene()
    s.objects = [s.objects[0], fact('r','room',number='1.01',quantities={'m2':24})]
    # One source-bound room area may be read without claiming all rooms found.
    p = QueryPlan.model_validate({'queries':{'area':{'operation':'sum','selection':{'category':'room','number':'1.01'},'quantity':'m2'}},'unit':'ft2'})
    assert execute(s,p)['value'] == pytest.approx(258.33385)
    p.unit='count'
    p.formula='ceil(area / tile_area)'
    p.assumptions={'tile_area':.36}
    p.assumption_units={'tile_area':'m2'}
    with pytest.raises(MissingEvidence):
        execute(s,p)
    result = execute(s,p,{'tile_area':.36},{'tile_area':'m2'})
    assert result['value'] == 67 and result['method'] == 'estimated'
    p.assumption_units={'tile_area':'m'}
    with pytest.raises(ValueError):
        execute(s,p,{'tile_area':.36},{'tile_area':'m'})
    with pytest.raises(ValueError):
        calculate('a+b',{'a':1,'b':2},{'a':'m','b':'m2'})
    with pytest.raises(ValueError):
        calculate('a*a',{'a':1,'b':2})


def test_scene_rejects_cycles_unknown_anchors_and_nan():
    s = scene()
    s.objects[1].parent='d2'
    s.objects[2].parent='d1'
    with pytest.raises(ValueError):
        DrawingScene.model_validate(s.model_dump())
    s = scene()
    s.objects[1].evidence_ids=['invented']
    with pytest.raises(ValueError):
        DrawingScene.model_validate(s.model_dump())
    with pytest.raises(ValueError):
        fact(quantities={'m2':float('nan')})


def test_store_singleflight_atomic_revisions_and_restart(tmp_path):
    store = SceneStore(tmp_path)
    s = scene()
    count = 0
    lock = threading.Lock()
    def build():
        nonlocal count
        with lock:
            count += 1
        time.sleep(.02)
        return s
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _:store.get_or_build(s.key,build),range(8)))
    assert count == 1 and all(r[0].revision == 1 for r in results)
    second = s.model_copy(deep=True)
    second.revision=2
    store.save(second,expected_revision=1)
    with pytest.raises(RevisionConflict):
        store.save(second,expected_revision=1)
    store.close()
    restarted=SceneStore(tmp_path)
    assert restarted.load(s.key).revision == 2
    assert restarted.load(s.key,1).revision == 1
    restarted.close()


def test_failed_builder_never_leaves_partial_scene(tmp_path):
    store=SceneStore(tmp_path)
    def failed():
        raise ValueError('missing model')
    with pytest.raises(ValueError):
        store.get_or_build('bad',failed)
    assert store.load('bad') is None
    store.close()


def test_spend_reservations_restart_reserve_and_durable_halt(tmp_path):
    path=tmp_path/'spend.db'
    ledger=SpendLedger(path)
    token=ledger.admit(39,'test')
    with pytest.raises(BudgetExceeded):
        SpendLedger(path).admit(2,'test')
    qualification=ledger.admit(10,'test','qualification')
    ledger.settle(qualification,1)
    ledger.settle(token,20)
    token=ledger.admit(1,'test')
    with pytest.raises(BudgetExceeded):
        ledger.settle(token,2)
    assert ledger.summary()['committed_upper_bound_eur'] == 23
    with pytest.raises(BudgetExceeded):
        SpendLedger(path).admit(.01,'test')


def test_native_text_visibility_rotation_room_area_and_no_all_room_claim():
    doc=pymupdf.open()
    pdf=doc.new_page(width=200,height=100)
    pdf.draw_rect([5,5,95,95],fill=(.9,.9,.9))
    pdf.insert_text((20,30),'1.01')
    pdf.insert_text((20,45),'Bedroom')
    pdf.insert_text((20,60),'24 m2')
    pdf.insert_text((110,30),'SECRET',render_mode=3)
    raw=doc.tobytes()
    pix=pdf.get_pixmap()
    p=Page(pix.tobytes('png'),{},200,100,sha256(raw).hexdigest(),sha256(pix.samples).hexdigest(),
           vector_regions=({'polygon':[[25,50],[475,50],[475,950],[25,950]]},),pdf_bytes=raw)
    s=build_scene(p,0,recipe())
    assert not any('SECRET' in o.label for o in s.objects)
    rooms=[o for o in s.objects if o.category=='room']
    assert len(rooms)==1 and rooms[0].quantities['m2']==24
    assert next(c for c in s.coverage if c.category=='room').status=='partial'
    assert execute(s,known_form('What is the area of room 1.01?'))['value']==24
    with pytest.raises(MissingEvidence):
        execute(s,plan(category='room'))
    pdf.set_rotation(90)
    raw=doc.tobytes()
    pix=pdf.get_pixmap()
    rotated=replace(p,pdf_bytes=raw,width=100,height=200,vector_regions=())
    build_scene(rotated,0,recipe())  # all source anchors remain within canonical bounds
    doc.close()


def test_detector_failure_is_not_zero_and_warm_answers_make_no_calls(tmp_path,monkeypatch):
    p=drawing()
    config=recipe()
    def failed(page):
        raise RuntimeError('bad weights')
    broken=build_scene(p,0,config,detector=failed)
    with pytest.raises(MissingEvidence):
        execute(broken,plan())
    store=SceneStore(tmp_path/'scene')
    def detector(page):
        return {'objects':[fact().model_dump()],'coverage':['door'],'reader':'test'}
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path/'traces'))
    request=AgentRequest(question='How many doors are there?',allow_gemini=False,allow_nemotron=False)
    first=answer_scene(p,request,store=store,detector=detector)
    second=answer_scene(p,request,store=store,detector=failed)
    assert first['answer']['answer']==second['answer']['answer']==1
    assert second['scene']['cached'] and second['gemini_calls']==0
    assert second['canonical_citations'][0]['object_id']=='d1'
    assert json.loads(next((tmp_path/'traces/questions').glob('*.json')).read_text())['computation']['scene_revision']==1
    store.close()


@pytest.mark.parametrize('question', ['How many doors are in apartment A?', 'How many main entrance doors?', 'How many door leaves?', 'How many rooms excluding balconies?', 'How many windows on floor 2?'])
def test_local_parser_never_silently_loses_scope_or_unit(question):
    assert known_form(question) is None


def test_hosted_compiler_cannot_return_scalar_or_invent_extra_answer():
    with pytest.raises(ValueError):
        hosted_plan('count',scene(),lambda *args:{'answer':99})


def test_refinement_revisions_before_answer_and_failure_preserves_scene(tmp_path):
    store=SceneStore(tmp_path)
    s=scene()
    store.save(s)
    def inspect(*args):
        return {'objects':[{'bbox':[50,100,100,200],'status':'supported','reason':'visible swing'}], 'searched_entire_tile':True,'uncertainty':''}
    new=refine(s,drawing(),'door',inspect,store)
    assert new.revision==2 and execute(new,plan())['value']==1
    def incomplete(*args):
        return {'objects':[], 'searched_entire_tile':False,'uncertainty':'unreadable'}
    with pytest.raises(ValueError):
        refine(new,drawing(),'door',incomplete,store)
    assert store.load(s.key).revision==2
    store.close()


def test_tile_coverage_and_recipe_identity():
    regions=tiles(3200,2000)
    from shapely.geometry import box
    from shapely.ops import unary_union
    assert unary_union([box(*r) for r in regions]).area==3200*2000
    p=drawing()
    assert scene_key(p,0,recipe()) != scene_key(p,1,recipe())
    assert scene_key(p,0,recipe()) != scene_key(p,0,{'reader':'new'})


def test_profile_dispatch_keeps_qualified_policy(monkeypatch):
    import agent_pipeline
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE','qualified-v6')
    request=AgentRequest(question='How many doors?',allow_gemini=True,allow_nemotron=False)
    assert agent_pipeline.ask('id',drawing(),request)['status']=='not_authorized'
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE','scene-v1')
    monkeypatch.setattr('scene_agent.answer_scene',lambda *args,**kwargs:{'scene_dispatch':True})
    assert agent_pipeline.ask('id',drawing(),request)=={'scene_dispatch':True}


def test_user_correction_api_revision_source_bounds_and_recalculation(tmp_path,monkeypatch):
    import app
    from fastapi.testclient import TestClient
    from scene_agent import stored_scene
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE','scene-v1')
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path/'api-scene'))
    monkeypatch.delenv('PLANPROOF_SCENE_MODEL_SPECS',raising=False)
    uploaded=app.register_image(drawing().png,1)
    client=TestClient(app.app)
    url=f'/api/v1/documents/{uploaded.document_id}/scene'
    assert client.get(url).status_code==404
    _,page=app.get_page(uploaded.document_id)
    store,_=stored_scene(page)
    store.save(build_scene(page,0,recipe()))
    body={'expected_revision':1,'upsert':[fact().model_dump()],'confirm_complete_categories':['door'],'note':'Source checked by user'}
    assert client.patch(url,json=body).json()['revision']==2
    assert client.patch(url,json=body).status_code==409
    ask_url=f'/api/v1/documents/{uploaded.document_id}/ask'
    result=client.post(ask_url,json={'question':'How many doors are there?'}).json()
    assert result['answer']['answer']==1 and result['computation']['scene_revision']==2
    bad={**body,'expected_revision':2,'upsert':[fact().model_dump()|{'bbox':[0,0,99999,99999]}]}
    assert client.patch(url,json=bad).status_code==422
    assert client.get(url).json()['revision']==2
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE','qualified-v6')
    assert client.get(url).status_code==404


def test_selective_specialist_preserves_normalized_coordinates_and_consent(tmp_path):
    from types import SimpleNamespace
    from scene_specialist import SelectiveInspector
    compiler=SimpleNamespace(pricing={'nemotron':{'model':'test-model','source_url':'https://example.invalid/tariff','observed_at':'test-only','max_call_eur':.1}},
                             ledger=SpendLedger(tmp_path/'cost.db'))
    class Service:
        service=SimpleNamespace(backends={'feedback':SimpleNamespace(settings={'model':'test-model'})})
        def inspect(self,*args,**kwargs):
            return {'status':'ok','result':{'status':'observed','scope_complete':True,'objects':[{'bbox':[20,10,40,30],'status':'supported','reason':'clear swing'}]}}
    request=AgentRequest(question='count',allow_nemotron=True)
    inspect=SelectiveInspector(request,compiler,drawing(),Service)
    result=inspect('door',drawing().png,0)
    assert result['objects'][0]['bbox']==[100,100,200,300]
    assert inspect.calls==1
    compiler.inspect=lambda *args:{'used':'gemini'}
    request.allow_nemotron=False
    assert inspect('door',drawing().png,0)=={'used':'gemini'}
    assert inspect.calls==1


def test_explicit_tile_assumptions_are_host_bound_and_unit_checked():
    from scene_planner import explicit_assumptions
    question='How many 60 x 60 cm tiles do I need for room 1.01 allowing 10% waste?'
    p=known_form(question)
    s=scene()
    s.objects.append(fact('r','room',number='1.01',quantities={'m2':24}))
    assumptions,units=explicit_assumptions(question)
    result=execute(s,p,assumptions,units)
    assert result['value']==74 and result['method']=='estimated'
    p.assumptions['waste']=.5
    with pytest.raises(MissingEvidence):
        execute(s,p,assumptions,units)


def test_native_multiline_text_keeps_separate_measurement_anchors():
    doc=pymupdf.open()
    pdf=doc.new_page(width=200,height=100)
    pdf.draw_rect([5,5,195,95],fill=(.9,.9,.9))
    pdf.insert_text((20,30),'Office\n18 m2')
    raw=doc.tobytes()
    pix=pdf.get_pixmap()
    p=Page(pix.tobytes('png'),{},200,100,sha256(raw).hexdigest(),sha256(pix.samples).hexdigest(),
           vector_regions=({'polygon':[[25,50],[975,50],[975,950],[25,950]]},),pdf_bytes=raw)
    s=build_scene(p,0,recipe())
    assert execute(s,known_form('What is the printed area of Office in m2?'))['value']==18
    assert any(o.label=='18 m2' for o in s.objects)
    doc.close()


def test_observer_failure_does_not_change_answer(tmp_path,monkeypatch):
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path/'trace'))
    store=SceneStore(tmp_path/'scene')
    p=drawing()
    config=recipe()
    s=build_scene(p,0,config)
    s.coverage=[Coverage(category='door',status='searched',reader='test')]
    store.save(s)
    def observer(*args,**kwargs):
        raise RuntimeError('telemetry offline')
    result=answer_scene(p,AgentRequest(question='How many doors?'),store=store,observer=observer)
    assert result['answer']['answer']==0
    store.close()


def test_planned_question_cache_survives_restart_and_invalidates_revision(tmp_path,monkeypatch):
    from scene_edits import correct
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path/'traces'))
    store=SceneStore(tmp_path/'scenes')
    s=scene()
    store.save(s)
    class Compiler:
        calls=0
        def __call__(self,*args):
            self.calls+=1
            return plan().model_dump()
    compiler=Compiler()
    request=AgentRequest(question='Give me the number of door symbols.',allow_gemini=True)
    first=answer_scene(drawing(),request,store=store,compiler=compiler)
    assert first['answer']['answer']==2 and compiler.calls==1
    store.close()
    store=SceneStore(tmp_path/'scenes')
    assert answer_scene(drawing(),request,store=store,compiler=compiler)['answer']['answer']==2
    assert compiler.calls==1
    correct(store,s,{'expected_revision':1,'remove_ids':['d1'],'note':'Duplicate removed'})
    assert answer_scene(drawing(),request,store=store,compiler=compiler)['answer']['answer']==1
    assert compiler.calls==2
    store.close()


def test_model_hash_guard_and_exact_letterbox_class_routing(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np
    from scene_readers import detect
    general=tmp_path/'general.onnx'
    special=tmp_path/'special.onnx'
    general.write_bytes(b'fake general test graph')
    special.write_bytes(b'fake specialist test graph')
    base={'model':general.name,'input':{'shape':[1,3,1280,1280],'name':'images'},'output':{'name':'output0'},
          'classes':['door','window'],'thresholds':{'door':.8,'window':.5},'thresholds_onnx_path':{'door':.2,'window':.5}}
    first=tmp_path/'general.json'
    second=tmp_path/'special.json'
    first.write_text(json.dumps(base))
    second.write_text(json.dumps(base|{'model':special.name,'serve_classes':['window']}))
    class Session:
        def __init__(self,path,**kwargs):
            self.special='special' in path
        def run(self,outputs,inputs):
            data=inputs['images']
            assert data.shape==(1,3,1280,1280) and data.dtype==np.float32
            assert data[0,0,0,0]==pytest.approx(114/255)
            # The graph keeps two doors at IoU.6. Do not apply an additional
            # same-view IoU.5 suppression after the already calibrated graph NMS.
            rows=[[64,384,128,448,.7,0],[80,384,144,448,.7,0],[192 if self.special else 64,384,256 if self.special else 128,448,.9,1],[0,0,0,0,0,0]]
            return [np.array([rows],dtype=np.float32)]
    monkeypatch.setitem(sys.modules,'onnxruntime',SimpleNamespace(SessionOptions=lambda:SimpleNamespace(),InferenceSession=Session))
    detected=detect(drawing().png,[first,second])
    assert detected['coverage']==['door','window']
    assert len(detected['objects'])==3
    window=next(o for o in detected['objects'] if o['category']=='window')
    assert window['bbox']==pytest.approx([30,10,40,20])
    first.write_text(json.dumps(base|{'weights_sha256':'wrong hash'}))
    with pytest.raises(ValueError,match='hash'):
        recipe([first])


def test_source_region_transcription_and_unknown_outdoor_membership():
    s=scene()
    s.objects.append(fact('t','text',label='1.01'))
    p=known_form('What room number is printed inside page region [0, 0, 200, 300] (normalized 0..1000)? Return only the number.')
    assert execute(s,p)['value']=='1.01'
    with pytest.raises(MissingEvidence):
        execute(s,plan(outdoor=False))


def test_wrong_class_ids_and_unknown_role_labels_never_become_zero():
    s=scene()
    with pytest.raises(MissingEvidence,match='category'):
        execute(s,plan(ids=['page']))
    with pytest.raises(MissingEvidence,match='attribute'):
        execute(s,plan(label='main entrance'))
    s.objects[1].label='main entrance'
    s.objects[2].label='internal'
    assert execute(s,plan(label='main entrance'))['value']==1


def test_source_anchor_correction_invalidates_dependent_quantity(tmp_path):
    from scene_edits import correct
    s=scene()
    s.objects += [fact('area-text','text',label='24 m2'),fact('r','room',number='1.01',quantities={'m2':24},evidence_ids=['area-text'])]
    store=SceneStore(tmp_path)
    store.save(s)
    edited=fact('area-text','text',label='18 m2')
    revised=correct(store,s,{'expected_revision':1,'upsert':[edited.model_dump()],'note':'Printed value corrected'})
    with pytest.raises(MissingEvidence,match='dependent'):
        execute(revised,known_form('What is the area of room 1.01?'))
    repaired=fact('r','room',number='1.01',quantities={'m2':18},evidence_ids=['area-text'])
    revised=correct(store,revised,{'expected_revision':2,'upsert':[repaired.model_dump()],'note':'Measurement repaired from corrected source'})
    assert execute(revised,known_form('What is the area of room 1.01?'))['value']==18
    store.close()


def test_painted_over_and_white_on_white_pdf_text_cannot_supply_quantities():
    from scene_native import visible_lines
    doc=pymupdf.open()
    pdf=doc.new_page(width=250,height=150)
    pdf.insert_text((20,30),'999 m2')
    pdf.draw_rect([10,10,120,40],fill=(1,1,1),color=(1,1,1))
    pdf.insert_text((20,70),'888 m2',color=(1,1,1))
    pdf.insert_text((20,110),'24 m2')
    payload=doc.tobytes()
    pix=pdf.get_pixmap()
    page=Page(pix.tobytes('png'),{},250,150,sha256(payload).hexdigest(),sha256(pix.samples).hexdigest(),pdf_bytes=payload)
    labels=[line['text'] for line in visible_lines(page)]
    assert labels==['24 m2']
    doc.close()


def test_fill_only_pdf_paths_do_not_become_dimension_strokes_or_crash_native_rooms():
    from app import register_page,get_page
    from scene_native import dimension_lines
    from scene_readers import build_scene,recipe
    with pymupdf.open() as doc:
        pdf=doc.new_page(width=300,height=250)
        pdf.draw_rect([20,50,260,220],color=None,fill=(.97,.97,.97))
        pdf.insert_text((60,110),'Kitchen')
        pdf.insert_text((60,130),'24 m2')
        pdf.draw_line((20,235),(260,235),width=.5)
        pdf.draw_line((280,50),(280,220),width=3)
        assert any(p['width'] is None for p in pdf.get_drawings())
        uploaded=register_page(doc.tobytes(),1)
    _,page=get_page(uploaded.document_id)
    assert len(dimension_lines(page))==1
    assert len(dimension_lines(page,walls=True))==1
    snapshot=build_scene(page,0,recipe([]))
    assert execute(snapshot,known_form('What is the printed area of Kitchen in m2?'))['value']==24


def test_usage_accounting_keeps_unknown_counts_reserved_and_includes_thinking():
    from scene_budget import usage_upper_bound
    rates={'input_eur_per_million':4,'output_eur_per_million':20}
    assert usage_upper_bound({},rates) is None
    assert usage_upper_bound({'prompt_token_count':None,'candidates_token_count':20},rates) is None
    assert usage_upper_bound({'prompt_tokens':100,'completion_tokens':20},rates)==pytest.approx(.0008)
    assert usage_upper_bound({'prompt_token_count':100,'candidates_token_count':20,'thoughts_token_count':30,'total_token_count':160},rates)==pytest.approx(.0016)
