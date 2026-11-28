"""Independent source-area contracts; synthetic values are not QA gold labels."""
from types import SimpleNamespace

import pytest

from scene_contracts import Coverage,DrawingScene,Fact
from scene_intent import area_plan,guard_area_plan,guard_plan,source_value_plan
from scene_planner import hosted_plan,known_form
from scene_query import MissingEvidence,QueryPlan,execute


def source_scene(status='searched',basis='net',method='printed'):
    page=Fact(id='page',category='page',bbox=[0,0,100,100],method='vector',reader='synthetic')
    apartment=Fact(id='apt',category='apartment',number='B',label='Unit B',bbox=[1,1,99,99],
                   quantities={'m2':77},attributes={'area_basis':'net'},method='printed',reader='synthetic',evidence_ids=['page'])
    objects=[page,apartment]
    for index,(label,quantity) in enumerate((("Artist's workshop",6),("Artist's workshop",8),('Hall',10))):
        text=Fact(id=f't{index}',category='text',label=f'{quantity} m²',bbox=[5+index*30,10,20+index*30,20],
                  method='printed',reader='synthetic',evidence_ids=['page'])
        room=Fact(id=f'r{index}',category='room',number=f'7.{11+index}',label=label,parent='apt',
                  bbox=[2+index*30,2,29+index*30,80],quantities={'m2':quantity},
                  attributes={'area_basis':basis} if basis is not None else {},method=method,reader='synthetic',evidence_ids=[text.id])
        objects.extend((text,room))
    return DrawingScene(key='synthetic-area',source_sha256='synthetic',raster_sha256='synthetic',page_index=0,
                        width=100,height=100,recipe={},objects=objects,
                        coverage=[Coverage(category='room',status=status,reader='synthetic'),
                                  Coverage(category='apartment',status='partial',reader='synthetic')])


def room(scene,index=0):
    return next(obj for obj in scene.objects if obj.id==f'r{index}')


@pytest.mark.parametrize('question,basis',[
    ('What is the net floor area of room 7.11?', 'net'),
    ('Give the printed net floor area of room 7.11 in m²','printed_net'),
    ('What is the gross floor area of room 7.11?', 'gross'),
    ('What is the derived gross area of room 7.11?', 'derived_gross'),
    ('What is the floor area of room 7.11?', 'generic'),
    ('Wie groß ist die Nettofläche des Raums 7.11?', 'net'),
    ('Wie gross ist die Bruttofläche von Zimmer 7.11?', 'gross'),
    ('Wie gross ist die Fläche des Raums 7.11?', 'generic'),
    ('Quelle est la surface nette de la pièce 7.11?', 'net'),
    ('Quelle est la superficie brute de la pièce 7.11?', 'gross'),
    ('Mikä on huoneen 7.11 pinta-ala m²?', 'generic'),
])
def test_composed_request_basis_is_typed_instead_of_discarded(question,basis):
    plan=area_plan(question,source_scene())
    assert plan is not None
    assert plan.queries['q'].area_basis==basis
    assert plan.queries['q'].selection.number=='7.11'
    assert plan.queries['q'].sum_mode=='single_source'


@pytest.mark.parametrize('requested,recorded,method',[
    ('net','net','printed'),('gross','gross','printed'),('printed','generic','printed'),
    ('derived','derived','geometry'),('printed net','net','printed'),('derived net','net','geometry'),
])
def test_matching_recorded_basis_executes_with_original_quantity_anchors(requested,recorded,method):
    scene=source_scene('partial',recorded,method)
    question=f'What is the {requested} floor area of room 7.11?'
    plan=source_value_plan(question,scene)
    result=execute(scene,guard_plan(question,scene,plan))
    assert result['value']==6
    assert result['object_ids']==['r0','t0']
    assert result['plan']['queries']['q']['area_basis']==requested.replace(' ','_')


@pytest.mark.parametrize('requested,recorded,method',[
    ('net',None,'printed'),('net','generic','printed'),('net','gross','printed'),
    ('gross','net','printed'),('printed','derived','geometry'),('printed','net','geometry'),
    ('derived','net','printed'),('derived','generic','geometry'),('printed net','generic','printed'),
])
def test_unknown_incompatible_or_wrong_source_basis_cannot_produce_a_number(requested,recorded,method):
    scene=source_scene('partial',recorded,method)
    plan=area_plan(f'What is the {requested} area of room 7.11?',scene)
    with pytest.raises(MissingEvidence):
        execute(scene,plan)


def test_generic_single_source_behavior_remains_available_without_basis_annotation():
    scene=source_scene('partial',None,'geometry')
    room(scene).quantities['m2']=24
    question='What is the area of room 7.11?'
    plan=guard_area_plan(question,scene,known_form(question))
    assert execute(scene,plan)['value']==24


def test_legacy_known_form_and_hosted_shape_cannot_drop_printed_or_net_requirements():
    scene=source_scene('partial','derived','geometry')
    # Both the early known-form path and a generic hosted plan retain basis.
    room(scene).label='Studio'
    question='What is the printed area of Studio?'
    generic=known_form(question)
    assert generic.queries['q'].area_basis=='printed'
    guarded=guard_area_plan(question,scene,generic)
    assert guarded.queries['q'].area_basis=='printed'
    with pytest.raises(MissingEvidence,match='printed'):
        execute(scene,guarded)
    question='What is the net floor area of room 7.11?'
    generic=QueryPlan.model_validate({'queries':{'q':{'operation':'sum','selection':{'category':'room','number':'7.11'},'quantity':'m2'}},'unit':'m2'})
    assert guard_area_plan(question,scene,generic).queries['q'].area_basis=='net'
    with pytest.raises(ValueError,match='area meaning'):
        generic.queries['q'].selection.number='7.12'
        guard_area_plan(question,scene,generic)


def test_qualified_area_unknown_conditions_and_incompatible_units_refuse():
    scene=source_scene()
    for question in ('What is the net gross area of room 7.11?',
                     'What is the printed derived area of room 7.11?',
                     'What is the net floor area of room 7.11 excluding storage?',
                     'What is the net floor area of room 7.11 with a north window?'):
        assert area_plan(question,scene) is None
        with pytest.raises(ValueError,match='area semantics'):
            guard_area_plan(question,scene,known_form('What is the area of room 7.11?'))
    assert area_plan('What is the area of room 7.11?',scene,'m') is None
    with pytest.raises(ValueError,match='unit'):
        guard_area_plan('What is the area of room 7.11 in m2?',scene,known_form('What is the area of room 7.11?'),'text')
    plan=area_plan('What is the area of room 7.11?',scene,'ft2')
    assert execute(scene,plan)['value']==pytest.approx(6*10.76391041671,abs=1e-6)
    room(scene).quantities={'m':6}
    with pytest.raises(MissingEvidence,match='measurement is missing'):
        execute(scene,plan)


def test_explicit_apartment_total_is_not_replaced_by_available_room_sum():
    scene=source_scene('partial')
    question='What is the net floor area of apartment "B" in m²?'
    plan=area_plan(question,scene)
    assert plan.queries['q'].selection.ids==['apt']
    assert execute(scene,plan)['value']==77
    scene.objects[1].quantities={}
    with pytest.raises(MissingEvidence,match='measurement is missing'):
        execute(scene,plan)


def test_label_total_sums_every_matching_recorded_quantity_with_evidence():
    scene=source_scene()
    question='What is the total net floor area of all rooms labelled "Artist\'s workshop" on this drawing?'
    plan=area_plan(question,scene)
    assert plan.queries['q'].sum_mode=='aggregate'
    result=execute(scene,guard_plan(question,scene,plan))
    assert result['value']==14
    assert result['object_ids']==['r0','r1','t0','t1']
    room(scene,1).quantities={}
    with pytest.raises(MissingEvidence,match='measurement is missing'):
        execute(scene,plan)


def test_aggregate_requires_complete_search_attributes_and_matching_basis():
    scene=source_scene('partial')
    question='What is the total net area of all rooms labelled "Artist\'s workshop"?'
    plan=area_plan(question,scene)
    with pytest.raises(MissingEvidence,match='completely searched'):
        execute(scene,plan)
    scene.coverage[0].status='searched'
    room(scene,2).label=''
    with pytest.raises(MissingEvidence,match='every candidate: label'):
        execute(scene,plan)
    room(scene,2).label='Hall'
    room(scene,1).attributes['area_basis']='gross'
    with pytest.raises(MissingEvidence,match='basis does not match'):
        execute(scene,plan)


def test_aggregate_scope_requires_all_membership_and_cites_selected_apartment():
    scene=source_scene()
    plan=area_plan('What is the total net floor area of all rooms in apartment "B"?',scene)
    result=execute(scene,plan)
    assert result['value']==24
    assert {'apt','page'}<=set(result['object_ids'])
    room(scene,2).parent=None
    with pytest.raises(MissingEvidence,match='Unassigned'):
        execute(scene,plan)


def test_aggregate_zero_requires_complete_search_and_source_anchor():
    scene=source_scene()
    plan=area_plan('What is the total area of all rooms labelled "Absent"?',scene)
    result=execute(scene,plan)
    assert result['value']==0
    assert result['object_ids']==['page']
    assert result['steps'][0]['object_ids']==['page']
    scene.coverage[0].status='partial'
    with pytest.raises(MissingEvidence,match='completely searched'):
        execute(scene,plan)
    scene.objects=[scene.objects[0]]
    scene.coverage[0].status='searched'
    assert execute(scene,plan)['value']==0
    scene.objects=[]
    with pytest.raises(MissingEvidence,match='source evidence'):
        execute(scene,plan)


def test_single_source_label_never_silently_becomes_an_aggregate():
    scene=source_scene('partial')
    plan=area_plan('What is the net area of rooms labelled "Artist\'s workshop"?',scene)
    assert plan.queries['q'].sum_mode=='single_source'
    with pytest.raises(MissingEvidence,match='ambiguous'):
        execute(scene,plan)


def test_area_fields_are_invalid_for_nonarea_operations():
    with pytest.raises(ValueError,match='Area basis'):
        QueryPlan.model_validate({'queries':{'q':{'operation':'count','selection':{'category':'room'},'area_basis':'net'}}})
    with pytest.raises(ValueError,match='Aggregate mode'):
        QueryPlan.model_validate({'queries':{'q':{'operation':'count','selection':{'category':'room'},'sum_mode':'aggregate'}}})


def test_standalone_hosted_and_offline_compilers_cannot_bypass_area_semantics():
    from scene_offline_planner import local_plan
    scene=source_scene('partial','generic')
    question='What is the net floor area of room 7.11?'
    raw={'queries':{'q':{'operation':'sum','selection':{'category':'room','number':'7.11'},'quantity':'m2'}},'unit':'m2'}
    compiled=hosted_plan(question,scene,lambda *args:raw)
    assert compiled.queries['q'].area_basis=='net'
    with pytest.raises(MissingEvidence,match='basis does not match'):
        execute(scene,compiled)
    assert local_plan('What is the net area of room 7.11 («Hall")?',scene) is None


def test_online_agent_known_form_also_enforces_area_source_basis(tmp_path,monkeypatch):
    import scene_agent
    scene=source_scene('partial','derived','geometry')
    room(scene).label='Studio'
    monkeypatch.setenv('PLANPROOF_SCENE_OFFLINE','false')
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path))
    monkeypatch.setenv('PLANPROOF_SCENE_MODEL_SPECS','[]')
    monkeypatch.setenv('PLANPROOF_SCENE_STRUCTURAL','false')
    monkeypatch.delenv('PLANPROOF_SCENE_COMPILER_CAPSULE',raising=False)
    monkeypatch.setattr(scene_agent,'recipe',lambda *args:{})
    monkeypatch.setattr(scene_agent,'scene_key',lambda *args:'synthetic')
    store=SimpleNamespace(get_or_build=lambda *args:(scene,False),load_plan=lambda *args:None,save_plan=lambda *args:None)
    request=SimpleNamespace(question='What is the printed area of Studio?',unit='m2',mode='default',allow_gemini=False)
    result=scene_agent.answer_scene(SimpleNamespace(page_index=0),request,store=store)
    assert result['answer']['status']=='abstain'
    assert result['execution_diagnostics']['outcome']=='missing_evidence'
    assert result['gemini_calls']==0
