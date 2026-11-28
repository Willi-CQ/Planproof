"""Independent synthetic label predicates, not publisher accuracy fixtures."""
import pytest

from scene_contracts import Coverage,DrawingScene,Fact
from scene_intent import count_plan,guard_plan,source_value_plan
from scene_query import MissingEvidence,QueryPlan,execute


def inventory(label="Café d'art",status='searched'):
    page=Fact(id='page',category='page',bbox=[0,0,100,100],method='vector',reader='synthetic')
    words=Fact(id='printed',category='text',label=label,bbox=[10,10,40,20],method='printed',reader='synthetic',evidence_ids=['page'])
    room=Fact(id='room1',category='room',label=label,bbox=[5,5,45,45],method='vector',reader='synthetic',evidence_ids=['printed'])
    other=Fact(id='room2',category='room',label='Workshop',bbox=[50,5,95,45],method='vector',reader='synthetic',evidence_ids=['page'])
    fixture=Fact(id='sink',category='sink',bbox=[12,22,18,30],method='detected',reader='synthetic',evidence_ids=['page'])
    return DrawingScene(key='synthetic-labels',source_sha256='synthetic',raster_sha256='synthetic',page_index=0,
                        width=100,height=100,recipe={},objects=[page,words,room,other,fixture],
                        coverage=[Coverage(category='room',status=status,reader='synthetic'),
                                  Coverage(category='sink',status='searched',reader='synthetic')])


@pytest.mark.parametrize('question,label',[
    ("How many rooms labelled 'Café d'art' are there on this floor?","Café d'art"),
    ('Count rooms labeled "Café d’art"','Café d’art'),
    ('How many rooms named ‘Owner’s studio’ are shown on this drawing?','Owner’s studio'),
    ('How many rooms with the designation “Repair  bay” are there?','Repair  bay'),
    ('Wie viele Räume mit der Bezeichnung «Atelier Nord» gibt es in diesem Geschoss?','Atelier Nord'),
    ('Zähle alle Räume namens „Kleines Büro“ auf diesem Grundriss','Kleines Büro'),
    ('Wie viele Zimmer beschriftet mit ‚Archiv‘ sind auf diesem Grundriss eingezeichnet?','Archiv'),
    ("Combien de pièces portant la désignation « Café d'art » y a-t-il à cet étage ?","Café d'art"),
    ('Combien de pièces appelées “Studio Est” sur ce plan ?','Studio Est'),
    ('Count rooms called "excluding storage"','excluding storage'),
])
def test_literal_spelling_and_quoted_bookends_preserved(question,label):
    scene=inventory(label)
    plan=count_plan(question,scene,'count')
    assert plan is not None
    selection=next(iter(plan.queries.values())).selection
    assert selection.category=='room'
    assert selection.label==label
    result=execute(scene,guard_plan(question,scene,plan,'count'))
    assert result['value']==1
    assert set(result['object_ids'])=={'room1','printed'}
    assert result['steps'][0]['object_ids']==result['object_ids']
    assert result['plan']['queries']['q0']['selection']['label']==label


@pytest.mark.parametrize('question',[
    'How many rooms labelled "Sink" are there?',
    'Wie viele Räume mit der Bezeichnung «Sink» gibt es in diesem Geschoss?',
    'Combien de pièces portant le nom «Sink» y a-t-il à cet étage?',
])
def test_literal_sink_label_is_not_a_fixture_count(question):
    scene=inventory('Sink')
    plan=count_plan(question,scene)
    assert next(iter(plan.queries.values())).selection.category=='room'
    unsafe=QueryPlan.model_validate({'queries':{'q0':{'operation':'count','selection':{'category':'sink'}}},'unit':'count'})
    with pytest.raises(ValueError,match='meaning'):
        guard_plan(question,scene,unsafe)


@pytest.mark.parametrize('question',[
    'Count sinks labelled "Workshop"',
    'Count rooms labelled "Workshop" excluding the largest one',
    'Count rooms labelled "Workshop" with windows',
    'Count rooms labelled "Workshop" in apartment "B"',
    'Count rooms labelled "Workshop" or "Store"',
    'Count rooms labelled "Workshop\' ',
    'Count rooms labelled «Workshop”',
    'Count rooms labelled ""',
    'Count rooms labelled "Workshop" only on the north side',
    'Wie viele Räume mit der Bezeichnung «Werkstatt» gibt es in diesem Geschoss außer Lager?',
    'Combien de pièces appelées «Atelier» y a-t-il à cet étage avec fenêtres?',
    'Count rooms called "A\nB"',
    'Count rooms called "'+'x'*257+'"',
])
def test_unknown_conditions_invalid_literals_and_changed_ontology_refuse(question):
    assert count_plan(question,inventory()) is None


def test_literal_count_requires_complete_room_inventory_and_attribute_evidence():
    question='Count rooms labelled "Café d’art"'
    scene=inventory('Café d’art','partial')
    plan=count_plan(question,scene)
    assert plan is not None
    with pytest.raises(MissingEvidence,match='completely searched: room'):
        execute(scene,plan)
    scene.coverage[0].status='searched'
    scene.objects[3].label=''
    with pytest.raises(MissingEvidence,match='every candidate: label'):
        execute(scene,plan)


def test_zero_literal_count_retains_source_page_and_never_reads_fixture_class():
    scene=inventory('Workshop')
    result=execute(scene,count_plan('Count rooms labelled "Absent"',scene))
    assert result['value']==0
    assert result['object_ids']==['page']


@pytest.mark.parametrize('label,rendered',[
    ("L'atelier","L'atelier"),("L'atelier",'"L\'atelier"'),
    ('L’atelier','«L’atelier»'),('Owner’s studio','‘Owner’s studio’'),
])
def test_printed_quantity_preserves_apostrophes_in_parenthetical_labels(label,rendered):
    scene=inventory(label,'partial')
    scene.objects[2].number='9.44'
    scene.objects[2].quantities={'m2':18}
    scene.objects[2].method='printed'
    scene.objects[2].attributes['area_basis']='generic'
    question=f'What is the printed area of room 9.44({rendered}) in m²?'
    plan=source_value_plan(question,scene,'m2')
    assert plan.queries['q'].selection.label==label
    assert execute(scene,guard_plan(question,scene,plan,'m2'))['value']==18


@pytest.mark.parametrize('label,rendered',[
    ("Chef's studio","'Chef's studio'"),('Chef’s studio','‘Chef’s studio’'),
    ('No entry without escort','«No entry without escort»'),
    ('Office in room 22','"Office in room 22"'),
])
def test_scope_literals_preserve_apostrophes_and_hide_keyword_contents(label,rendered):
    scene=inventory(label)
    scene.objects[4].parent='room1'
    question=f'Count sinks in room {rendered}'
    plan=count_plan(question,scene)
    assert plan is not None
    assert plan.queries['q0'].selection.within=='room1'
    result=execute(scene,guard_plan(question,scene,plan))
    assert result['value']==1
    assert {'sink','room1','printed'}<=set(result['object_ids'])


@pytest.mark.parametrize('question',[
    'What is the area of room 9.44 ("L\'atelier») in m2?',
    'What is the area of room 9.44 (L\'atelier) excluding storage?',
    'What is the area of room 9.44 (L\'atelier) with a window?',
    'What is the area of room 9.44 () in m2?',
    'What is the area of room 9.44 ('+'x'*257+') in m2?',
])
def test_quantity_label_bounds_and_residual_conditions_refuse(question):
    assert source_value_plan(question,inventory()) is None


def test_scope_malformed_unknown_and_additional_conditions_never_drop():
    scene=inventory("Chef's studio")
    scene.objects[4].parent='room1'
    for question in ('Count sinks in room «Chef\'s studio”',
                     'Count sinks in room "Missing"',
                     'Count sinks in room "Chef\'s studio" with hot water',
                     'Count sinks in room "'+'x'*257+'"'):
        assert count_plan(question,scene) is None
