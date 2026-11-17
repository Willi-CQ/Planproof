from types import SimpleNamespace

import pytest

from scene_contracts import Coverage,DrawingScene,Fact
from scene_offline_planner import local_plan
from scene_query import execute,MissingEvidence


def scene():
    return DrawingScene(key='fixture',source_sha256='fixture',raster_sha256='fixture',page_index=0,width=100,height=100,recipe={},
                        objects=[Fact(id='page',category='page',bbox=[0,0,100,100],reader='fixture',method='vector'),
                                 Fact(id='door',category='door',bbox=[10,10,20,20],reader='fixture',method='detected'),
                                 Fact(id='window',category='window',bbox=[30,10,40,20],reader='fixture',method='detected'),
                                 Fact(id='room',category='room',bbox=[1,1,80,80],reader='fixture',method='printed',number='3.20',label='Balkon',quantities={'m2':12},attributes={'area_basis':'net'})],
                        coverage=[Coverage(category=c,status='searched',reader='fixture') for c in ('door','window')])


@pytest.mark.parametrize('question',[
    'How many doors are shown on this floor plan?',
    'Wie viele Türen sind auf diesem Grundriss dargestellt?',
    'Kuinka monta ovea pohjapiirustukseen on piirretty?',
    'Combien de portes sont dessinées sur ce plan?',
])
def test_local_count_languages(question):
    s=scene()
    assert execute(s,local_plan(question,s,'count'))['value']==1


@pytest.mark.parametrize('question',[
    'What is the net area of room 3.20 (Balkon) in m²?',
    'Wie gross ist die Nettofläche von Raum 3.20 («Balkon») in m²?',
    'Quelle est la surface nette de la pièce 3.20 (Balkon) en m²?',
])
def test_local_printed_area_languages(question):
    s=scene()
    assert execute(s,local_plan(question,s,'m2'))['value']==12


def test_local_combined_counts_and_comparisons():
    s=scene()
    assert execute(s,local_plan('How many doors and windows are shown on this plan?',s))['value']==2
    assert execute(s,local_plan('How many more doors than windows are shown on this plan?',s))['value']==0


@pytest.mark.parametrize('question',[
    'How many door leaves are there?',
    'How many main entrance doors are there?',
    'How many storeys does the entire building have?',
    'How many windows on floor 2?',
    'Wie viele Türen ohne Balkontüren sind dargestellt?',
    'How many doors are in apartment missing?',
])
def test_local_grammar_never_silently_drops_qualifiers(question):
    assert local_plan(question,scene()) is None


def test_unknown_label_is_not_ignored_by_numbered_area_lookup():
    s=scene()
    plan=local_plan('What is the net area of room 3.20 (Kitchen) in m2?',s)
    with pytest.raises(MissingEvidence):
        execute(s,plan)


def test_all_hosted_boundaries_reject_offline_without_transport(monkeypatch,tmp_path):
    monkeypatch.setenv('PLANPROOF_SCENE_OFFLINE','true')
    from planproof_feedback.offline import ProvidersDisabled
    from planproof_feedback.client import NemotronClient,ProviderError
    from scene_agent import HostedCompiler
    from gemini_transport import ProviderFailure
    from question_agent import GeminiTransport
    from gemini_review import review_disagreement
    import app
    def network(*args,**kwargs):
        pytest.fail('Offline runtime tried hosted transport')
    monkeypatch.setattr(app,'urlopen',network)
    assert app.read_with_gemini(b'fixture','FD-12')=='unavailable'
    assert review_disagreement(b'fixture',[],0,None,'unused','unused').status=='disabled'
    with pytest.raises(ProvidersDisabled):
        HostedCompiler(SimpleNamespace(allow_gemini=True),tmp_path)
    client=NemotronClient({'base_url':'https://example.invalid/v1'},'unused',opener=SimpleNamespace(open=network))
    with pytest.raises(ProviderError,match='local-only'):
        client._request('/chat/completions',{})
    transport=GeminiTransport('unused','unused')
    monkeypatch.setattr(transport,'_generate_async',network)
    with pytest.raises(ProviderFailure,match='OfflineMode'):
        transport.generate([],[])
    transport.close()


def test_local_runtime_strips_credentials_and_serves_unchanged_static_ui(tmp_path,monkeypatch):
    import os
    from fastapi.testclient import TestClient
    from scene_offline_runtime import configure_local,local_app
    monkeypatch.setattr(os,'environ',dict(os.environ))
    os.environ['GEMINI_API_KEY']='synthetic test credential'
    os.environ['NVIDIA_NEMOTRON_KEY']='synthetic test credential'
    configure_local(tmp_path/'state',[])
    assert 'GEMINI_API_KEY' not in os.environ and 'NVIDIA_NEMOTRON_KEY' not in os.environ
    assert os.environ['PLANPROOF_SCENE_OFFLINE']=='true'
    ui=tmp_path/'ui'
    ui.mkdir()
    (ui/'index.html').write_text('<h1>Unchanged fixture UI</h1>')
    client=TestClient(local_app(ui))
    assert client.get('/').text=='<h1>Unchanged fixture UI</h1>'
    assert client.get('/assets/missing.js').status_code==404
    status=client.get('/api/v1/agent').json()
    assert status['configured'] and status['offline']
    assert not status['connection_verified']


def test_capsule_refuses_unpinned_cached_weights(tmp_path):
    from scene_offline_runtime import prepare_models
    name='floorplan-yolo11m-1280'
    (tmp_path/(name+'.json')).write_text('{"model":"changed.onnx"}')
    (tmp_path/(name+'.onnx')).write_bytes(b'not a model')
    with pytest.raises(ValueError,match='pin'):
        prepare_models(tmp_path,tmp_path/'output')
