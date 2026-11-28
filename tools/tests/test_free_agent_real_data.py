"""Remote CPU fixtures for external data scope, geometry, labels and admission."""
import io
import json
import pickle
import tarfile
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator, ValidationError
from shapely.geometry import MultiPolygon, Polygon, box

from tools import free_agent_real_data as data


def svg(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'+body+'</svg>').encode()


@pytest.mark.parametrize('blocked', ['none', 'legacy_native', 'visible_native',
                                      'legacy_thumb', 'visible_thumb', 'legacy_png', 'visible_png'])
def test_cad_admission_uses_visible_ink_and_honors_legacy_exclusions(tmp_path, monkeypatch, blocked):
    from PIL import Image
    monkeypatch.setattr(data.tempfile, 'tempdir', str(tmp_path))
    image = Image.new('RGBA', (1200, 80), (5, 31, 19, 0))
    image.paste((255, 0, 0, 128), (100, 10, 900, 65))
    image.paste((20, 30, 40, 255), (1000, 10, 1150, 65))
    png = io.BytesIO()
    image.save(png, 'PNG')
    archive = tmp_path/'train.tar.xz'
    drawing = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 80">'
               b'<path semantic-id="3" instance-id="1" d="M1 1 L40 1 L40 40"/></svg>')
    with tarfile.open(archive, 'w:xz') as stream:
        for name, content in [('0001-0002.png', png.getvalue()), ('0001-0002.svg', drawing)]:
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            stream.addfile(entry, io.BytesIO(content))
    monkeypatch.setattr(data, 'CAD_ARCHIVE_SHA256', data.digest(archive))
    legacy = image.convert('RGB')
    # Construct the expected visible colors independently, including 50% opacity.
    visible = Image.new('RGB', image.size, 'white')
    visible.paste((255, 127, 127), (100, 10, 900, 65))
    visible.paste((20, 30, 40), (1000, 10, 1150, 65))
    excluded = {'group_ids': set(), 'decoded_sha256': set(), 'source_sha256': set()}
    for label, expected in [('legacy', legacy), ('visible', visible)]:
        if blocked == label+'_native':
            excluded['decoded_sha256'].add(data.benchmark_decoded_hash(expected))
        expected.thumbnail((960, 960))
        if blocked == label+'_thumb':
            excluded['decoded_sha256'].add(data.benchmark_decoded_hash(expected))
        if blocked == label+'_png':
            encoded = io.BytesIO()
            expected.save(encoded, 'PNG', optimize=False)
            excluded['source_sha256'].add(data.digest(encoded.getvalue()))
    writer = Mock()
    result = data.build_cad(archive, tmp_path, writer, excluded)
    if blocked != 'none':
        assert len(result['quarantine']) == 1
        writer.add.assert_not_called()
        return
    assert result['quarantine'] == []
    writer.add.assert_called_once()
    with Image.open(tmp_path/writer.add.call_args.args[3]) as actual:
        assert actual.size == visible.size and actual.convert('RGB').tobytes() == visible.tobytes()
    annotation = json.loads((tmp_path/writer.add.call_args.args[5]['annotation_path']).read_bytes())
    assert annotation['source_png_sha256'] == data.digest(png.getvalue())
    assert annotation['raster_policy'] == data.CAD_RASTER_POLICY


def test_instances_are_not_primitive_counts():
    raw=svg('<path semantic-id="9" instance-id="42" stroke-width="0" d="M10 10 L20 10 L20 20"/>'
            '<path semantic-id="9" instance-id="42" stroke-width="0" d="M10 10 L10 20 L20 20"/>'
            '<path semantic-id="1" instance-id="-1" d="M0 0 L100 0"/>')
    objects,frame=data.cad_objects(raw,(1200,1200))
    assert len(objects)==1
    assert objects[0]['category']=='window'
    assert objects[0]['bbox']==[100,100,200,200]
    assert frame['viewBox']==[0,0,100,100]


def test_inherited_transform_and_nonsquare_frame():
    raw=('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">'
         '<g transform="translate(20,10)"><path semantic-id="3" instance-id="3" '
         'stroke-width="0" d="M0 0 L20 0 L20 20 L0 20 Z"/></g></svg>').encode()
    objects,_=data.cad_objects(raw,(1000,500))
    assert objects[0]['bbox']==[100,100,200,300]


@pytest.mark.parametrize('body',[
    '<path semantic-id="9" instance-id="-1" d="M1 1 L4 4"/>',
    '<path semantic-id="99" instance-id="1" d="M1 1 L4 4"/>',
    '<image href="https://example.com/leak.png"/>',
    '<script>alert(1)</script>',
])
def test_unsafe_or_incomplete_annotations_refused(body):
    with pytest.raises(ValueError):
        data.cad_objects(svg(body),(100,100))


def test_off_page_annotation_not_invented_as_visible():
    raw=svg('<path semantic-id="9" instance-id="2" d="M110 110 L120 120"/>')
    with pytest.raises(ValueError,match='No visible'):
        data.cad_objects(raw,(100,100))


def test_render_holes_and_added_text_metadata():
    room=Polygon([(0,0),(100,0),(100,100),(0,100)],holes=[[(40,40),(60,40),(60,60),(40,60)]])
    plan={'bedroom':MultiPolygon([room]),'wall':MultiPolygon([box(-2,-2,0,102)]),
          'window':MultiPolygon([box(0,5,1,20)])}
    image,objects,frame=data.render_resplan(plan)
    assert image.size==(640,640)
    assert frame['metric_scale_available'] is False
    rooms=[o for o in objects if o['category']=='bedroom']
    assert len(rooms)==1 and rooms[0]['label']=='bedroom 1'
    assert 'label_bbox' in rooms[0]
    # Added OCR box is the actual text extent, not the whole room boundary.
    assert rooms[0]['label_bbox']!=rooms[0]['bbox']
    x0,y0,_,_=frame['source_bounds']
    hole=(round(frame['offset'][0]+(50-x0)*frame['scale']),round(frame['offset'][1]+(50-y0)*frame['scale']))
    assert image.getpixel(hole)==(255,255,255)


def test_unlabeled_room_types_and_front_doors_have_visible_semantic_key():
    from PIL import ImageColor
    plan={'bedroom':box(0,0,50,50),'kitchen':box(55,0,100,50),'front_door':box(0,55,5,65)}
    image,_,frame=data.render_resplan(plan)
    assert frame['semantic_legend_visible'] is True
    assert len(set(frame['semantic_palette'].values()))==len(frame['semantic_palette'])
    assert frame['semantic_palette']['front_door']!=frame['semantic_palette']['door']
    x0,y0,_,_=frame['source_bounds']
    point=(round(frame['offset'][0]+(5-x0)*frame['scale']),round(frame['offset'][1]+(5-y0)*frame['scale']))
    assert image.getpixel(point)==ImageColor.getrgb(frame['semantic_palette']['bedroom'])


def test_nullable_publisher_layers_are_preserved_without_crashing():
    plan={'bedroom':box(0,0,50,50),'window':None,'door':None}
    image,objects,_=data.render_resplan(plan)
    assert image.width==640 and len(objects)==1
    assert data.geometry_identity(plan)==data.geometry_identity(dict(plan))
    assert data.geometry_identity(plan)!=data.geometry_identity({'bedroom':plan['bedroom']})


def test_public_prompts_ignore_provenance_answer_fields():
    proof={'source_kind':'publisher_CAD_raster','image_size':[800,600],'coverage':'publisher_annotations',
           'secret_answer':'DO_NOT_INCLUDE_THIS_ANSWER'}
    router=data.public_router_prompt('Count windows.',proof,None,data.contract())
    vision=data.public_vision_prompt('Count windows.',proof,data.ANSWER_SCHEMA)
    assert 'DO_NOT_INCLUDE_THIS_ANSWER' not in data.canonical(router+vision)
    assert 'Available tool parameter schemas' in router[0]['content']
    assert 'get_algorithms' in router[0]['content']


def test_duplicate_clusters_preserve_publisher_test_and_remove_training():
    raw=data.semantic_fingerprint({'bedroom':box(0,0,10,10)})
    items=[{'source_id':'resplan:1','split':'train','fingerprint':raw},
           {'source_id':'resplan:2','split':'test','fingerprint':raw},
           {'source_id':'resplan:3','split':'validation','fingerprint':raw}]
    admitted,removed=data.protect_splits(items)
    assert [x['source_id'] for x in admitted]==['resplan:2']
    assert {x['source_id'] for x in removed}=={'resplan:1','resplan:3'}


def test_semantic_fingerprint_does_not_merge_different_room_layouts():
    a={'bedroom':box(0,0,4,10),'kitchen':box(6,0,10,10)}
    b={'bedroom':box(0,0,10,4),'kitchen':box(0,6,10,10)}
    c={'bedroom':box(0,0,10,10)}
    assert data.semantic_fingerprint(a)==data.semantic_fingerprint(b)
    assert data.semantic_fingerprint(a)!=data.semantic_fingerprint(c)


def test_negative_classes_must_belong_to_actual_taxonomy():
    objects=[{'category':'single_door','bbox':[10,10,200,200]}]
    questions=list(data.make_questions('floorplancad:example',objects,'publisher_annotations',False,
                                      eligible_categories=['single_door','window']))
    counts={q['target']['category']:q['target']['value'] for q in questions if q['task']=='count' and q['query_region'] is None}
    assert counts=={'window':0,'single_door':1}
    assert all(q['task']!='read_text' for q in questions)


def test_region_count_uses_defined_center_rule():
    objects=[{'category':'bedroom','bbox':[0,0,500,500]},
             {'category':'window','bbox':[450,450,650,650]}]
    regional=[q for q in data.make_questions('resplan:1',objects,'rendered_publisher_geometry',True)
              if q['task']=='count' and q['query_region']==[0,0,500,500]]
    assert regional[0]['target']['value']==0


def test_router_does_not_send_unsupported_fixtures_to_geometry_algorithm():
    row={'task':'count','target':{'category':'toilet'},'query_region':None}
    routed=data.router_target(row)
    assert routed['steps'][0]['tool']=='crop_region'
    assert routed['escalation']=='vision'
    assert data.router_target({**row,'target':{'category':'window'}})['steps'][0]['tool']=='get_algorithms'
    assert data.router_target({**row,'target':{'category':'window'},'query_region':[1,2,20,30]})['steps'][0]['tool']=='crop_region'


def test_blind_router_cannot_learn_hidden_visual_class_from_gold():
    window={'task':'classify','target':{'category':'window'},'query_region':[10,20,30,40]}
    toilet={**window,'target':{'category':'toilet'}}
    assert data.router_target(window)==data.router_target(toilet)
    assert data.router_target(window)['scope']=={'category':'object','normalized_bbox':[10,20,30,40]}
    assert data.router_target(window)['steps'][0]['tool']=='crop_region'


def test_actual_v2_taxonomy_cannot_turn_walls_into_doors():
    raw=svg('<path semantic-id="1" instance-id="-1" d="M1 1 L50 1"/>'
            '<path semantic-id="2" instance-id="-1" d="M1 5 L50 5"/>'
            '<path semantic-id="3" instance-id="4" d="M10 10 L20 20"/>')
    objects,_=data.cad_objects(raw,(100,100))
    assert len(objects)==1 and objects[0]['category']=='single_door'
    assert sorted(data.CAD_V2_TO_V1)==list(range(36))
    assert sorted(data.CAD_V2_TO_V1.values())==list(range(36))


def test_metric_answer_abstains_without_calibration():
    question=list(data.make_questions('resplan:1',[],'rendered_publisher_geometry',True))[-1]
    assert question['target']['value'] is None
    assert question['target']['unit']=='none'
    assert data.router_target(question)['operation']=='abstain'


@pytest.mark.parametrize('kind,value',[('count',True),('count',-1),('count','3'),('spatial',1),('abstain','unknown')])
def test_typed_schema_does_not_silently_coerce_answers(kind,value):
    target=data.answer(kind,'window',value,'publisher_annotations')
    with pytest.raises(ValidationError):
        Draft202012Validator(data.ANSWER_SCHEMA).validate(target)


def test_pickle_cannot_resolve_arbitrary_classes():
    class Attack:
        def __reduce__(self):
            return eval,('1+1',)
    with pytest.raises(ValueError,match='Unapproved'):
        data.GeometryOnlyUnpickler(io.BytesIO(pickle.dumps(Attack()))).load()


@pytest.mark.parametrize('name',['../keys.json','/tmp/keys','a/../../keys','a\\keys',''])
def test_paths_cannot_escape_dataset(tmp_path,name):
    with pytest.raises(ValueError):
        data.safe_relative(tmp_path,name)


def test_cubicasa_exclusions_are_not_silently_disabled(tmp_path):
    path=tmp_path/'exclusions.json'
    data.dump(path,{'schema':'planproof-qualification-exclusions-v1','group_ids':['cubi:example'],
                   'source_sha256':['a'*64],'decoded_sha256':['b'*64]})
    assert 'cubi:example' in data.load_exclusions(path)['group_ids']
    data.dump(path,{'schema':'unknown'})
    with pytest.raises(ValueError):
        data.load_exclusions(path)


def test_legacy_owned_admission_rejects_external_protocol(tmp_path):
    from tools.free_agent_train import admit_data
    manifest=tmp_path/'manifest.json'
    data.dump(manifest,{'schema':data.VERSION,'protocol':data.VERSION})
    with pytest.raises(ValueError,match='owned source data protocol'):
        admit_data('vision',tmp_path,manifest)
