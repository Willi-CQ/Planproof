import hashlib
import json

import pytest

from tools.scene_protocol import QUOTAS, freeze, qualify, read_outputs, report, score


def records_at(tmp_path):
    records=[]
    paths=[]
    for i in range(60):
        path=tmp_path/f'drawing{i}.png'
        path.write_bytes(f'fixture-only drawing{i}'.encode())
        paths.append(path)
    for category,number in QUOTAS.items():
        for _ in range(number):
            index=len(records)
            path=paths[index%60]
            records.append({'id':str(index),'drawing_id':path.stem,'group_id':path.stem,'category':category,
                            'question':'Fixture question '+str(index),'unit':'count','input_path':str(path),
                            'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'decoded_sha256':path.stem,
                            'source':'test fixture only','page_index':0,'expected':1,'gold_reviewed':True,'evidence':[{'bbox':[0,0,10,10]}]})
    return records


def test_freeze_separates_keys_and_never_overwrites(tmp_path):
    records=records_at(tmp_path)
    pack=tmp_path/'pack'
    binding=freeze(records,pack)
    public=json.loads((pack/'manifest.json').read_text())
    assert len(public['cases'])==160
    assert all('expected' not in r and 'evidence' not in r for r in public['cases'])
    assert binding['answers_sha256']
    with pytest.raises(ValueError,match='already exists'):
        freeze(records,pack)


@pytest.mark.parametrize('change',[{'gold_reviewed':False},{'source':'legacy50'},{'input_sha256':'changed'}])
def test_freeze_rejects_unreviewed_reused_or_changed_cases(tmp_path,change):
    records=records_at(tmp_path)
    records[0].update(change)
    with pytest.raises(ValueError):
        freeze(records,tmp_path/'pack')


def test_twins_and_training_group_overlap_rejected(tmp_path):
    records=records_at(tmp_path)
    training=tmp_path/'train.jsonl'
    training.write_text(json.dumps({'publisher_split':'train','group_id':records[0]['group_id']}))
    with pytest.raises(ValueError,match='overlap'):
        freeze(records,tmp_path/'pack',training)
    for r in records:
        r['decoded_sha256']='same-raster'
    with pytest.raises(ValueError,match='distinct'):
        freeze(records,tmp_path/'pack')


def test_missing_outputs_rejected_before_opening_answer_keys(tmp_path):
    records=records_at(tmp_path)
    pack=tmp_path/'pack'
    binding=freeze(records,pack)
    (pack/'evaluator/answers.json').unlink()
    output=tmp_path/'outputs.jsonl'
    output.write_text('')
    with pytest.raises(ValueError,match='terminal attempt'):
        read_outputs(output,json.loads((pack/'manifest.json').read_text()),binding)


def test_scalar_with_decorative_provenance_does_not_pass():
    row={'result':{'answer':{'status':'answered','answer':1,'unit':'count'},'computation':{'steps':[1],'object_ids':['made-up']},'canonical_citations':[{'bbox':[0,0,10,10]}]}}
    scored=score(row,{'expected':1,'unit':'count'})
    assert scored['correct'] and not scored['provenance']
    assert not score(row,{'expected':1,'unit':'m2'})['correct']


def test_unknown_cost_and_unmeasured_overlap_fail_release_gate(tmp_path):
    records=records_at(tmp_path)
    pack=tmp_path/'pack'
    binding=freeze(records,pack)
    output=tmp_path/'outputs.jsonl'
    rows=[{'id':r['id'],'manifest_sha256':binding['manifest_sha256'],'input_sha256':r['input_sha256'],'question':r['question'],
           'status':'completed','result':{'answer':{'status':'abstain','answer':None}}} for r in records]
    output.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    workload=tmp_path/'workload.json'
    workload.write_text('{}')
    result=qualify(pack,output,output,workload)
    assert not result['qualified']
    assert not result['checks']['five_question_cost_halved']
    assert not result['checks']['source_overlap_audited']
    assert not result['checks']['extra_spend_within_50eur']
    report(result,tmp_path/'review.html')
    assert 'default-src' in (tmp_path/'review.html').read_text()


def test_training_inventory_checks_actual_split_and_normalized_publisher_ids(tmp_path):
    records=records_at(tmp_path)
    records[0]['group_id']='cubi:high_quality/123'
    inventory=tmp_path/'training.jsonl'
    inventory.write_text(json.dumps({'group_id':'cubicasa5k:cubicasa5k/high_quality/123','publisher_split':'test','split':'train'}))
    with pytest.raises(ValueError,match='overlap'):
        freeze(records,tmp_path/'pack',inventory)


def test_processing_outage_is_not_correct_unanswerable_abstention():
    row={'status':'completed','result':{'answer':{'status':'abstain','answer':None},'completion_reason':'inspection_incomplete','stop_reason':'ValueError'}}
    assert not score(row,{'unanswerable':True})['correct']
    row['result']['completion_reason']='clarification_needed'
    assert score(row,{'unanswerable':True})['correct']


def test_numeric_string_cannot_hide_wrong_numerical_answer():
    row={'result':{'answer':{'status':'answered','answer':'999','unit':'count'}}}
    assert score(row,{'expected':2,'unit':'count'})['wrong_numeric']
    row['result']['answer']['answer']='2'
    assert score(row,{'expected':2,'unit':'count'})['correct']
    row['result']['answer']['status']='abstain'
    assert not score(row,{'expected':2,'unit':'count'})['correct']
