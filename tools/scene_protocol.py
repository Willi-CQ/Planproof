"""Freeze evaluator-separated cases and enforce the agreed release gates.

Keys are opened only after both complete, hash-bound output sets are validated.
Legacy50/holdouts are development-only and cannot be relabelled as sealed tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import random
import re

QUOTAS = {'count':80,'measurement':40,'scope':24,'text':16}
PUBLIC = {'id','drawing_id','group_id','question','unit','category','input_path','input_sha256','decoded_sha256','source','page_index'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def source_group(value):
    value=str(value or '').replace('\\','/')
    if value.startswith('cubi:'):
        value=value[5:]
    while value.startswith(('cubicasa5k:','cubicasa5k/')):
        value=value[len('cubicasa5k:'):]
    return value


def training_identities(rows):
    trained=[r for r in rows if r.get('split')=='train' or r.get('publisher_split')=='train']
    hashes={r.get('decoded_sha256') or r.get('image_sha256') for r in trained}
    hashes.discard(None)
    return hashes,{source_group(r.get('group_id')) for r in trained if r.get('group_id')}


def freeze(records, output, training_manifest=None, allow_unreviewed_draft=False):
    if output.exists():
        raise ValueError('Frozen destination already exists; never overwrite a protocol')
    if Counter(r['category'] for r in records) != QUOTAS or len({r['drawing_id'] for r in records}) < 60:
        raise ValueError('Need exactly160 cases, the agreed group quotas and >=60 drawings')
    if len({r['input_sha256'] for r in records}) < 60 or len({r.get('decoded_sha256') for r in records}) < 60:
        raise ValueError('Need >=60 distinct source and decoded drawings, not aliases')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate case IDs')
    training = [json.loads(line) for line in training_manifest.read_text().splitlines()] if training_manifest else []
    train_hashes,train_groups=training_identities(training)
    public, answers = [], {}
    images = {}
    for record in records:
        if set(record) - PUBLIC - {'expected','tolerance','evidence','gold_reviewed','unanswerable'}:
            raise ValueError('Unknown protocol field')
        if record['source'] in {'legacy50','holdout30','confirmation20','synthetic_policy_v1'}:
            raise ValueError('Previously used development cases cannot become sealed evidence')
        path = Path(record['input_path']).resolve()
        if digest(path) != record['input_sha256']:
            raise ValueError('Input changed before freeze')
        if record.get('decoded_sha256') in train_hashes or source_group(record['group_id']) in train_groups:
            raise ValueError('Training-source overlap: exclude this drawing')
        if (not record.get('gold_reviewed') and not allow_unreviewed_draft) or not record.get('evidence'):
            raise ValueError('Gold labels need source evidence and independent review')
        if record['drawing_id'] in images and images[record['drawing_id']] != record['input_sha256']:
            raise ValueError('Drawing identity maps to multiple inputs')
        images[record['drawing_id']] = record['input_sha256']
        public.append({k:record[k] for k in PUBLIC if k in record} | {'input_path':str(path)})
        answers[record['id']] = {k:record[k] for k in ('expected','tolerance','evidence','unanswerable','unit') if k in record}
    manifest = {'schema':'planproof-scene-sealed-v1','cases':public,'training_manifest_sha256':digest(training_manifest) if training_manifest else None,
                'pretraining_overlap':'unverified: imported peer models cannot support unseen-data claims',
                'gold_reviewed':all(r.get('gold_reviewed') for r in records),'rules':{'quotas':QUOTAS,'max_extra_spend_eur':50,'min_gain_pp':8,'max_group_losses':1}}
    output.mkdir(parents=True)
    (output/'evaluator').mkdir()
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (output/'evaluator/answers.json').write_text(json.dumps(answers,indent=2),encoding='utf-8')
    binding={'manifest_sha256':digest(output/'manifest.json'),'answers_sha256':digest(output/'evaluator/answers.json')}
    (output/'binding.json').write_text(json.dumps(binding,indent=2),encoding='utf-8')
    return binding


def read_outputs(path, manifest, binding):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {c['id'] for c in manifest['cases']}:
        raise ValueError('Outputs must contain exactly one terminal attempt per frozen case')
    for row in rows:
        case = next(c for c in manifest['cases'] if c['id']==row['id'])
        if row['manifest_sha256'] != binding['manifest_sha256'] or row['input_sha256'] != case['input_sha256'] or row['question'] != case['question']:
            raise ValueError('Output/source/question binding mismatch')
        if row.get('status') not in {'completed','failed'}:
            raise ValueError('Nonterminal output')
    return {r['id']:r for r in rows}


def score(row, key):
    result = row.get('result',{})
    answer = result.get('answer') or {}
    value = answer.get('answer')
    answered = answer.get('status') == 'answered' and value is not None
    numeric = type(value) in (int,float) and math.isfinite(value)
    numeric_text=isinstance(value,str) and re.fullmatch(r'[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)',value.strip()) is not None
    number=float(value.strip().replace(',','.')) if numeric_text else value
    expected = key.get('expected')
    if key.get('unanswerable'):
        correct = (answer.get('status') == 'abstain' and row.get('status') == 'completed'
                   and result.get('completion_reason') in {'source_insufficient','clarification_needed'})
    elif type(expected) in (int,float):
        correct = answered and (numeric or numeric_text) and answer.get('unit')==key.get('unit') and abs(number-expected) <= key.get('tolerance',0)
    else:
        correct = answered and str(value).strip().casefold()==str(expected).strip().casefold()
    numeric_answer=numeric or (numeric_text and type(expected) in (int,float))
    provenance = not numeric_answer or verified_calculation(row)
    return {'correct':correct,'wrong_numeric':answered and numeric_answer and not correct,'provenance':provenance,'value':value}


def verified_calculation(row):
    """Presence of a calculation field is insufficient: replay the frozen facts."""
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    from scene_contracts import DrawingScene
    from scene_query import execute
    from scene_planner import explicit_assumptions
    try:
        result=row['result']
        computed=result['computation']
        scene=DrawingScene.model_validate(row['scene_snapshot'])
        if scene.source_sha256 != row['input_sha256'] or scene.key != computed['scene_key'] or scene.revision != computed['scene_revision']:
            return False
        assumptions,units=explicit_assumptions(row['question'])
        replay=execute(scene,computed['plan'],assumptions,units)
        if replay != computed or replay['value'] != result['answer']['answer'] or replay['unit'] != result['answer']['unit']:
            return False
        by_id={o.id:o for o in scene.objects}
        citations={c['object_id']:c for c in result['canonical_citations']}
        return all(i in citations and citations[i]['canonical_bbox']==by_id[i].bbox and citations[i]['page_index']==scene.page_index for i in replay['object_ids'])
    except (KeyError,TypeError,ValueError):
        return False


def cluster_interval(cases, values, repetitions=2000):
    by_group = {}
    for case,value in zip(cases,values):
        by_group.setdefault(case['drawing_id'],[]).append(value)
    groups=list(by_group.values())
    rng=random.Random(49)
    samples=[]
    for _ in range(repetitions):
        sample=[v for group in rng.choices(groups,k=len(groups)) for v in group]
        samples.append(sum(sample)/len(sample)*100)
    samples.sort()
    return [samples[int(.025*repetitions)],samples[int(.975*repetitions)]]


def qualify(pack, baseline_path, candidate_path, workloads_path):
    binding=json.loads((pack/'binding.json').read_text())
    if digest(pack/'manifest.json') != binding['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    manifest=json.loads((pack/'manifest.json').read_text())
    baseline=read_outputs(baseline_path,manifest,binding)
    candidate=read_outputs(candidate_path,manifest,binding)
    # Deliberately after attempt validation: neither inference path sees keys.
    if digest(pack/'evaluator/answers.json') != binding['answers_sha256']:
        raise ValueError('Frozen answer key changed')
    keys=json.loads((pack/'evaluator/answers.json').read_text())
    rows=[]
    for case in manifest['cases']:
        rows.append({'id':case['id'],'category':case['category'],'question':case['question'],
                     'baseline':score(baseline[case['id']],keys[case['id']]),'candidate':score(candidate[case['id']],keys[case['id']])})
    gain=sum(int(r['candidate']['correct'])-int(r['baseline']['correct']) for r in rows)/len(rows)*100
    groups={g:{side:sum(r[side]['correct'] for r in rows if r['category']==g) for side in ('baseline','candidate')} for g in QUOTAS}
    workload=json.loads(workloads_path.read_text())
    checks={'gain_at_least_8pp':gain>=8,
            'zero_and_unanswerable_coverage':any(type(k.get('expected')) in (int,float) and k['expected']==0 and not k.get('unanswerable') for k in keys.values()) and any(k.get('unanswerable') for k in keys.values()),
            'no_extra_wrong_numeric':sum(r['candidate']['wrong_numeric'] for r in rows)<=sum(r['baseline']['wrong_numeric'] for r in rows),
            'group_loss_at_most_one':all(g['candidate']>=g['baseline']-1 for g in groups.values()),
            'numeric_provenance':all(r['candidate']['provenance'] for r in rows),
            'five_question_cost_halved':False,'twenty_question_cost_halved':False,'warm_p95_at_most_5s':False,
            'source_overlap_audited':bool(manifest.get('training_manifest_sha256')) and workload.get('pretraining_overlap_audited') is True,
            'extra_spend_within_50eur':type(workload.get('extra_spend_eur_upper_bound')) in (int,float) and 0<=workload['extra_spend_eur_upper_bound']<=50,
            'gold_reviewed':manifest.get('gold_reviewed') is True}
    for length,field in [(5,'five_question_cost_halved'),(20,'twenty_question_cost_halved')]:
        item=workload.get(str(length),{})
        b,c=item.get('baseline_eur'),item.get('candidate_eur')
        checks[field]=type(b) in (int,float) and type(c) in (int,float) and b>0 and 0<=c<=.5*b and item.get('includes_ingestion') is True and item.get('same_questions') is True
    warm=workload.get('warm_seconds',[])
    if len(warm)>=20 and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in warm):
        checks['warm_p95_at_most_5s']=sorted(warm)[math.ceil(.95*len(warm))-1]<=5
    result={'qualified':all(checks.values()),'checks':checks,'gain_pp':gain,'groups':groups,'cases':rows,
            'gain_95pct_cluster_bootstrap_pp':cluster_interval(manifest['cases'],[int(r['candidate']['correct'])-int(r['baseline']['correct']) for r in rows]),
            'manifest_sha256':binding['manifest_sha256'],'baseline_output_sha256':digest(baseline_path),'candidate_output_sha256':digest(candidate_path),
            'workloads':workload,'cost_scope':'Incremental hosted-call cost; GPU wall time and cold ingestion reported separately'}
    return result


def report(result, path):
    # Entirely offline, no scripts, remote fonts, requests or raw unescaped labels.
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['id'],r['question'],r['baseline']['value'],r['candidate']['value'],r['baseline']['correct'],r['candidate']['correct']])+'</tr>' for r in result.get('cases',[]))
    body='<h1>PlanProof scene-v1 qualification</h1><pre>'+html.escape(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))+'</pre><table><tr><th>ID</th><th>Question</th><th>V6</th><th>Scene</th><th>V6 correct</th><th>Scene correct</th></tr>'+rows+'</table>'
    path.write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'"><style>body{font:16px system-ui;margin:32px;max-width:1200px}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}pre{white-space:pre-wrap}</style>'+body,encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze')
    f.add_argument('--records',type=Path,required=True)
    f.add_argument('--training-manifest',type=Path)
    f.add_argument('--output',type=Path,required=True)
    f.add_argument('--allow-unreviewed-draft',action='store_true')
    q=sub.add_parser('qualify')
    for name in ('pack','baseline','candidate','workloads','output'):
        q.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.command=='freeze':
        print(json.dumps(freeze(json.loads(args.records.read_text()),args.output,args.training_manifest,args.allow_unreviewed_draft)))
    else:
        result=qualify(args.pack,args.baseline,args.candidate,args.workloads)
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'qualification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        report(result,args.output/'PlanProof-Scene-Review.html')
        print(json.dumps({'qualified':result['qualified'],'checks':result['checks']}))


if __name__=='__main__':
    main()
