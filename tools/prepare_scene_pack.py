"""Answer-blind source selection for a frozen160-case DRAFT (not qualified gold).

Uses the previously authorized Stoa reference partition, never its final partition.
New text cases are coordinate-explicit transcription checks on real PDFs. Publisher
numeric labels and machine-assisted transcription keys remain explicitly unreviewed.
No sealed keys or drawings enter model training or threshold/model selection.
"""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'feedback/src'))
from planproof_feedback.archive import RangeArchive
from scene_protocol import canonical,digest,freeze

ARCHIVE='https://fwjydgxpttajiqpfmqtj.supabase.co/storage/v1/object/public/stoa-junction-2026/junction-dataset.zip'


def group(path):
    name=PurePosixPath(path).stem
    building=re.match(r'(site\d+_bldg\d+)',name)
    return 'swiss:'+building[1] if building else 'cubi:'+name.replace('-','/')


def prepare(args):
    if 'final' in args.reference.name.lower() or args.output.exists():
        raise ValueError('Use untouched output and reference-only source')
    inventory={row['Path'] for row in csv.DictReader(args.archive_inventory.open(encoding='utf-8-sig'))}
    training=[json.loads(line) for line in args.training_inventory.read_text().splitlines()]
    trained={r['group_id'] for r in training if r.get('split')=='train'}
    test={r['group_id'] for r in training if r['publisher_split']=='test' and r['inventory_origin'].startswith('scene-v1')}
    excluded=set()
    from audit_scene_pack_overlap import used_groups
    excluded=used_groups(args.exclude)
    pools={'count':[],'measurement':[],'scope':[]}
    for index,line in enumerate(args.reference.open(encoding='utf-8-sig')):
        original=json.loads(line)
        # Selection code never reads answer values; evaluator creation is later.
        row={k:original.get(k) for k in ('path','question','unit','type')}
        path=row['path']
        member='junction-dataset/'+path
        if member not in inventory or group(path) in excluded:
            continue
        if row['type']=='count' and '/cubicasa5k/' in path:
            publisher=PurePosixPath(path).stem.replace('-','/')
            if publisher not in test or publisher in trained:
                continue
            question=row['question'].lower()
            if not question.startswith('how many') or any(x in question for x in ('floors','storeys','layouts','balcon','wc rooms')):
                continue
            category='count'
        elif path.endswith('.pdf') and '/swiss_dwellings/' in path and row['type']=='area':
            category='measurement'
        elif path.endswith('.pdf') and '/swiss_dwellings/' in path and row['type']=='count' and row['question'].lower().startswith('how many apartments'):
            category='scope'
        else:
            continue
        row.update(category=category,reference_line=index+1,archive_member=member,group_id=group(path),id=canonical(row))
        pools[category].append(row)
    selected=[]
    used=set()
    used_templates=Counter()
    for category,quota in [('count',80),('measurement',40),('scope',24)]:
        pool=pools[category]
        for _ in range(quota):
            eligible=[r for r in pool if r['group_id'] not in used]
            if not eligible:
                raise ValueError('Insufficient source-disjoint pool for '+category)
            row=min(eligible,key=lambda r:(used_templates[r['question']],canonical(['scene160-v1',r['id']])))
            selected.append(row)
            used.add(row['group_id'])
            used_templates[row['question']]+=1
    args.output.mkdir(parents=True)
    inputs=args.output/'inputs'
    inputs.mkdir()
    with RangeArchive(ARCHIVE,budget=256*1024*1024) as remote:
        with zipfile.ZipFile(remote) as archive:
            for index,row in enumerate(selected):
                path=inputs/(row['id']+PurePosixPath(row['path']).suffix)
                path.write_bytes(archive.read(row['archive_member']))
                row['input_path']=str(path.resolve())
                if index%20==0:
                    print(json.dumps({'downloaded':index,'selected':len(selected)}),flush=True)
    # Selection and sources are fixed before opening selected publisher labels.
    selected_lines={r['reference_line']:r for r in selected}
    keys={}
    for index,line in enumerate(args.reference.open(encoding='utf-8-sig')):
        if index+1 in selected_lines:
            keys[index+1]=json.loads(line)['answer']
    import pymupdf
    from PIL import Image
    records=[]
    text_cases=[]
    for row in selected:
        path=Path(row['input_path'])
        if path.suffix=='.pdf':
            with pymupdf.open(path) as document:
                page=document[0]
                pix=page.get_pixmap()
                decoded=hashlib.sha256(pix.samples).hexdigest()
                if len(text_cases)<16 and row['category']=='measurement':
                    words=page.get_text('words')
                    numbers=[w for w in words if re.fullmatch(r'\d+\.\d+',w[4])]
                    if numbers:
                        word=min(numbers,key=lambda w:canonical([row['id'],w[4],w[:4]]))
                        rect=pymupdf.Rect(word[:4])*page.rotation_matrix
                        box=[max(0,(rect.x0-2)*1000/page.rect.width),max(0,(rect.y0-2)*1000/page.rect.height),min(1000,(rect.x1+2)*1000/page.rect.width),min(1000,(rect.y1+2)*1000/page.rect.height)]
                        box=[round(v,2) for v in box]
                        question=f'What room number is printed inside page region {json.dumps(box)} (normalized 0..1000)? Return only the number.'
                        text_cases.append((row,question,word[4],box))
        else:
            with Image.open(path) as im:
                decoded=hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
        row['decoded_sha256']=decoded
        expected=keys[row['reference_line']]
        # Keep reported labels in their original units/type, never repair based on
        # a candidate result. Numeric string normalization is syntax only.
        if isinstance(expected,str):
            try:
                expected=float(expected.replace(',','.'))
            except ValueError:
                pass
        records.append({'id':row['id'],'drawing_id':row['id'],'group_id':row['group_id'],'category':row['category'],
                        'question':row['question'],'unit':row['unit'],'input_path':row['input_path'],'input_sha256':digest(path),
                        'decoded_sha256':decoded,'source':'stoa-reference-reported-label','page_index':0,'expected':expected,
                        'tolerance':.01 if row['category']=='measurement' else 0,'gold_reviewed':False,
                        'evidence':[{'reference_line':row['reference_line'],'reference_sha256':digest(args.reference)}]})
    if len(text_cases)!=16:
        raise ValueError('Need16 independent real-PDF transcription draft cases')
    indexed={r['id']:r for r in records}
    for row,question,expected,box in text_cases:
        record=indexed[row['id']].copy()
        record.update(id=canonical([row['id'],'printed-room-number-v1']),category='text',question=question,unit='text',expected=expected,tolerance=0,
                      source='real-pdf-machine-assisted-transcription-draft',evidence=[{'normalized_bbox':box,'method':'independent get_text(words), not scene texttrace'}])
        records.append(record)
    # Draft keeps all keys out of inference and explicitly fails the gold-review
    # release gate until adjudicated. No unseen/qualified-data claim is made.
    binding=freeze(records,args.output/'pack',args.training_inventory,allow_unreviewed_draft=True)
    (args.output/'selection.json').write_text(json.dumps({'binding':binding,'counts':Counter(r['category'] for r in records),
        'drawings':len({r['drawing_id'] for r in records}),'building_or_drawing_groups':len(used),
        'excluded_previously_used_groups':len(excluded),'reference_sha256':digest(args.reference),'training_inventory_sha256':digest(args.training_inventory),
        'labels':'Publisher numeric labels and independent native-word transcription drafts; not manually adjudicated',
        'never_for_training_or_selection':True,'archive_url':ARCHIVE},indent=2))
    print(json.dumps({'draft_frozen':True,'cases':len(records),'drawings':len(used),'gold_reviewed':False}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('reference','archive-inventory','training-inventory','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--exclude',type=Path,nargs='+',default=[])
    prepare(p.parse_args())
