"""Validation-only threshold fitting, graph-NMS ONNX export and tensor parity.

Never reads the publisher test split or any sealed question keys. The exported
sidecar is disabled unless parity passes. All published metrics are annotation
agreement on validation, not challenge accuracy or evidence of unseen data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scene_training import GENERAL, SYMBOLS, sha


def boxes_match(left,right,tolerance=1):
    """One-to-one box correspondence; a single reference cannot match twice."""
    if len(left)!=len(right):
        return False
    edges=[[j for j,other in enumerate(right) if np.max(np.abs(row[:4]-other[:4]))<tolerance] for row in left]
    assigned={}
    def match(index,visited):
        for other in edges[index]:
            if other in visited:
                continue
            visited.add(other)
            if other not in assigned or match(assigned[other],visited):
                assigned[other]=index
                return True
        return False
    return all(match(index,set()) for index in range(len(left)))


def tensor(path, size=1280):
    image=Image.open(path).convert('RGB')
    w,h=image.size
    scale=min(size/w,size/h)
    nw,nh=round(w*scale),round(h*scale)
    canvas=Image.new('RGB',(size,size),(114,114,114))
    canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),((size-nw)//2,(size-nh)//2))
    return np.asarray(canvas,dtype=np.float32).transpose(2,0,1)[None]/255


def export(run, manifest_path, family, output):
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    run,output=Path(run),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    weights=run/'weights/best.pt'
    classes=GENERAL if family=='general' else SYMBOLS
    model=YOLO(str(weights))
    exported=Path(model.export(format='onnx',imgsz=1280,batch=1,dynamic=False,half=False,simplify=False,nms=True,
                               max_det=1000,conf=.001,iou=.7,opset=17,device='cpu'))
    target=output/(run.name+'.onnx')
    import shutil
    shutil.copyfile(exported,target)
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(target),sess_options=options,providers=['CPUExecutionProvider'])
    records=[json.loads(line) for line in manifest_path.read_text().splitlines()]
    validation=[r for r in records if r['publisher_split']=='val']
    train_counts=Counter(a['category'] for r in records if r['publisher_split']=='train' for a in r['annotations'])
    # Broad Outdoor annotations cannot be served as the narrower balcony class.
    served=[c for c in classes if train_counts[c] and c!='balcony']
    predictions=[]
    timings=[]
    for index,record in enumerate(validation):
        data=tensor(record['image'])
        started=time.monotonic()
        rows=session.run(None,{'images':data})[0].reshape(-1,6)
        timings.append(time.monotonic()-started)
        predictions.append(rows[rows[:,4]>.001])
        if index%50==0:
            print(json.dumps({'validation_completed':index,'run':run.name}),flush=True)
    thresholds={}
    agreement={}
    for cid,cls in enumerate(classes):
        if cls not in served:
            thresholds[cls]=1.1
            continue
        expected=[sum(a['category']==cls for a in r['annotations']) for r in validation]
        candidates=[]
        for threshold in np.arange(.15,.901,.025):
            threshold=round(float(threshold),3)
            counts=[int(np.sum((p[:,5]==cid)&(p[:,4]>=threshold))) for p in predictions]
            exact=sum(a==b for a,b in zip(expected,counts))
            mae=sum(abs(a-b) for a,b in zip(expected,counts))/len(counts)
            candidates.append((exact,-mae,float(threshold)))
        exact,negative_mae,threshold=max(candidates)
        thresholds[cls]=round(threshold,3)
        counts=Counter(expected)
        majority_count,majority_correct=max(counts.items(),key=lambda item:(item[1],-item[0]))
        agreement[cls]={'exact':exact,'total':len(validation),'mae':-negative_mae,
                        'zero_baseline_correct':counts[0],'majority_baseline_count':majority_count,
                        'majority_baseline_correct':majority_correct,'gain_over_majority':exact-majority_correct}
    parity=[]
    for record,onnx in list(zip(validation,predictions))[:20]:
        data=tensor(record['image'])
        pytorch=model.predict(source=torch.from_numpy(data),conf=.001,iou=.7,max_det=1000,imgsz=1280,device='cpu',verbose=False)[0].boxes.data.cpu().numpy()
        for cid,cls in enumerate(classes):
            if cls not in served:
                continue
            a=onnx[(onnx[:,5]==cid)&(onnx[:,4]>=thresholds[cls])]
            b=pytorch[(pytorch[:,5]==cid)&(pytorch[:,4]>=thresholds[cls])]
            count_equal=len(a)==len(b)
            boxes_close=boxes_match(a,b)
            parity.append({'drawing_id':record['id'],'class':cls,'count_equal':count_equal,'boxes_within_1px':boxes_close})
    spec={'model':target.name,'input':{'name':'images','shape':[1,3,1280,1280],'dtype':'float32','layout':'NCHW','channels':'RGB','range':'0..1','preprocess':'PIL RGB, bilinear letterbox114, centered floor padding'},
          'output':{'name':session.get_outputs()[0].name,'shape':[1,1000,6],'nms_in_graph':True,'row':'xyxy score class'},
          'classes':classes,'serve_classes':served if all(p['boxes_within_1px'] for p in parity) else [],'thresholds':thresholds,
          'tile_size':0,'tile_overlap':128,'source':'PlanProof independent CubiCasa SVG adapter; CC BY-NC4.0 data; Ultralytics AGPL3.0',
          'weights_sha256':sha(target),'training_manifest_sha256':sha(manifest_path),'qualified':False}
    (output/(run.name+'.json')).write_text(json.dumps(spec,indent=2))
    results={'run':run.name,'family':family,'pt_sha256':sha(weights),'onnx_sha256':sha(target),'manifest_sha256':sha(manifest_path),
             'validation_count_agreement':agreement,'parity':parity,'parity_passed':all(p['boxes_within_1px'] for p in parity),
             'cpu_seconds_median':float(np.median(timings)),'cpu_seconds_p95':float(np.percentile(timings,95)),
             'shared6_macro_exact':float(np.mean([agreement[c]['exact']/agreement[c]['total'] for c in SYMBOLS[:6] if c in agreement])),
             'qualified':False,'limits':['Validation thresholds fitted here; not an unbiased end-to-end score','Whole-page path calibrated; optional tiled path requires separate calibration','Unsupported classes and broad Outdoor excluded from serving','Class-count agreement includes legitimate zeros','Sealed160/adjudication not supplied']}
    (output/(run.name+'-report.json')).write_text(json.dumps(results,indent=2))
    print(json.dumps({k:v for k,v in results.items() if k!='parity'}),flush=True)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--family',choices=['general','symbols'],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    export(args.run,args.manifest,args.family,args.output)
