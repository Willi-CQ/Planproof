"""Adapt the original open CNN using only named eTeks training and calibration projects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageFilter
import torch

from detector import NAMES,load_model,merge,save_model
from experiment import encode,evaluate
from infer import PROFILES,candidates
from nativefit import step

SEED=196321
SIDE=224
DOOR=NAMES.index('single_door')
STEPS=880
CUTS=(.20,.30,.40,.50,.60,.70,.80)


def unique(pattern):
    paths=list(Path('/kaggle/input').rglob(pattern))
    if len(paths)!=1:
        raise ValueError((pattern,len(paths)))
    return paths[0]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_view(rng,rows):
    image,boxes=rows[int(rng.integers(len(rows)))]
    w,h=image.size
    if boxes and rng.random()<.76:
        l,t,r,b=boxes[int(rng.integers(len(boxes)))]
        desired=rng.uniform(16,63)
        size=int(np.clip(SIDE*max(r-l,b-t)/desired,105,min(w,h)))
        left=(l+r)/2-size*rng.uniform(.12,.88)
        top=(t+b)/2-size*rng.uniform(.12,.88)
    else:
        size=int(rng.uniform(125,min(620,w,h)))
        left=rng.uniform(0,max(1,w-size))
        top=rng.uniform(0,max(1,h-size))
    left=int(np.clip(left,0,w-size))
    top=int(np.clip(top,0,h-size))
    tile=image.crop((left,top,left+size,top+size)).resize((SIDE,SIDE),Image.Resampling.BILINEAR)
    flip=bool(rng.integers(2))
    rot=int(rng.integers(4))
    if flip:
        tile=tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rot:
        tile=tile.transpose((Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270)[rot-1])
    style=int(rng.integers(9))
    if style==0:
        tile=tile.filter(ImageFilter.MinFilter(3))
    elif style==1:
        tile=tile.filter(ImageFilter.GaussianBlur(.5))
    arr=np.asarray(tile,dtype=np.float32)
    paper=rng.uniform(226,255)
    arr=np.clip(paper-(255-arr)*rng.uniform(.70,1.18)+rng.normal(0,rng.uniform(0,3),arr.shape),0,255).astype('uint8')
    transformed=[]
    for box in boxes:
        l,t,r,b=box
        if not (left<=((l+r)/2)<left+size and top<=((t+b)/2)<top+size):
            continue
        l,t,r,b=np.clip((np.asarray(box)-[left,top,left,top])*SIDE/size,0,SIDE)
        if min(r-l,b-t)<3: continue
        if flip: l,r=SIDE-r,SIDE-l
        for _ in range(rot): l,t,r,b=t,SIDE-r,b,SIDE-l
        transformed.append((DOOR,l,t,r,b))
    heat,centers=encode((SIDE,SIDE),transformed)
    return arr,heat,centers


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-manifest',type=Path)
    parser.add_argument('--start-weights',type=Path)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/eteks-door-fit'))
    args=parser.parse_args()
    start=time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(SEED)
    manifest=args.training_manifest or unique('eteks-fit.json')
    base=args.start_weights or unique('open-cad/open-symbol.npz')
    expected=os.environ.get('FIT_MANIFEST','052d64694a4b718e96580de3e1c1bcea9b54d426ab7eb82c19a33d1030115f8b')
    assert sha(manifest)==expected and sha(base)=='2e8bffcc8f5bc41865f03d3b2007952e3fc00834cc552aaf54db49addae27a37'
    rows={'fit':[],'cal':[]}
    for row in json.loads(manifest.read_bytes()):
        assert row['split']==('cal' if row['group']=='AlpsHotel' else 'fit') and row['group'] in ('AlpsHotel','Residence','Company')
        path=manifest.parent/row['file']
        assert sha(path)==row['sha256']
        with Image.open(path) as image:
            rows[row['split']].append((image.convert('L'),row['boxes']))
    net,_=load_model(base)
    net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0017,total_steps=STEPS,pct_start=.07)
    for i in range(STEPS):
        loss=step(net,opt,[make_view(rng,rows['fit']) for _ in range(8)])
        schedule.step()
        if i%100==0: print(i,round(loss,3),flush=True)
    net.eval()
    truth=[[(DOOR,*b) for b in boxes] for _,boxes in rows['cal']]
    options={}
    for image,_ in rows['cal']:
        pool={side:candidates(net,image,side,CUTS[0]) for side in PROFILES['multiscale']}
        for profile,sides in PROFILES.items():
            options.setdefault(profile,[]).append(merge([r for s in sides for r in pool[s]]))
    scores=[]
    for profile,raw in options.items():
        for cut in CUTS:
            score=evaluate(truth,[[d for d in rr if d['confidence']>=cut] for rr in raw])['by_class']['single_door']
            scores.append(dict(profile=profile,threshold=cut,**score))
    best=max(scores,key=lambda r:(r['f1'],-r['fp'],-len(PROFILES[r['profile']]),r['threshold']))
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    path=out/'eteks-door.npz'
    save_model(net,path,best['threshold'])
    receipt=dict(weights_sha256=sha(path),seed=SEED,steps=STEPS,batch=8,start_sha256=sha(base),manifest_sha256=sha(manifest),
                 profile=best['profile'],threshold=best['threshold'],calibration=best,all_calibrations=scores,
                 fit_projects=['Residence','Company'],calibration_project='AlpsHotel',seconds=time.monotonic()-start)
    (out/'sheet-config.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(best,flush=True)

if __name__=='__main__':
    main()
