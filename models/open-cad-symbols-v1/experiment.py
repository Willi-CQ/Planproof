"""Reference fit and independent synthetic evaluation of the PlanProof open-symbol pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F

from detector import Detector, NAMES, image_array, iou, load_model, predict, save_model
from drawings import generate

TRAIN_N, CAL_N, TEST_N, STEPS, BATCH = 1152, 80, 96, 560, 8
SEED=36112026


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def encode(shape,boxes):
    h,w=shape
    heat=np.zeros((4,h//4,w//4),np.float32)
    centers=[]
    for c,x1,y1,x2,y2 in boxes:
        cx,cy=(x1+x2)/8,(y1+y2)/8
        ix,iy=int(cx),int(cy)
        # Rotated elongated 2D symbols have a narrow direction; keep a compact heat peak.
        rad=2
        for dy in range(-rad,rad+1):
            for dx in range(-rad,rad+1):
                xx,yy=ix+dx,iy+dy
                if 0<=xx<w//4 and 0<=yy<h//4:
                    heat[c,yy,xx]=max(heat[c,yy,xx],np.exp(-(dx*dx+dy*dy)/2))
        centers.append((ix,iy,np.log((x2-x1)/4),np.log((y2-y1)/4),cx-ix,cy-iy))
    return heat,centers


def train():
    rng=np.random.default_rng(SEED)
    images,hmaps,coords=[],[],[]
    instances=Counter()
    for idx in range(TRAIN_N):
        im,boxes=generate("train",idx)
        a=image_array(im)
        heat,centers=encode(a.shape,boxes)
        images.append(a)
        hmaps.append((heat*255).round().astype(np.uint8))
        coords.append(centers)
        instances.update(NAMES[b[0]] for b in boxes)
    images,hmaps=torch.from_numpy(np.stack(images)),torch.from_numpy(np.stack(hmaps))
    net=Detector().train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0025,total_steps=STEPS,pct_start=.08)
    for step in range(STEPS):
        pick=rng.choice(TRAIN_N,BATCH,replace=False)
        x=(255-images[pick]).float()[:,None]/255
        heat=hmaps[pick].float()/255
        centers=[(n,*v) for n,i in enumerate(pick) for v in coords[i]]
        logits,geom=net(x)
        prob=logits.sigmoid().clamp(.00001,.99999)
        positive=heat==1
        foc=-(positive*(1-prob).square()*prob.log()+
              (~positive)*(1-heat).pow(4)*prob.square()*(1-prob).log()).sum()/max(1,len(centers))
        if centers:
            a=np.asarray(centers)
            actual=geom[a[:,0].astype(int),:,a[:,2].astype(int),a[:,1].astype(int)]
            target=torch.tensor(a[:,3:],dtype=torch.float32)
            reg=F.smooth_l1_loss(actual,target,reduction="none")
            loss=foc+2*reg[:,:2].mean()+reg[:,2:].mean()
        else:
            loss=foc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),6)
        opt.step()
        schedule.step()
        if step in (0,79,199,399,STEPS-1):
            print("step",step+1,"loss",round(float(loss.detach()),3),flush=True)
    return net.eval(),dict(instances)


def evaluate(truth,predictions):
    if len(truth)!=len(predictions):
        raise ValueError("unequal page counts")
    rows={k:Counter() for k in NAMES}
    exact_all=0
    for gold,pred in zip(truth,predictions,strict=True):
        all_ok=True
        for idx,name in enumerate(NAMES):
            gt=[g[1:] for g in gold if g[0]==idx]
            ps=[p for p in pred if p["category"]==name]
            selected=set()
            for cand in sorted(ps,key=lambda p:-p["confidence"]):
                choices=[(iou(cand["bbox"],g),i) for i,g in enumerate(gt) if i not in selected]
                quality,i=max(choices,default=(0,-1))
                if quality>=.5:
                    selected.add(i)
            counts=rows[name]
            counts["targets"]+=len(gt)
            counts["tp"]+=len(selected)
            counts["fp"]+=len(ps)-len(selected)
            counts["fn"]+=len(gt)-len(selected)
            counts["exact_count"]+=int(len(gt)==len(ps))
            counts["positive_pages"]+=int(bool(gt))
            counts["positive_exact_count"]+=int(bool(gt) and len(gt)==len(ps))
            counts["true_null_pages"]+=int(not gt)
            counts["false_positives_on_null_pages"]+=int(not gt and bool(ps))
            all_ok &= len(gt)==len(ps)
        exact_all+=all_ok
    for name,s in rows.items():
        s["precision"]=s["tp"]/max(1,s["tp"]+s["fp"])
        s["recall"]=s["tp"]/max(1,s["targets"])
        s["f1"]=2*s["tp"]/max(1,2*s["tp"]+s["fp"]+s["fn"])
    return {"pages":len(truth),"all_four_counts_exact":exact_all,"by_class":rows,
            "macro_f1":float(np.mean([v["f1"] for v in rows.values()])),
            "sums":{k:sum(v[k] for v in rows.values()) for k in ("tp","fp","fn","targets")}}


def thumbnail(im,box):
    crop=im.crop(box).convert("L").resize((12,12),Image.Resampling.BILINEAR)
    v=(255-np.asarray(crop)).reshape(-1).astype(np.float32)
    return v/(np.linalg.norm(v)+1e-6)


class ComponentBaseline:
    """Connected-component boxes plus nearest thumbnail trained on 256 training sheets."""
    def __init__(self):
        vectors,labels=[],[]
        for i in range(256):
            im,box=generate("train",i)
            for label,*b in box:
                vectors.append(thumbnail(im,b))
                labels.append(label)
        self.vectors=np.stack(vectors)
        self.labels=np.asarray(labels)

    def __call__(self,page):
        binary=image_array(page)<170
        dilated=ndimage.binary_dilation(binary,iterations=2)
        labels,_=ndimage.label(dilated)
        result=[]
        for sl in ndimage.find_objects(labels):
            if sl is None:
                continue
            yy,xx=sl
            box=(xx.start+2,yy.start+2,xx.stop-2,yy.stop-2)
            w,h=box[2]-box[0],box[3]-box[1]
            if min(w,h)<5 or not 16<=max(w,h)<=64:
                continue
            scores=self.vectors@thumbnail(page,box)
            j=int(scores.argmax())
            if scores[j]>=.68:
                result.append({"category":NAMES[self.labels[j]],"bbox":list(box),"confidence":float(scores[j])})
        return result


def main(out):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    model,train_instances=train()
    print("fit complete",round(time.monotonic()-start,1),flush=True)
    cal_gt,cal_rows=[],[]
    for i in range(CAL_N):
        im,g=generate("calibrate",i)
        cal_gt.append(g)
        cal_rows.append(predict(model,im,.12))
    thresholds=(.12,.18,.25,.32,.40,.50,.60,.70,.80)
    grid={}
    for cut in thresholds:
        chosen=[[r for r in rows if r["confidence"]>=cut] for rows in cal_rows]
        grid[cut]=evaluate(cal_gt,chosen)["macro_f1"]
    threshold=max(thresholds,key=lambda t:(grid[t],t))
    weights=out/"open-symbol.npz"
    save_model(model,weights,threshold)
    net,threshold=load_model(weights)
    print("weights frozen",sha(weights),"threshold",threshold,flush=True)
    ref=ComponentBaseline()
    val_truth,neural,baseline=[],[],[]
    records=[]
    for idx in range(TEST_N):
        im,boxes=generate("test",idx)
        val_truth.append(boxes)
        outputs=predict(net,im,threshold)
        neural.append(outputs)
        baseline.append(ref(im))
        if idx==1:
            im.save(out/"example.png")
            write(out/"example-predictions.json",outputs)
        records.append({"index":idx,"truth":boxes,"network":outputs,"baseline":baseline[-1]})
    write(out/"cases.json",records)
    report={"training_sheets":TRAIN_N,"training_instances":train_instances,"calibration_sheets":CAL_N,
            "steps":STEPS,"batch_size":BATCH,"seed":SEED,"calibration_macro_f1_by_threshold":grid,
            "threshold":threshold,"weights_sha256":sha(weights),"example_sha256":sha(out/"example.png"),
            "case_report_sha256":sha(out/"cases.json"),"parameters":sum(p.numel() for p in net.parameters()),
            "network":evaluate(val_truth,neural),"component_baseline":evaluate(val_truth,baseline),
            "runtime_seconds":round(time.monotonic()-start,1),"torch":torch.__version__,"python":platform.python_version(),
            "numpy":np.__version__,"generator":"original procedural synthetic layout and glyph families",
            "test_glyph_variants":[4,5],"train_glyph_variants":[0,1,2],"calibration_glyph_variants":[3],
            "qualified":False,"cost_eur":0,"accelerator":"CPU"}
    write(out/"report.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("open-cad"))
    main(p.parse_args().output)

