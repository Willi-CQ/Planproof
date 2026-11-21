from collections import Counter

import numpy as np

from detector import NAMES, iou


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
