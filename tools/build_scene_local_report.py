"""Build a self-contained private evidence review from completed local outputs."""
import argparse
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image,ImageOps
import pymupdf


def build(pack, trial, destination):
    summary=json.loads((trial/'summary.json').read_text())
    cases={c['id']:c for c in json.loads((pack/'manifest.json').read_text())['cases']}
    grades=json.loads((trial/'reference-grades.json').read_text()) if (trial/'reference-grades.json').exists() else {}
    cards=[]
    for line in (trial/'outputs.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        case=cases[row['id']]
        source=Path(case['input_path'])
        if source.suffix.lower()=='.pdf':
            with pymupdf.open(source) as document:
                pix=document[case.get('page_index',0)].get_pixmap()
                drawing=Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
        else:
            drawing=ImageOps.exif_transpose(Image.open(source)).convert('RGB')
        drawing.thumbnail((900,900))
        buffer=io.BytesIO()
        drawing.save(buffer,format='JPEG',quality=75)
        data=base64.b64encode(buffer.getvalue()).decode()
        result=row.get('result',{})
        scene=row.get('scene_snapshot',{})
        width,height=scene.get('width',drawing.width),scene.get('height',drawing.height)
        rectangles=[]
        for citation in result.get('canonical_citations',[]):
            x0,y0,x1,y1=citation['canonical_bbox']
            rectangles.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}"/>')
        answer=result.get('answer') or {}
        grade=grades.get(row['id'],{})
        label=('draft match' if grade.get('correct') else 'draft mismatch / unresolved') if grade else 'unscored'
        title=html.escape(f"{row['id']} | {case['category']} | {label} | {row['question']} → {answer.get('answer')} {answer.get('unit') or ''}")
        evidence={'source':case['source'],'page_index':case.get('page_index',0),'scene_revision':scene.get('revision'),
                  'answer':answer,'computation':result.get('computation'),'seconds':row['seconds'],
                  'terminal_status':row['status'],'draft_grade':grade,'warnings':scene.get('warnings',[])}
        cards.append('<details><summary>'+title+'</summary><svg role="img" aria-label="Source drawing and answer evidence" viewBox="0 0 '+str(width)+' '+str(height)+'"><image href="data:image/jpeg;base64,'+data+'" width="'+str(width)+'" height="'+str(height)+'"/>'+''.join(rectangles)+'</svg><pre>'+html.escape(json.dumps(evidence,ensure_ascii=False,indent=2))+'</pre></details>')
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src data:;style-src 'unsafe-inline'"><title>PlanProof local evidence review</title><style>body{font:16px system-ui;margin:24px auto;padding:0 18px;max-width:1200px;background:#f6f7f5;color:#182c20}h1{font-size:28px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}details{border:1px solid #ccd5cb;border-radius:8px;margin:10px 0;padding:14px;background:white}summary{cursor:pointer;overflow-wrap:anywhere}svg{display:block;width:100%;max-height:850px;background:white;margin-top:18px}rect{fill:none;stroke:#e4492b;stroke-width:2;vector-effect:non-scaling-stroke}</style><h1>PlanProof local CPU evidence review</h1><p>One pass; imported research models; zero hosted inference. This is an unpaired diagnostic with unreviewed draft references and unknown upstream training overlap. Reference agreement is not unseen accuracy, a V6 improvement or release qualification. Original source notices accompany the private pack.</p><p>Open any question to see the actual drawing, calculated result, abstention reason and canonical answer boxes. Red rectangles come from the same computation as the answer. Cases and original labels are preserved.</p><pre>'''+html.escape(json.dumps(summary,indent=2))+'</pre>'+''.join(cards)+'</html>'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(document,encoding='utf-8')
    return {'cards':len(cards),'bytes':destination.stat().st_size,'path':str(destination)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('pack','trial','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.pack,args.trial,args.output)))
