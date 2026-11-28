"""Actual ONNX integration on a synthetic blank page, never an accuracy score."""
# ruff: noqa: E402
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app import Page
from scene_readers import build_scene,recipe


def smoke(specs,output):
    stream=BytesIO()
    Image.new('RGB',(200,100),'white').save(stream,format='PNG')
    png=stream.getvalue()
    page=Page(png,{},200,100,sha256(png).hexdigest(),sha256(Image.open(BytesIO(png)).tobytes()).hexdigest())
    config=recipe(specs)
    started=time.perf_counter()
    scene=build_scene(page,0,config,specs)
    result={'synthetic_only':True,'diagnostic_imported_models':True,'model_recipe':config,'seconds':time.perf_counter()-started,
            'detected_objects':len(scene.objects)-1,'coverage':[c.model_dump() for c in scene.coverage],
            'warnings':scene.warnings,'accuracy_claim':None,'provider_calls':0}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('coverage','model_recipe')}))
    if scene.warnings or not scene.coverage:
        raise RuntimeError('The actual model graph did not produce a usable inventory')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--spec',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    smoke(args.spec,args.output)
