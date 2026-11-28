"""Run the unchanged UI/API with cached CPU models and no hosted inference."""
# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
sys.path.insert(0,str(ROOT/'feedback/src'))
from scene_offline_runtime import prepare_models,configure_local,local_app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=ROOT.parent/'.artifacts/peer-research-20261115/models/blueline')
    p.add_argument('--state',type=Path,default=ROOT/'.artifacts/local-scene')
    p.add_argument('--ui-dir',type=Path,default=ROOT/'frontend/dist')
    p.add_argument('--api-only',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--compiler-capsule',type=Path,help='Explicit hash-verified local compiler capsule; no automatic downloads')
    p.add_argument('--port',type=int,default=8008)
    args=p.parse_args()
    if not 1024<=args.port<=65535:
        p.error('Choose a non-privileged local port')
    specs=prepare_models(args.model_dir,args.state/'models')
    configure_local(args.state,specs,args.compiler_capsule)
    print(json.dumps({'offline':True,'imported_models':True,'qualified':False,'url':f'http://127.0.0.1:{args.port}',
                      'state':str(args.state.resolve()),'model_specs':[str(s) for s in specs],
                      'compiler_capsule':str(args.compiler_capsule.resolve()) if args.compiler_capsule else None}),flush=True)
    if args.prepare_only:
        return
    import uvicorn
    uvicorn.run(local_app(None if args.api_only else args.ui_dir),host='127.0.0.1',port=args.port)


if __name__=='__main__':
    main()
