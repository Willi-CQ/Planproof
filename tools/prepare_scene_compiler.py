"""Package the pinned public GGUF with a preinstalled node-llama-cpp runtime.

Install node-llama-cpp@3.22.3 on executable remote scratch before invoking this
command. Nothing is installed or downloaded by the serving adapter.
"""
# ruff: noqa: E402
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from scene_local_compiler import prepare_blueline_capsule


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--runtime-module',type=Path,required=True,
                        help='Absolute node_modules/node-llama-cpp/dist/index.js path')
    args=parser.parse_args()
    print(prepare_blueline_capsule(args.model,args.destination,args.runtime_module))


if __name__=='__main__':
    main()
