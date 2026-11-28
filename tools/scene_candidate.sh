#!/bin/sh
set -eu
export PYTHONPATH=/candidate/backend:/candidate/feedback/src:/candidate/tools
if [ ! -f /experiment/candidate-venv/bin/python ]; then
  python -m venv --system-site-packages /experiment/candidate-venv
  /experiment/candidate-venv/bin/pip install 'onnxruntime==1.32.0' 'numpy==1.26.4' > /experiment/candidate-install.log 2>&1
fi
if [ "$1" = probe ]; then
  /experiment/candidate-venv/bin/python /candidate/tools/scene_live_probe.py
elif [ "$1" = evaluate ]; then
  /experiment/candidate-venv/bin/python /candidate/tools/scene_evaluate.py
fi
