#!/bin/sh
set -eu
# Mount only the original dataset read-only and this experiment directory rw.
python -m venv --system-site-packages /experiment/venv
/experiment/venv/bin/pip install 'ultralytics==8.4.212' > /experiment/install.log 2>&1
# Server has no X11 runtime. Headless OpenCV avoids GUI shared-library imports.
/experiment/venv/bin/pip uninstall -y opencv-python >> /experiment/install.log 2>&1
/experiment/venv/bin/pip install --no-deps 'numpy==1.26.4' 'opencv-python-headless==4.11.0.86' >> /experiment/install.log 2>&1
export YOLO_AUTOINSTALL=false WANDB_DISABLED=true YOLO_CONFIG_DIR=/experiment/yolo-config
cd /experiment
if [ ! -f /experiment/data/manifest.jsonl ]; then
  /experiment/venv/bin/python /source/scene_training.py prepare --source /srv/planproof-data/extracted/cubicasa5k/cubicasa5k --output /experiment/data > /experiment/prepare.log 2>&1
fi
for spec in s:general m:general l:symbols; do
  size=${spec%%:*}
  dataset=${spec#*:}
  /experiment/venv/bin/python /source/scene_training.py bounded-train --output /experiment/runs --data /experiment/data/$dataset.yaml --size "$size" --name "yolo11$size-seed49" --minutes 15
done
