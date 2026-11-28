#!/bin/sh
set -eu
# Host-side supervisor; all compute remains in isolated existing-server containers.
docker wait planproof-scene-training-registered > /srv/planproof-data/scene-v1-20261115/training-container-exit.txt
docker run --rm --name planproof-scene-export --gpus device=0 --shm-size=4g --cpus=8 --memory=48g \
  -v /srv/planproof-data/extracted/cubicasa5k:/srv/planproof-data/extracted/cubicasa5k:ro \
  -v /srv/planproof-data/scene-v1-20261115:/experiment \
  -v /srv/planproof-data/scene-v1-20261115/source:/source:ro \
  --entrypoint /experiment/venv/bin/python planproof-training:latest /source/scene_finish.py
