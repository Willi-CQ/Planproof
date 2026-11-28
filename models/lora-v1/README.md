# Published PlanProof LoRA adapters

Four original PEFT adapter exports from 18 November 2026 are attached to the
[`post-junction-research-20261128` release](https://github.com/Willi-CQ/Planproof/releases/tag/post-junction-research-20261128).
Each archive includes the original configuration and Safetensors weights plus a
model card. [`manifest.json`](manifest.json) pins every archive and member hash.

| Adapter | Base | Training source |
| --- | --- | --- |
| [owned-router](owned-router.md) | Qwen3-1.7B | Executable owned synthetic scenes |
| [owned-vision](owned-vision.md) | Qwen3.5-4B | Executable owned synthetic scenes |
| [external-router](external-router.md) | Qwen3-1.7B | Balanced FloorPlanCAD / ResPlan pilot |
| [external-vision](external-vision.md) | Qwen3.5-4B | Balanced FloorPlanCAD / ResPlan pilot |

```sh
python tools/download_lora_adapters.py external-router --output .artifacts/external-router
```

This downloads and verifies existing bytes without running inference or training.
Choose an empty destination. Load the exact base ID/revision in the manifest
explicitly before attaching the PEFT adapter; the unmodified configuration keeps
the historical worker path. Obtain the base tokenizer/processor from that same
revision. Base-model bytes, datasets, private evaluation keys, full optimizer
checkpoints and unsafe pickle metadata are not included in the release assets.

Training code is in `tools/free_agent_train.py` and
`tools/free_agent_external_remote.py`. Data generation, admission, masks, precision
and resume checks live alongside them. Training and evaluation remain explicit,
resource-bounded remote operations; downloading a release is not a training launch.
Read [the measured results and reproduction guide](../../docs/POST_JUNCTION_RESEARCH.md)
before interpreting the component metrics or selecting a deployment configuration.
