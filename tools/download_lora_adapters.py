"""Download and verify a published PlanProof adapter without loading a model."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

MANIFEST = Path(__file__).resolve().parents[1] / "models/lora-v1/manifest.json"


def install_archive(data: bytes, model: dict, output: Path) -> None:
    """Validate the complete archive before creating any output files."""
    if len(data) != model["bytes"] or sha256(data).hexdigest() != model["sha256"]:
        raise ValueError("Adapter archive differs from the published manifest")
    expected = model["files"]
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("Unexpected adapter archive members")
        payloads = {}
        for name in names:
            if name not in {"adapter_config.json", "adapter_model.safetensors", "README.md"}:
                raise ValueError("Unsupported adapter member")
            payload = archive.read(name)
            if sha256(payload).hexdigest() != expected[name]:
                raise ValueError(f"Adapter member hash differs: {name}")
            payloads[name] = payload
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (output / name).write_bytes(payload)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    models = {model["id"]: model for model in manifest["models"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(models))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = models[args.model]
    url = manifest["asset_base_url"] + model["asset"]
    if not url.startswith("https://github.com/Willi-CQ/Planproof/releases/download/"):
        raise ValueError("Unexpected model publisher")
    with urlopen(url, timeout=120) as response:
        data = response.read(model["bytes"] + 1)
    install_archive(data, model, args.output)
    print(f"Verified {args.model} in {args.output}")


if __name__ == "__main__":
    main()
