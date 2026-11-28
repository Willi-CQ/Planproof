"""Archive restore checks use tiny synthetic bytes, never model inference."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from tools.download_lora_adapters import install_archive


def packet(extra=None):
    files = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"fixture", "README.md": b"Fixture"}
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        if extra:
            archive.writestr(extra, b"not allowed")
    data = stream.getvalue()
    model = {"bytes": len(data), "sha256": sha256(data).hexdigest(),
             "files": {name: sha256(value).hexdigest() for name, value in files.items()}}
    return data, model


def test_verified_members_are_restored(tmp_path):
    data, model = packet()
    install_archive(data, model, tmp_path / "adapter")
    assert (tmp_path / "adapter/adapter_model.safetensors").read_bytes() == b"fixture"


def test_corruption_is_rejected_before_writing(tmp_path):
    data, model = packet()
    with pytest.raises(ValueError, match="archive differs"):
        install_archive(data + b"corrupt", model, tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()


def test_member_corruption_is_rejected_before_writing(tmp_path):
    data, model = packet()
    model["files"]["README.md"] = "0" * 64
    with pytest.raises(ValueError, match="member hash differs"):
        install_archive(data, model, tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()


def test_unexpected_paths_and_existing_files_are_rejected(tmp_path):
    data, model = packet("../outside")
    with pytest.raises(ValueError, match="Unexpected"):
        install_archive(data, model, tmp_path / "adapter")
    data, model = packet()
    (tmp_path / "keep").write_text("keep")
    with pytest.raises(ValueError, match="empty output"):
        install_archive(data, model, tmp_path)
    assert (tmp_path / "keep").read_text() == "keep"
