"""Offline tests for scripts/download_camelyon16.py (no network access)."""

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_camelyon16.py"


@pytest.fixture(scope="module")
def dl():
    spec = importlib.util.spec_from_file_location("download_camelyon16", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # required by @dataclass during exec
    spec.loader.exec_module(module)
    return module


def test_slides_have_valid_checksums(dl):
    md5 = re.compile(r"^[0-9a-f]{32}$")
    for name, slide in dl.SLIDES.items():
        assert slide.name == name
        assert md5.match(slide.image_md5)
        assert slide.annotation_md5 is None or md5.match(slide.annotation_md5)


def test_tumour_slides_come_with_annotations(dl):
    files = dl.remote_files(dl.SLIDES["test_065"])
    assert [path for path, _ in files] == ["images/test_065.tif", "annotations/test_065.xml"]
    assert dl.remote_files(dl.SLIDES["test_062"]) == [
        ("images/test_062.tif", dl.SLIDES["test_062"].image_md5)
    ]


def test_fetch_skips_file_with_matching_checksum(dl, tmp_path, monkeypatch):
    payload = b"lymph node"
    (tmp_path / "test_062.tif").write_bytes(payload)
    monkeypatch.setattr(dl, "download", lambda *a, **k: pytest.fail("should not download"))
    dl.fetch("images/test_062.tif", hashlib.md5(payload).hexdigest(), tmp_path)


def test_fetch_removes_corrupt_download(dl, tmp_path, monkeypatch):
    def fake_download(url, dst):
        assert url.endswith("/CAMELYON16/images/test_062.tif")
        dst.write_bytes(b"truncated")

    monkeypatch.setattr(dl, "download", fake_download)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        dl.fetch("images/test_062.tif", "0" * 32, tmp_path)
    assert not (tmp_path / "test_062.tif").exists()


def test_list_only_downloads_nothing(dl, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dl, "download", lambda *a, **k: pytest.fail("should not download"))
    assert dl.main(["--list", "--out", str(tmp_path / "wsi")]) == 0
    assert "total" in capsys.readouterr().out
    assert not (tmp_path / "wsi").exists()
