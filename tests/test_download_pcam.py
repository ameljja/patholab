"""Offline tests for scripts/download_pcam.py (no network access)."""

import gzip
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_pcam.py"


@pytest.fixture(scope="module")
def dl():
    spec = importlib.util.spec_from_file_location("download_pcam", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # required by @dataclass during exec
    spec.loader.exec_module(module)
    return module


def test_md5sum_matches_hashlib(dl, tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"patholab" * 1000)
    assert dl.md5sum(f) == hashlib.md5(b"patholab" * 1000).hexdigest()


def test_gunzip_roundtrip(dl, tmp_path):
    payload = b"hematoxylin and eosin" * 500
    src = tmp_path / "a.h5.gz"
    src.write_bytes(gzip.compress(payload))
    dst = tmp_path / "a.h5"
    dl.gunzip(src, dst)
    assert dst.read_bytes() == payload
    assert not (tmp_path / "a.h5.part").exists()


def test_every_split_has_x_y_meta(dl):
    for split, files in dl.FILES.items():
        names = [f.name for f in files]
        assert any(n.endswith(f"{split}_x.h5.gz") for n in names)
        assert any(n.endswith(f"{split}_y.h5.gz") for n in names)
        assert any(n.endswith(f"{split}_meta.csv") for n in names)


def test_final_path_strips_gz(dl, tmp_path):
    remote = dl.RemoteFile("camelyonpatch_level_2_split_test_y.h5.gz", "0" * 32)
    assert dl.final_path(tmp_path, remote).name == "camelyonpatch_level_2_split_test_y.h5"


def test_fetch_skips_existing(dl, tmp_path, monkeypatch):
    remote = dl.FILES["test"][1]
    dl.final_path(tmp_path, remote).write_bytes(b"already here")
    monkeypatch.setattr(dl, "download", lambda *a, **k: pytest.fail("should not download"))
    dl.fetch(remote, tmp_path, keep_gz=False)
