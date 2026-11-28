"""Download the PatchCamelyon (PCam) dataset into data/pcam.

Source: Zenodo record 2546921 (Veeling et al., "Rotation Equivariant CNNs for
Digital Pathology", 2018). Files are gzipped HDF5; this script verifies the MD5
checksum of each download and decompresses it in a streaming fashion, so the
~6 GB training file never has to fit in RAM.

Usage:
    uv run python scripts/download_pcam.py                  # all splits
    uv run python scripts/download_pcam.py --splits valid test
    uv run python scripts/download_pcam.py --keep-gz        # keep .gz archives

Disk space: ~8 GB for the archives + ~8 GB decompressed (archives are deleted
after successful decompression unless --keep-gz is given).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ZENODO_URL = "https://zenodo.org/records/2546921/files/{name}?download=1"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass(frozen=True)
class RemoteFile:
    name: str
    md5: str


# Checksums as published in the Zenodo record metadata.
FILES: dict[str, list[RemoteFile]] = {
    "train": [
        RemoteFile("camelyonpatch_level_2_split_train_x.h5.gz", "1571f514728f59376b705fc836ff4b63"),
        RemoteFile("camelyonpatch_level_2_split_train_y.h5.gz", "35c2d7259d906cfc8143347bb8e05be7"),
        RemoteFile(
            "camelyonpatch_level_2_split_train_meta.csv", "5a3dd671e465cfd74b5b822125e65b0a"
        ),
    ],
    "valid": [
        RemoteFile("camelyonpatch_level_2_split_valid_x.h5.gz", "d5b63470df7cfa627aeec8b9dc0c066e"),
        RemoteFile("camelyonpatch_level_2_split_valid_y.h5.gz", "2b85f58b927af9964a4c15b8f7e8f179"),
        RemoteFile(
            "camelyonpatch_level_2_split_valid_meta.csv", "67589e00a4a37ec317f2d1932c7502ca"
        ),
    ],
    "test": [
        RemoteFile("camelyonpatch_level_2_split_test_x.h5.gz", "d8c2d60d490dbd479f8199bdfa0cf6ec"),
        RemoteFile("camelyonpatch_level_2_split_test_y.h5.gz", "60a7035772fbdb7f34eb86d4420cf66a"),
        RemoteFile("camelyonpatch_level_2_split_test_meta.csv", "3455fd69135b66734e1008f3af684566"),
    ],
}


def md5sum(path: Path) -> str:
    """Compute the MD5 hex digest of a file, reading it in chunks."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def gunzip(src: Path, dst: Path) -> None:
    """Stream-decompress a .gz file; writes to a temp file first so partial output never lingers."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    with gzip.open(src, "rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, CHUNK_SIZE)
    tmp.replace(dst)


def download(url: str, dst: Path) -> None:
    """Download url to dst with a simple progress indicator.

    In an interactive terminal the progress line is redrawn in place; otherwise
    (logs, pipes) a line is printed only every 10% to keep the output short.
    """
    tmp = dst.with_suffix(dst.suffix + ".part")
    interactive = sys.stdout.isatty()
    last_decile = -1
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(CHUNK_SIZE):
            out.write(chunk)
            done += len(chunk)
            if not total:
                continue
            pct = 100 * done / total
            line = f"  {dst.name}: {done / 1e6:,.0f}/{total / 1e6:,.0f} MB ({pct:.0f}%)"
            if interactive:
                print(f"\r{line}", end="", flush=True)
            elif int(pct // 10) > last_decile:
                last_decile = int(pct // 10)
                print(line, flush=True)
    if interactive:
        print()
    tmp.replace(dst)


def final_path(out_dir: Path, remote: RemoteFile) -> Path:
    """Path of the file as it should exist after processing (decompressed if gzipped)."""
    name = remote.name.removesuffix(".gz")
    return out_dir / name


def fetch(remote: RemoteFile, out_dir: Path, keep_gz: bool) -> None:
    target = final_path(out_dir, remote)
    if target.exists():
        print(f"  skip {target.name} (already present)")
        return

    archive = out_dir / remote.name
    if not archive.exists() or md5sum(archive) != remote.md5:
        download(ZENODO_URL.format(name=remote.name), archive)

    actual = md5sum(archive)
    if actual != remote.md5:
        archive.unlink()
        raise RuntimeError(f"MD5 mismatch for {remote.name}: expected {remote.md5}, got {actual}")

    if remote.name.endswith(".gz"):
        print(f"  decompressing {remote.name} ...")
        gunzip(archive, target)
        if not keep_gz:
            archive.unlink()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=list(FILES),
        default=list(FILES),
        help="which splits to download (default: all)",
    )
    parser.add_argument("--out", type=Path, default=Path("data/pcam"), help="output directory")
    parser.add_argument("--keep-gz", action="store_true", help="keep .gz archives")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        print(f"[{split}]")
        for remote in FILES[split]:
            fetch(remote, args.out, args.keep_gz)
    print(f"Done. Files are in {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
