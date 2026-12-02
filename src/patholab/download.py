"""Download helpers shared by the dataset scripts: chunked MD5 and resumable-safe downloads."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

CHUNK_SIZE = 1024 * 1024  # 1 MiB


def md5sum(path: Path) -> str:
    """Compute the MD5 hex digest of a file, reading it in chunks."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dst: Path) -> None:
    """Download url to dst with a simple progress indicator.

    Data goes to ``dst.part`` first and is renamed only when complete, so an
    interrupted download never leaves a truncated file under the final name.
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
