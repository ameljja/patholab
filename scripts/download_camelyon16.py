"""Download a few CAMELYON16 whole-slide images (and their tumour annotations) into data/wsi.

Source: the CAMELYON16 bucket on the AWS Open Data registry (CC0), the same data set
that PatchCamelyon was cut from. The full set is ~700 GB, so this script fetches only
the handful of slides used in this project. Every file is checked against the MD5
checksum published in the bucket's ``checksums.md5``.

The default slides all come from the CAMELYON16 *test* set, which is also where the
PCam test split comes from, so none of them was seen while training the Stage 2/3 models:

    test_001  macrometastasis   Utrecht (center 1)   1.1 GB
    test_051  macrometastasis   Radboud (center 0)   1.4 GB
    test_065  micrometastasis   Utrecht (center 1)   0.5 GB
    test_062  no metastasis     Utrecht (center 1)   0.5 GB

Usage:
    uv run python scripts/download_camelyon16.py                  # all four (~3.5 GB)
    uv run python scripts/download_camelyon16.py --slides test_065 test_062
    uv run python scripts/download_camelyon16.py --list           # show what would be fetched
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from patholab.download import download, md5sum

BUCKET_URL = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/{path}"


@dataclass(frozen=True)
class SlideFiles:
    """One slide and its checksums; ``annotation_md5`` is None for slides without tumour."""

    name: str
    description: str
    size_gb: float
    image_md5: str
    annotation_md5: str | None


# Checksums copied from CAMELYON16/checksums.md5 in the bucket.
SLIDES: dict[str, SlideFiles] = {
    s.name: s
    for s in [
        SlideFiles(
            "test_001",
            "macrometastasis, Utrecht",
            1.14,
            "8473a1429d4502c30ec1f47f9420144c",
            "59279f7dc2b6dd4a741904aca621501a",
        ),
        SlideFiles(
            "test_051",
            "macrometastasis, Radboud",
            1.38,
            "ae05f351c667b6d4786b62f853eb4125",
            "aa116a387f7b94da1eb6b4993732d744",
        ),
        SlideFiles(
            "test_065",
            "micrometastasis, Utrecht",
            0.45,
            "3669a3b319ed55fe62d5f7a868c24314",
            "f532f6d55c79bdcb65998b8c7bbb2be1",
        ),
        SlideFiles(
            "test_062", "no metastasis, Utrecht", 0.48, "32fb582cf6d6a4fe05b8af3d3cfffa60", None
        ),
    ]
}


def remote_files(slide: SlideFiles) -> list[tuple[str, str]]:
    """(bucket path, md5) pairs for a slide: the image and, if any, its annotation."""
    files = [(f"images/{slide.name}.tif", slide.image_md5)]
    if slide.annotation_md5 is not None:
        files.append((f"annotations/{slide.name}.xml", slide.annotation_md5))
    return files


def fetch(path: str, md5: str, out_dir: Path) -> None:
    """Download one bucket file unless a copy with the right checksum is already present."""
    target = out_dir / Path(path).name
    if target.exists() and md5sum(target) == md5:
        print(f"  skip {target.name} (already present)")
        return
    download(BUCKET_URL.format(path=path), target)
    actual = md5sum(target)
    if actual != md5:
        target.unlink()
        raise RuntimeError(f"MD5 mismatch for {path}: expected {md5}, got {actual}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--slides",
        nargs="+",
        choices=list(SLIDES),
        default=list(SLIDES),
        help="which slides to download (default: all)",
    )
    parser.add_argument("--out", type=Path, default=Path("data/wsi"), help="output directory")
    parser.add_argument("--list", action="store_true", help="only list the selected slides")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = [SLIDES[name] for name in args.slides]
    total = sum(s.size_gb for s in selected)
    for s in selected:
        print(f"  {s.name}  {s.description:<26} {s.size_gb:.2f} GB")
    print(f"  total ~{total:.1f} GB")
    if args.list:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for slide in selected:
        print(f"[{slide.name}]")
        for path, md5 in remote_files(slide):
            fetch(path, md5, args.out)
    print(f"Done. Files are in {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
