#!/usr/bin/env python3
"""Image signal of every 1-min sky image in the SKIPP'D raw release.

Reads the monthly archives <YYYY>_<MM>_images_raw.tar and any directory of
extracted YYYYMMDDHHMMSS.jpg images under --dataset-dir, and writes one row per
image: timestamp, saturated-pixel count.

    python image_signal.py --dataset-dir /data/skippd_raw --out image_signal.csv --jobs 16
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import tarfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

ARCHIVE_NAME = re.compile(r"^\d{4}_\d{2}_images_raw\.tar$")
IMAGE_NAME = re.compile(r"^(\d{14})\.jpg$")
# A pixel is saturated if all three channels are >= SAT_LEVEL; counted on an IMG_SIZE x IMG_SIZE resize
SAT_LEVEL, IMG_SIZE = 245, 256


def _count_saturated_pixels(image_file: str | Path | BinaryIO) -> int:
    with Image.open(image_file) as image:
        # Double resize to avoid artifacts when downscaling but gain speed at the same time.
        # Shrinking inside the decoder skips the full-resolution decode, which is most of the cost.
        image.draft("RGB", (2 * IMG_SIZE, 2 * IMG_SIZE))
        pixels = np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    return int((pixels.min(axis=2) >= SAT_LEVEL).sum())


def _scan_archive(path: str) -> tuple[str, list[tuple[str, int]]]:
    counts = []
    with tarfile.open(path) as archive:
        for member in archive:
            match = IMAGE_NAME.match(os.path.basename(member.name))
            if member.isfile() and match:
                try:
                    image_bytes = io.BytesIO(archive.extractfile(member).read())
                    counts.append((match.group(1), _count_saturated_pixels(image_bytes)))
                except Exception as err:
                    print(f"> skip {member.name}: {err}", file=sys.stderr)
    return path, counts


def _scan_directory(path: str) -> tuple[str, list[tuple[str, int]]]:
    counts = []
    for name in sorted(os.listdir(path)):
        match = IMAGE_NAME.match(name)
        if match:
            try:
                counts.append((match.group(1), _count_saturated_pixels(os.path.join(path, name))))
            except Exception as err:
                print(f"> skip {name}: {err}", file=sys.stderr)
    return path, counts


def _run_job(
    job: tuple[Callable[[str], tuple[str, list[tuple[str, int]]]], str],
) -> tuple[str, list[tuple[str, int]]]:
    scan_function, path = job
    return scan_function(path)


def _find_sources(dataset_dir: Path) -> tuple[list[str], list[str]]:
    archives, image_dirs = [], []
    for folder, _, names in os.walk(dataset_dir, followlinks=True):
        archives += [os.path.join(folder, name) for name in names if ARCHIVE_NAME.match(name)]
        if any(IMAGE_NAME.match(name) for name in names):
            image_dirs.append(folder)
    return sorted(archives), sorted(image_dirs)


def _write_signal(counts: dict[str, int], path: Path) -> None:
    with open(path, "w") as out:
        out.write("timestamp,sat_pixels\n")
        for stamp in sorted(counts):
            iso = f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[8:10]}:{stamp[10:12]}:{stamp[12:14]}"
            out.write(f"{iso},{counts[stamp]}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", required=True, type=Path,
                        help="SKIPP'D raw release: monthly image tar files and/or extracted image folders")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)

    archives, image_dirs = _find_sources(args.dataset_dir)
    print(f"{len(archives)} archives, {len(image_dirs)} extracted day directories", file=sys.stderr)
    jobs = [(_scan_archive, path) for path in archives] + [(_scan_directory, path) for path in image_dirs]
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for path, source_counts in pool.map(_run_job, jobs):
            # An image found both in an archive and extracted is assumed identical in both
            counts.update(source_counts)
            print(f"  {path}: {len(source_counts)} images", file=sys.stderr)
    _write_signal(counts, args.out)
    print(f"{len(counts)} images -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
