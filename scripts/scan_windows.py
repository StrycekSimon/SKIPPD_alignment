#!/usr/bin/env python3
"""Per-2-h-window camera-vs-PV offset estimation.

In each window, the 1-min changes of the image signal are correlated with the 1-min changes of published PV
(changes, not levels: only short events such as cloud edges pin down the timing).
Windows whose PV is (almost) flat are skipped.

Requires image signal to be pre-computed by `image_signal.py` script.
Output columns: date, start (local HH:MM of the window's first minute), offset_s, peak_corr, n_pairs.

    python scan_windows.py --image-signal image_signal.csv \\
        --pv 2017_pv_raw.csv 2018_pv_raw.csv 2019_pv_raw.csv --out offset_windows.csv
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (  # noqa: E402
    SECONDS_PER_DAY,
    SECONDS_PER_MINUTE,
    WINDOW_MINUTES,
    interpolate,
    interpolate_pv,
    read_image_signal,
    read_pv_files,
)

# Candidate offsets: -15..+15 min in 10 s steps
MAX_OFFSET_S, OFFSET_STEP_S = 15 * SECONDS_PER_MINUTE, 10
OFFSETS = np.arange(-MAX_OFFSET_S, MAX_OFFSET_S + 1, OFFSET_STEP_S)
# Windows start every STEP_MINUTES (1 h; half a window)
STEP_MINUTES = 60
# Min number of minutes in a 2-h window with both an image signal and a PVs
MIN_PAIRS = 80
# Min standard deviation (kW) of the 1-min PV changes; below it the sky is too
# steady (clear or overcast) to have events to align
MIN_PV_CHANGE_SD = 0.5
# Days with fewer images are not scanned
MIN_IMAGES_PER_DAY = 200
# Largest gap (s) between two images that interpolation bridges
IMAGE_MAX_GAP_S = 90


def _make_minute_grid(start: int, end: int) -> np.ndarray:
    """Whole minutes from start (rounded up) to end (rounded down), in seconds."""
    minute = SECONDS_PER_MINUTE
    first = (start + minute - 1) // minute * minute
    last = end // minute * minute
    return np.arange(first, last + 1, minute, dtype=np.int64)


def _shifted_pv(grid: np.ndarray, pv_times: np.ndarray, pv_kw: np.ndarray, offset: float) -> np.ndarray:
    return interpolate_pv(grid - offset, pv_times, pv_kw)


def _pv_changes_per_offset(
    grid: np.ndarray,
    pv_times: np.ndarray,
    pv_kw: np.ndarray,
    offsets: np.ndarray = OFFSETS,
) -> np.ndarray:
    """1-min PV changes on the grid for each candidate offset.

    Shape (len(offsets), len(grid) - 1): row k holds the changes for the candidate
    offset offsets[k] seconds; column j is the change from grid minute j to j + 1.
    """
    return np.stack([np.diff(_shifted_pv(grid, pv_times, pv_kw, offset)) for offset in offsets])


def _compute_correlation_curve(
    image_changes: np.ndarray,
    shifted_pv_changes: np.ndarray,
    min_pairs: int,
) -> np.ndarray:
    """Correlation of the image and PV changes per offset.

    NaN where there are fewer than min_pairs valid pairs or either series is constant.
    """
    curve = np.full(len(shifted_pv_changes), np.nan)
    for offset_index, pv_changes_at_offset in enumerate(shifted_pv_changes):
        valid = np.isfinite(image_changes) & np.isfinite(pv_changes_at_offset)
        if (
            valid.sum() >= min_pairs and
            # Skip constant signal - there is no valid alignment
            np.std(image_changes[valid]) > 0 and
            np.std(pv_changes_at_offset[valid]) > 0
        ):
            curve[offset_index] = np.corrcoef(image_changes[valid], pv_changes_at_offset[valid])[0, 1]
    return curve


def _find_peak(curve: np.ndarray) -> tuple[float, float]:
    """(offset, correlation) at the curve's maximum, on the OFFSETS grid."""
    if not np.isfinite(curve).any():
        return np.nan, np.nan
    top = int(np.nanargmax(curve))
    return float(OFFSETS[top]), float(curve[top])


def _make_day_windows(image_times: np.ndarray) -> Iterator[np.ndarray]:
    grid = _make_minute_grid(image_times.min(), image_times.max())
    last_start = max(0, len(grid) - WINDOW_MINUTES)
    window_starts = range(0, last_start + 1, STEP_MINUTES)
    for start in window_starts:
        end = start + WINDOW_MINUTES + 1
        window = grid[start:end]
        if len(window) >= WINDOW_MINUTES:
            yield window


def _scan_window(
    grid: np.ndarray,
    image_times: np.ndarray,
    sat_counts: np.ndarray,
    pv_times: np.ndarray,
    pv_kw: np.ndarray,
) -> tuple[float, float, int] | None:
    """(offset, peak corr, valid pairs) of one window, or None if PV is flat or the data too sparse."""
    image_on_grid = interpolate(grid, image_times, sat_counts, IMAGE_MAX_GAP_S)
    image_changes = np.diff(image_on_grid)
    shifted_pv_changes = _pv_changes_per_offset(grid, pv_times, pv_kw)
    pv_changes_at_0 = shifted_pv_changes[OFFSETS == 0][0]
    valid = np.isfinite(pv_changes_at_0) & np.isfinite(image_changes)
    if valid.sum() < MIN_PAIRS or np.std(pv_changes_at_0[valid]) < MIN_PV_CHANGE_SD:
        return None
    curve = _compute_correlation_curve(image_changes, shifted_pv_changes, min_pairs=MIN_PAIRS)
    if not np.isfinite(curve).any():
        return None
    offset, peak_corr = _find_peak(curve)
    return offset, peak_corr, int(valid.sum())


def _scan_all_days(
    image_times: np.ndarray,
    sat_counts: np.ndarray,
    pv_times: np.ndarray,
    pv_kw: np.ndarray,
) -> list[tuple[str, str, float, float, int]]:
    day_of_image = image_times // SECONDS_PER_DAY
    rows = []
    for day in np.unique(day_of_image):
        in_day = day_of_image == day
        if in_day.sum() < MIN_IMAGES_PER_DAY:
            continue
        for grid in _make_day_windows(image_times[in_day]):
            result = _scan_window(grid, image_times[in_day], sat_counts[in_day], pv_times, pv_kw)
            if result is not None:
                offset, peak_corr, n_pairs = result
                start_time = str(np.datetime64(int(grid[0]), "s"))
                date, start = start_time[:10], start_time[11:16]
                rows.append((date, start, round(offset, 1), round(peak_corr, 3), n_pairs))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-signal", required=True, type=Path, help="output of image_signal.py")
    parser.add_argument("--pv", required=True, nargs="+", type=Path, help="published PV CSV(s)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    rows = _scan_all_days(*read_image_signal(args.image_signal), *read_pv_files(args.pv))
    with open(args.out, "w") as out:
        out.write("date,start,offset_s,peak_corr,n_pairs\n")
        out.writelines(",".join(map(str, row)) + "\n" for row in rows)
    print(f"{len(rows)} windows -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
