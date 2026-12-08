#!/usr/bin/env python3
"""Fit the per-day offset table from the per-window offsets.

Within each drift segment, a Siegel repeated-medians line through the offsets of
the reliable windows (peak corr > 0.40); the table value of a day is that line at
local noon. Writes offsets_segments.json and offsets_daily.csv. Requires numpy and scipy.

    python fit_offset_table.py --windows ../params/offset_windows.csv --image-signal ../params/image_signal.csv --out-dir ../params
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import siegelslopes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (  # noqa: E402
    RELIABLE_CORR,
    date_to_days,
    segment_offset,
    window_centre_days,
)

# Each boundary lies inside a recording gap (no images for >= 5 weeks) across
# which the offset drops.
SEGMENTS = [
    ("2017-03-01", "2017-04-30"),
    ("2017-05-01", "2017-12-14"),
    ("2017-12-15", "2018-04-30"),
    ("2018-05-01", "2018-12-31"),
    ("2019-01-01", "2019-04-30"),
    ("2019-05-01", "2019-12-31")
]
# Min number of reliable windows required for fitting the line
MIN_WINDOWS = 10
# Min number of reliable days and minimal span to fit a line
MIN_DAYS, MIN_SPAN = 3, 7


def _fit_siegel_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Siegel repeated-medians line y = intercept + slope * x.

    Robust to the windows with many outliers, which would otherwise
    tilt a least-squares line.
    """
    fit = siegelslopes(y, x)
    return float(fit.intercept), float(fit.slope)


def _read_windows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with path.open() as src:
        rows = list(csv.DictReader(src))
    dates = np.array([row["date"] for row in rows])
    times = np.array([window_centre_days(row["date"], row["start"]) for row in rows])
    offsets = np.array([float(row["offset_s"]) for row in rows])
    peak_corrs = np.array([float(row["peak_corr"]) for row in rows])
    return dates, times, offsets, peak_corrs


def _fit_segment(
    start: str,
    end: str,
    dates: np.ndarray,
    days_since_start: np.ndarray,
    offsets: np.ndarray,
) -> dict:
    n_days = len(set(dates))
    if len(offsets) < MIN_WINDOWS:
        # Not enough data
        return {
            "start": start,
            "end": end,
            "fit": "insufficient",
            "n_reliable_windows": len(offsets),
            "n_reliable_days": n_days,
            "median_offset_s": round(float(np.median(offsets)), 1)
        }

    if n_days < MIN_DAYS or np.ptp(days_since_start) < MIN_SPAN:
        # Enough data but too short span
        intercept, slope, fit_type = float(np.median(offsets)), 0.0, "constant"
    else:
        intercept, slope = _fit_siegel_line(days_since_start, offsets)
        fit_type = "linear"

    residuals = offsets - (intercept + slope * days_since_start)
    median_abs_deviation = float(np.median(np.abs(residuals - np.median(residuals))))
    return {
        "start": start,
        "end": end,
        "fit": fit_type,
        "offset_at_start_s": round(intercept, 2),
        "drift_s_per_day": round(slope, 4),
        "n_reliable_windows": len(offsets),
        "n_reliable_days": n_days,
        "first_reliable_day": str(min(dates)),
        "last_reliable_day": str(max(dates)),
        "residual_median_s": round(float(np.median(residuals)), 1),
        "residual_mad_s": round(median_abs_deviation, 1),
    }


def _fit_segments(
    dates: np.ndarray,
    times: np.ndarray,
    offsets: np.ndarray,
    peak_corrs: np.ndarray,
    segments: list[tuple[str, str]] = SEGMENTS,
) -> list[dict]:
    reliable = peak_corrs > RELIABLE_CORR
    seg_fits = []
    for start, end in segments:
        in_segment = reliable & (dates >= start) & (dates <= end)
        if in_segment.any():
            days_since_start = times[in_segment] - date_to_days(start)
            seg_fits.append(
                _fit_segment(start, end, dates[in_segment], days_since_start, offsets[in_segment])
            )
        else:
            seg_fits.append({
                "start": start,
                "end": end,
                "fit": "none",
                "n_reliable_windows": 0,
                "n_reliable_days": 0
            })
    return seg_fits


def _make_day_row(segment: dict, date: str, day_reliable_offsets: np.ndarray) -> dict:
    """Table row of one day"""
    n_day_offsets = len(day_reliable_offsets)
    day_median = round(float(np.median(day_reliable_offsets)), 1) if n_day_offsets else None
    segment_label = f"{segment['start']}..{segment['end']}"

    if segment["fit"] in ("insufficient", "none"):
        return {
            "date": date,
            "L_seconds": None,
            "segment": segment_label,
            "fit": segment["fit"],
            "n_reliable_windows_this_day": n_day_offsets,
            "day_median_offset_s": day_median,
        }

    offset = segment_offset(segment, date_to_days(date) + 0.5) # move to midday
    return {
        "date": date,
        "L_seconds": round(offset, 1),
        "segment": segment_label,
        "fit": segment["fit"],
        "n_reliable_windows_this_day": n_day_offsets,
        "day_median_offset_s": day_median,
    }


def _make_daily_rows(
    seg_fits: list[dict],
    dates: np.ndarray,
    peak_corrs: np.ndarray,
    offsets: np.ndarray,
    image_days: set[str],
) -> list[dict]:
    reliable = peak_corrs > RELIABLE_CORR
    rows = []
    for seg_fit in seg_fits:
        one_day = np.timedelta64(1, "D")
        start = np.datetime64(seg_fit["start"])
        end = np.datetime64(seg_fit["end"]) + one_day
        for day in np.arange(start, end):
            date = str(day)
            if date in image_days:
                rows.append(
                    _make_day_row(seg_fit, date, offsets[reliable & (dates == date)])
                )
    return rows


def _read_image_days(path: Path) -> set[str]:
    """Dates (YYYY-MM-DD) that have at least one image in image_signal.csv"""
    with path.open() as src:
        next(src)
        return {line[:10] for line in src if line[:4].isdigit()}


SEGMENTS_CONVENTION = ("L_seconds > 0: the camera shows a change L seconds after the PV record. "
                       "PV matching an image stamped t is PV(t - L).")


def _write_segments_json(path: Path, seg_fits: list[dict]) -> None:
    content = {
        "convention": SEGMENTS_CONVENTION,
        "reliable_peak_corr": RELIABLE_CORR,
        "segments": seg_fits,
    }
    path.write_text(json.dumps(content, indent=1))


def _write_daily_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_outputs(out_dir: Path, seg_fits: list[dict], rows: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_segments_json(out_dir / "offsets_segments.json", seg_fits)
    _write_daily_csv(out_dir / "offsets_daily.csv", rows)


def _print_summary(seg_fits: list[dict], rows: list[dict], out_dir: Path) -> None:
    fitted = sum(seg_fit["fit"] in ("linear", "constant") for seg_fit in seg_fits)
    with_offset = sum(row["L_seconds"] is not None for row in rows)
    print(f"{fitted} of {len(seg_fits)} segments fitted; "
          f"{with_offset} of {len(rows)} days have an offset -> {out_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", required=True, type=Path, help="output of scan_windows.py")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--image-signal", required=True, type=Path,
                        help="output of image_signal.py; the table gets one row per day with images")
    args = parser.parse_args(argv)

    dates, times, offsets, peak_corrs = _read_windows(args.windows)
    seg_fits = _fit_segments(dates, times, offsets, peak_corrs)
    image_days = _read_image_days(args.image_signal)
    rows = _make_daily_rows(seg_fits, dates, peak_corrs, offsets, image_days)
    _write_outputs(args.out_dir, seg_fits, rows)
    _print_summary(seg_fits, rows, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
