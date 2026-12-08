#!/usr/bin/env python3
"""Shift the published SKIPP'D PV record onto the camera time base, day by day.

Writes a CSV in the published format (same header, timestamps and line
endings) whose value at time t is PV(t - L_day), linearly interpolated between
readings at most 61 s apart (else empty). Days with a null offset are written
empty; days missing from the table are kept (--missing keep) or emptied
(--missing blank). Days of a segment given with --skip-segment are kept as
published. Rows with a repeated timestamp (the autumn DST hour) are
left unchanged. Requires numpy and pandas.

    python align_pv.py --pv 2018_pv_raw.csv --table ../params/offsets_daily.csv --out 2018_pv_aligned.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import interpolate_pv, timestamps_to_seconds  # noqa: E402


def _load_offset_table(path: Path) -> dict[str, float | None]:
    """{'YYYY-MM-DD': seconds or None}"""
    with path.open(newline="") as src:
        return {
            row["date"]: float(row["L_seconds"]) if row["L_seconds"] else None
            for row in csv.DictReader(src)
        }


def _load_segment_days(path: Path) -> dict[str, set[str]]:
    """{'YYYY-MM-DD..YYYY-MM-DD': dates of that segment in the offset table}"""
    segment_days: dict[str, set[str]] = {}
    with path.open(newline="") as src:
        for row in csv.DictReader(src):
            segment_days.setdefault(row["segment"], set()).add(row["date"])
    return segment_days


def _read_published_pv(path: Path) -> tuple[str, str, list[str], list[str], np.ndarray, np.ndarray]:
    raw = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(eol)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    header, body = lines[0], lines[1:]
    stamps = [line.split(",", 1)[0] for line in body]
    value_strings = [line.split(",", 1)[1] if "," in line else "" for line in body]
    times = timestamps_to_seconds(pd.Series(stamps))
    power_kw = pd.to_numeric(pd.Series(value_strings), errors="coerce").to_numpy(float)
    return header, eol, stamps, value_strings, times, power_kw


def _align_by_day(
    times: np.ndarray,
    power_kw: np.ndarray,
    dates: np.ndarray,
    table: dict[str, float | None],
    missing: str,
    skipped_days: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    repeated = pd.Series(times).duplicated(keep=False).to_numpy()
    usable = ~repeated & np.isfinite(power_kw)
    order = np.argsort(times[usable], kind="stable")
    source_times, source_kw = times[usable][order], power_kw[usable][order]

    aligned = power_kw.copy()
    unchanged = np.zeros(len(times), bool)
    for date in pd.unique(dates):
        pv_rows = np.flatnonzero(dates == date)
        if date not in table:
            if missing == "keep":
                unchanged[pv_rows] = True
            else:
                aligned[pv_rows] = np.nan
            continue
        if date in skipped_days:
            unchanged[pv_rows] = True
            continue
        offset = table[date]
        if offset is None:
            aligned[pv_rows] = np.nan
            continue
        shifted_pvs = pv_rows[~repeated[pv_rows]]
        unchanged[pv_rows[repeated[pv_rows]]] = True
        # Interpolation is needed to support sub-minute alignment.
        aligned[shifted_pvs] = interpolate_pv(times[shifted_pvs] - offset, source_times, source_kw)
    return aligned, unchanged


def _format_value(value: float) -> str:
    return "" if not np.isfinite(value) else f"{value:.9g}"


def _write_aligned(
    path: Path,
    header: str,
    eol: str,
    stamps: list[str],
    value_strings: list[str],
    aligned: np.ndarray,
    unchanged: np.ndarray,
) -> None:
    with path.open("w", newline="") as out:
        out.write(header + eol)
        for i in range(len(stamps)):
            value = value_strings[i] if unchanged[i] else _format_value(aligned[i])
            out.write(f"{stamps[i]},{value}{eol}")


def _print_report(
    out_path: Path,
    dates: np.ndarray,
    table: dict[str, float | None],
    aligned: np.ndarray,
    unchanged: np.ndarray,
    missing: str,
    skipped_days: set[str],
) -> None:
    days = set(dates)
    n_skipped = len(days & skipped_days)
    n_shifted = sum(table.get(date) is not None for date in days) - n_skipped
    n_absent = sum(date not in table for date in days)
    n_empty = int((~unchanged & np.isnan(aligned)).sum())
    print(f"{out_path}: {len(dates)} rows, {n_shifted} days shifted, {n_skipped} days of skipped segments "
          f"kept, {n_absent} days absent from table ({'kept' if missing == 'keep' else 'blanked'}), "
          f"{n_empty} rows written empty")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pv", required=True, type=Path, help="published PV CSV (Date,Huang_E4102_kW)")
    parser.add_argument("--table", required=True, type=Path, help="offset table, offsets_daily.csv")
    parser.add_argument("--out", required=True, type=Path, help="aligned PV CSV to write")
    parser.add_argument("--missing", choices=("keep", "blank"), default="keep",
                        help="days absent from the table: keep published values (default) or blank them")
    parser.add_argument("--skip-segment", action="append", default=[], metavar="SEGMENT",
                        help="keep the published values on the days of this segment, as named in the "
                             "table's segment column (e.g. 2019-05-01..2019-12-31); repeatable")
    args = parser.parse_args(argv)

    table = _load_offset_table(args.table)
    segment_days = _load_segment_days(args.table)
    unknown = [segment for segment in args.skip_segment if segment not in segment_days]
    if unknown:
        parser.error(f"unknown segment(s) {', '.join(unknown)}; the table has {', '.join(segment_days)}")
    skipped_days = set().union(*(segment_days[segment] for segment in args.skip_segment))
    header, eol, stamps, value_strings, times, power_kw = _read_published_pv(args.pv)
    dates = np.array([stamp[:10] for stamp in stamps])
    aligned, unchanged = _align_by_day(times, power_kw, dates, table, args.missing, skipped_days)
    _write_aligned(args.out, header, eol, stamps, value_strings, aligned, unchanged)
    _print_report(args.out, dates, table, aligned, unchanged, args.missing, skipped_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
