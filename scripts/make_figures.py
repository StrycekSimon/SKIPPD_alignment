#!/usr/bin/env python3
"""Draw fig1 (offset per window and the segment lines) and, with --pv and
--pv-aligned, the image signal against published and aligned PV: fig2 (one window
per sample day) and fig3 (all-day alignment of one sample day).

Requires output from the following scripts:
- scan_windows.py: offset_windows.csv
- fit_offset_table.py: offsets_segments.json
- for fig2 and fig3 (sample days, drawn only with --pv and --pv-aligned): image_signal.py
  (image_signal.csv), fit_offset_table.py (offsets_daily.csv) and align_pv.py
  (the aligned PV CSV)

    python make_figures.py --params ../params --out ../evidence \\
        --pv <folder>/2017_pv_raw.csv <folder>/2018_pv_raw.csv <folder>/2019_pv_raw.csv \\
        --pv-aligned ../results/2017_pv_aligned.csv ../results/2018_pv_aligned.csv ../results/2019_pv_aligned.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import (  # noqa: E402
    RELIABLE_CORR,
    MINUTES_PER_DAY,
    MINUTES_PER_HOUR,
    SECONDS_PER_DAY,
    SECONDS_PER_MINUTE,
    date_to_days,
    read_image_signal,
    read_pv_files,
    segment_offset,
    window_centre_days,
)

INK, INK2 = "#0b0b0b", "#52514e"
BLUE, ORANGE = "#2a78d6", "#eb6834"
GRID, GREY = "#d9d8d4", "#b9b8b3"

# fig2: one window per sample day; picked by hand
SAMPLE_WINDOWS = {
    "2017-09-12": ("10:00", "10:30"),
    "2018-02-19": ("09:20", "09:50"),
    "2018-10-27": ("14:30", "15:00"),
    "2019-02-03": ("13:00", "13:20"),
}
# fig3: a whole day where the shift is well visible
WHOLE_DAY_SAMPLE = ("2018-10-27", ("09:00", "15:00"))
plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


def _read_windows(path: Path) -> dict[str, np.ndarray]:
    with path.open() as src:
        rows = list(csv.DictReader(src))
    days = np.array([window_centre_days(row["date"], row["start"]) for row in rows])
    minutes = np.round(days * MINUTES_PER_DAY).astype(np.int64)
    return {
        "time": minutes.astype("datetime64[m]"),
        "offset": np.array([float(row["offset_s"]) for row in rows]),
        "peak_corr": np.array([float(row["peak_corr"]) for row in rows])
    }


def _select_fitted_segments(segments: list[dict]) -> list[dict]:
    return [seg for seg in segments if seg.get("fit") in ("linear", "constant")]


def _save_figure(fig, out_dir: Path, name: str, vector: bool = False) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    if vector:
        fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _draw_segment_lines(ax, segments: list[dict]) -> None:
    for i, seg in enumerate(_select_fitted_segments(segments)):
        first = np.datetime64(seg["first_reliable_day"])
        last = np.datetime64(seg["last_reliable_day"]) + np.timedelta64(1, "D")
        offsets_s = [segment_offset(seg, date_to_days(str(day))) for day in (first, last)]
        offsets_min = [offset / SECONDS_PER_MINUTE for offset in offsets_s]
        ax.plot(
            [first.astype(object), last.astype(object)],
            offsets_min,
            color=ORANGE,
            lw=2.4,
            solid_capstyle="round",
            label="fitted linear clock divergence (per segment)" if i == 0 else None
        )


def _make_timeline_figure(
    windows: dict[str, np.ndarray],
    segments: list[dict],
    out_dir: Path,
) -> None:
    times, offsets, reliable = windows["time"], windows["offset"], windows["peak_corr"] > RELIABLE_CORR
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.scatter(
        times[~reliable].astype(object),
        offsets[~reliable] / SECONDS_PER_MINUTE,
        s=5,
        color=GREY,
        lw=0,
        label=f"window, weak alignment fit (corr <= {RELIABLE_CORR}, n={int((~reliable).sum())})"
    )
    ax.scatter(
        times[reliable].astype(object),
        offsets[reliable] / SECONDS_PER_MINUTE,
        s=7,
        color=BLUE,
        lw=0,
        alpha=0.75,
        label=f"window, strong alignment fit (corr > {RELIABLE_CORR}, n={int(reliable.sum())})"
    )
    _draw_segment_lines(ax, segments)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("temporal offset L (min)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(color=GRID, lw=0.6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        fontsize=8.5,
        frameon=False,
        ncol=3,
        markerscale=2.5
    )
    ax.set_title(
        "SKIPP'D published camera signal vs PV timing mismatch",
        loc="left",
        color=INK,
        fontsize=11
    )
    _save_figure(fig, out_dir, "fig1_offset_timeline", vector=True)


def _read_table(path: Path) -> dict[str, float | None]:
    with path.open() as src:
        return {
            row["date"]: (
                float(row["L_seconds"]) if row["L_seconds"]
                else None
            )
            for row in csv.DictReader(src)
        }


def _to_seconds(date: str, hhmm: str) -> int:
    hours, minutes = map(int, hhmm.split(":"))
    return (
        date_to_days(date) * SECONDS_PER_DAY
        + (hours * MINUTES_PER_HOUR + minutes) * SECONDS_PER_MINUTE
    )


def _scale(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return (values - low) / (high - low) if high > low else values * 0


def _cut(series: tuple[np.ndarray, np.ndarray], start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    times, values = series
    inside = (start <= times) & (times <= end)
    return times[inside], values[inside]


def _mark_offset(ax, times: np.ndarray, published: np.ndarray, offset: float) -> None:
    """Arrow of length L from the steepest change of published PV to where it lies after alignment."""
    steps = np.where(times[1:] + offset <= times[-1], np.abs(np.diff(published)), -1)
    i = int(np.nanargmax(steps))
    t_change = (times[i] + times[i + 1]) / 2
    y = (published[i] + published[i + 1]) / 2
    to_clock = lambda seconds: np.datetime64(int(round(seconds)), "s").astype(object)  # noqa: E731
    ax.annotate(
        "",
        xy=(to_clock(t_change + offset), y),
        xytext=(to_clock(t_change), y),
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.3}
    )
    ax.annotate(
        f"L = {offset:+.0f} s",
        xy=(to_clock(t_change + offset / 2), y),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}
    )


def _draw_sample_day(
    axes,
    date: str,
    window: tuple[str, str],
    offset: float,
    image_signal,
    published_pv,
    aligned_pv,
    whole_day: bool = False
) -> None:
    line_width = 1.0 if whole_day else 1.6
    start, end = _to_seconds(date, window[0]), _to_seconds(date, window[1])
    image_times, image = _cut(image_signal, start, end)
    published_times, published = _cut(published_pv, start, end)
    aligned_times, aligned = _cut(aligned_pv, start, end)
    # PV stays in kW as published; the image signal is rescaled onto the PV range of the window
    low = min(np.nanmin(published), np.nanmin(aligned))
    high = max(np.nanmax(published), np.nanmax(aligned))
    image = low + _scale(image, np.nanmin(image), np.nanmax(image)) * (high - low)
    to_clock = lambda times: times.astype("datetime64[s]").astype(object)  # noqa: E731
    ax_published, ax_aligned = axes
    for ax, times, pv, colour, label in (
        (ax_published, published_times, published, ORANGE, "PV as published"),
        (ax_aligned, aligned_times, aligned, BLUE, "PV aligned (published shifted by L)")
    ):
        ax.plot(
            to_clock(image_times),
            image,
            color=INK2,
            lw=line_width,
            label="image signal (rescaled to PV)"
        )
        ax.plot(
            to_clock(times),
            pv,
            color=colour,
            lw=line_width,
            label=label
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(color=GRID, lw=0.6)

    if not whole_day:
        _mark_offset(ax_published, published_times.astype(float), published, offset)

    span = f"{date} {window[0]}-{window[1]}"
    ax_published.set_title(f"{span}: as published", loc="left", fontsize=10, color=INK)
    ax_aligned.set_title(
        f"{span}: aligned with L = {offset:+.0f} s",
        loc="left",
        fontsize=10,
        color=INK
    )
    ax_published.set_ylabel("published PV (kW) /\nscaled image signal")


def _draw_sample_figure(rows: list[tuple[str, tuple[str, str]]], inputs: tuple, whole_day: bool,
                        out_dir: Path, name: str) -> None:
    """One row per (date, window): image signal against PV as published (left) and PV aligned (right).

    PV is drawn in kW as published; the image signal is min-max rescaled onto the PV range of
    each window. The two have different units, so only the timing of events is comparable.
    """
    table, image_signal, published_pv, aligned_pv = inputs
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 2.6 * len(rows)), sharey="row", squeeze=False)
    for row, (date, window) in zip(axes, rows):
        _draw_sample_day(
            row,
            date,
            window,
            table[date],
            image_signal,
            published_pv,
            aligned_pv,
            whole_day
        )
    for ax in axes[0]:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2, fontsize=8.5, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("local time as published")
    if not whole_day:
        fig.text(0.01, 0.005, "PV is shown in kW as published. The image signal is min-max rescaled "
                 "onto the PV range of each window.", fontsize=8.5, color=INK2)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
    else:
        fig.tight_layout()
    _save_figure(fig, out_dir, name)


def _make_sample_figures(params: Path, pv: list[Path], pv_aligned: list[Path], out_dir: Path) -> None:
    inputs = (
        _read_table(params / "offsets_daily.csv"),
        read_image_signal(params / "image_signal.csv"),
        read_pv_files(pv), read_pv_files(pv_aligned)
    )
    _draw_sample_figure(list(SAMPLE_WINDOWS.items()), inputs, False, out_dir, "fig2_aligned_samples")
    _draw_sample_figure([WHOLE_DAY_SAMPLE], inputs, True, out_dir, "fig3_all_day_alignment")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--pv",
        type=Path,
        nargs="+",
        help="published PV CSV(s) of the sample days, for fig2 and fig3"
    )
    parser.add_argument(
        "--pv-aligned",
        type=Path,
        nargs="+",
        help="the same PV aligned by align_pv.py, for fig2 and fig3"
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    segments = json.loads((args.params / "offsets_segments.json").read_text())["segments"]
    _make_timeline_figure(_read_windows(args.params / "offset_windows.csv"), segments, args.out)
    if args.pv and args.pv_aligned:
        _make_sample_figures(args.params, args.pv, args.pv_aligned, args.out)
    print("figures ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
