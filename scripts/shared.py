"""Pieces used by more than one script: time constants, the window and reliable-peak
definitions, readers, gap-aware interpolation and the segment line.

Sign convention: L > 0 means the image shows a change L seconds after the PV
record, so the PV value matching an image stamped t is PV(t - L).
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

SECONDS_PER_MINUTE = MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 24 * MINUTES_PER_HOUR
SECONDS_PER_DAY = MINUTES_PER_DAY * SECONDS_PER_MINUTE

# 2-h windows; a window's centre is WINDOW_CENTRE_MINUTES after its start
WINDOW_MINUTES = 120
WINDOW_CENTRE_MINUTES = WINDOW_MINUTES // 2

# A correlation threshold above which an alignment is considered reliable
RELIABLE_CORR = 0.40
# Largest gap (s) between two PV readings that interpolation fills
PV_MAX_GAP_S = 61


def _read_pv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Published PV CSV -> (times, kW), sorted; readings with a repeated timestamp are dropped."""
    table = pd.read_csv(path)
    times = timestamps_to_seconds(table.iloc[:, 0])
    power_kw = pd.to_numeric(table.iloc[:, 1], errors="coerce").to_numpy(float)
    repeated = pd.Series(times).duplicated(keep=False).to_numpy()
    valid = np.isfinite(power_kw) & ~repeated
    order = np.argsort(times[valid], kind="stable")
    return times[valid][order], power_kw[valid][order]


def _find_neighbours(times: np.ndarray, query_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    after = np.searchsorted(times, query_times)
    after = np.clip(after, 1, len(times) - 1)
    return after - 1, after


def _interpolate_linearly(
    query_times: np.ndarray,
    t_before: np.ndarray,
    t_after: np.ndarray,
    value_before: np.ndarray,
    value_after: np.ndarray,
) -> np.ndarray:
    weight = (query_times - t_before) / np.maximum(t_after - t_before, 1)
    result = value_before + weight * (value_after - value_before)
    on_before = query_times == t_before
    on_after = query_times == t_after
    result[on_before] = value_before[on_before]
    result[on_after] = value_after[on_after]
    return result


def _is_usable(
    query_times: np.ndarray,
    t_before: np.ndarray,
    t_after: np.ndarray,
    max_gap: float,
) -> np.ndarray:
    between = (t_before <= query_times) & (query_times <= t_after)
    on_a_reading = (query_times == t_before) | (query_times == t_after)
    return between & ((t_after - t_before <= max_gap) | on_a_reading)


def interpolate(
    query_times: np.ndarray,
    times: np.ndarray,
    values: np.ndarray,
    max_gap: float,
) -> np.ndarray:
    """Linear interpolation of (times, values) at query_times.

    NaN outside the data and between two readings more than max_gap seconds apart.
    """
    if len(times) < 2:
        return np.full(len(query_times), np.nan)
    before, after = _find_neighbours(times, query_times)
    t_before, t_after = times[before], times[after]
    result = _interpolate_linearly(query_times, t_before, t_after, values[before], values[after])
    result[~_is_usable(query_times, t_before, t_after, max_gap)] = np.nan
    return result


def date_to_days(date: str) -> int:
    """Days since 1970-01-01 of a 'YYYY-MM-DD' date."""
    return int(np.datetime64(date, "D").astype(np.int64))


def window_centre_days(date: str, start: str) -> float:
    """Centre of a scan window, in days since 1970: its start (HH:MM) + WINDOW_CENTRE_MINUTES."""
    hours, minutes = map(int, start.split(":"))
    centre_minutes = hours * MINUTES_PER_HOUR + minutes + WINDOW_CENTRE_MINUTES
    return date_to_days(date) + centre_minutes / MINUTES_PER_DAY


def segment_offset(segment: dict, days: float | np.ndarray) -> float | np.ndarray:
    """Offset (s) of a fitted segment line at `days` (days since 1970)."""
    return segment["offset_at_start_s"] + segment["drift_s_per_day"] * (days - date_to_days(segment["start"]))


def timestamps_to_seconds(timestamps: pd.Series) -> np.ndarray:
    return pd.to_datetime(timestamps, format="%Y-%m-%dT%H:%M:%S").to_numpy().astype("datetime64[s]").astype(np.int64)


def read_image_signal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """image_signal.csv -> (image times, saturated-pixel counts)."""
    image_signal = pd.read_csv(path)
    return timestamps_to_seconds(image_signal.timestamp), image_signal.sat_pixels.to_numpy(float)


def read_pv_files(paths: Iterable[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Several published PV CSVs merged into one sorted (times, kW) series."""
    parts = [_read_pv(path) for path in paths]
    times = np.concatenate([part_times for part_times, _ in parts])
    power_kw = np.concatenate([part_kw for _, part_kw in parts])
    order = np.argsort(times, kind="stable")
    return times[order], power_kw[order]


def interpolate_pv(query_times: np.ndarray, pv_times: np.ndarray, pv_kw: np.ndarray) -> np.ndarray:
    """PV at query_times; NaN across gaps of more than PV_MAX_GAP_S between readings."""
    return interpolate(query_times, pv_times, pv_kw, PV_MAX_GAP_S)
