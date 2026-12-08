# SKIPP'D: timing mismatch between the PV record and the sky-camera record

SKIPP'D ([Nie et al., 2023](#data-source)) is a valuable open dataset of sky
images and PV power for short-term solar forecasting. While working with its raw
release, we noticed that the sky images are not always on the same time base
as the measured PV: a cloud passing in front of the sun is stamped **earlier in
the PV record than in the sky images**, which suggests a timing issue. The gap
seemingly grows linearly, by about **2.4-2.8 s per day** through 2017 and 2018,
reaches up to **~8.5 min** at its peak, and resets after each long recording gap.
One possible explanation is a drift between the clocks of the camera and the PV
logger. As we have no direct information about the hardware of the recording
setup, we cannot confirm this, and other causes remain possible.

We share our findings with full respect for the authors' work and with the
intention of helping users of the dataset.

This repository gives:
- the evidence, computed only from the published files;
- a per-day **offset table** that puts the PV record onto the camera time base;
- scripts to apply the table and to reproduce every result.

It contains no SKIPP'D files; you can download them from the [links below](#data-source).

## Method

1. **Image signal estimation.** For each image, count the saturated pixels (all
   channels >= 245) after resizing to 256 x 256. The count drops when a cloud
   covers the sun and rises when the sun reappears (508,807 images, 627 days).
2. **Offset per window.** Both series are interpolated onto a common grid of
   whole minutes, never across gaps. The correlation needs both values at the
   same instants, but most images are not taken exactly on the minute, and PV
   shifted by L falls between its 1-min readings. In each 2-h window (stepped by
   1 h), the 1-min *changes* of the image signal are correlated with the 1-min
   changes of PV shifted by L, for L = -900 ... +900 s in 10 s steps. The L with
   the highest correlation is the window's estimated offset. Changes rather than
   levels are used because slow trends (the sun's daily arc, sunny vs. cloudy
   hours) correlate well at any shift of a few minutes and would inflate the
   correlation at every candidate offset. The offset spans only a few minutes, so it shows
   only in fast events, such as cloud edges crossing the sun, and the 1-min
   changes keep exactly those.
3. **Selection.** A window is scanned only on days with at least 200 images, and only if:
   - **its data are nearly complete:** at least 80 of its 120 minutes have both an
     image change and a PV change, i.e. no gap in either record;
   - **the sky is variable enough:** the 1-min PV changes have a standard deviation of at
     least 0.5 kW. Under a clear or overcast sky, PV changes smoothly and there
     are no events to align.

   The image signal is only a rough and noisy proxy for PV, so a window's offset
   is considered **reliable** only if its correlation peak exceeds r = 0.40.
   Weaker peaks are treated as noise and are not used.
4. **Fit.** The days are split into segments at the long recording gaps, where
   the offset seemingly resets. Within each segment, a line (Siegel repeated
   medians, `scipy.stats.siegelslopes`) is fitted to the reliable windows. The
   table's daily value is that line at noon. A segment with fewer than 10
   reliable windows gets no estimate; one with fewer than 3 days, or spanning less
   than 7 days, gets a constant.

**Sign convention.** L > 0 means the image shows a change L seconds after the PV
record. L is the measured offset between the two records.

**May-December 2019.** From May 2019 the offset no longer drifts and stays at
about +30 s, so the timing issue seems to have been resolved by then, and this
period is most likely not affected by it. The remaining +30 s constant shift may come from
something other than the clocks, for example the different positions of the
camera and the solar panels. The table keeps the +30 s; to leave this period as
published, run `align_pv.py` with `--skip-segment 2019-05-01..2019-12-31`.

## Evidence

![offset per 2-h window](evidence/fig1_offset_timeline.png)

*Fig. 1. Estimated offset L per 2-h window. Blue: strong alignment fit
(correlation peak r > 0.40); grey: weak (r <= 0.40). Orange: fitted linear clock
divergence per segment, i.e. the offset table.*

**Alignment estimation result table:**
| Segment | Drift (s/day) | Offset at first -> last reliable day | Reliable windows / days | Median distance from line (s) |
|---|---|---|---|---|
| 2017-03-01..04-30 | - | no reliable window | 0 / 0 | - |
| 2017-05-01..12-14 | +2.84 | +7 -> +505 s | 196 / 63 | 15 |
| 2017-12-15..2018-04-30 | +2.45 | +104 -> +285 s | 135 / 33 | 9 |
| 2018-05-01..12-31 | +2.59 | +11 -> +475 s | 239 / 66 | 15 |
| 2019-01-01..04-30 | +5.02 | ~15 -> ~70 s (8 days only) | 53 / 8 | 19 |
| 2019-05-01..12-31 | +0.00 | +30 s, flat | 155 / 60 | 10 |

![published vs aligned](evidence/fig2_aligned_samples.png)

*Fig. 2. Left: PV as published (orange) against the image signal (black); the
arrow is L. Right: PV aligned with the table (blue). PV is shown in kW as
published; the image signal is min-max rescaled onto the PV range of each
window, so only timing is comparable. 2019-02-03 (L = +55 s) is the low-offset case.*

![all-day alignment](evidence/fig3_all_day_alignment.png)

*Fig. 3. A whole day (2018-10-27). Over a whole day the image signal is often
flat or affected by glare, so the shift is less visible at this scale.*

## The offset table

`params/offsets_daily.csv` has one row per day with images (627 days,
2017-03-09 to 2019-12-31):

| Column | Meaning |
|---|---|
| `date` | local date |
| `L_seconds` | offset (s); empty = no estimate (4 days, March 2017) |
| `segment`, `fit` | drift segment and its fit: `linear` (all 623 days with an offset) or `none` (no reliable window in the segment; 4 days). For sparse segments the script would write `constant` or `insufficient`; neither occurs in this table |
| `n_reliable_windows_this_day`, `day_median_offset_s` | that day's own reliable windows and their median |

The line parameters of each segment are in `params/offsets_segments.json`.

`scripts/align_pv.py` writes an aligned copy of a published PV CSV in the same
format:
- days with an empty offset come out empty;
- days absent from the table are kept (`--missing keep`) or emptied (`--missing blank`);
- days of a segment given with `--skip-segment` are kept as published;
- repeated timestamps (the autumn DST hour) are left unchanged.

### Quick start

Download `2017_pv_raw.csv`, `2018_pv_raw.csv` and `2019_pv_raw.csv` into one
folder, then run from this folder:

```bash
pip install -r requirements.txt
sh scripts/quickstart.sh <folder with the PV CSVs>
```

The script applies `params/offsets_daily.csv` to each year's PV with
`align_pv.py` and writes `results/<YYYY>_pv_aligned.csv`. It needs no sky images
and re-estimates nothing. `results/` holds data derived from SKIPP'D.
To recompute the table and the figures, see
[Files and full rebuild](#files-and-full-rebuild).

## Files and full rebuild

| Path | What |
|---|---|
| `params/` | offset table: `offsets_daily.csv`, `offsets_segments.json` |
| `evidence/` | figures |
| `scripts/align_pv.py` | apply the table to a PV CSV |
| `scripts/image_signal.py`, `scan_windows.py`, `fit_offset_table.py` | recompute the table from the release |
| `scripts/make_figures.py` | redraw the figures (needs the full rebuild) |
| `scripts/quickstart.sh` | align the 2017-2019 PV into `results/` |
| `scripts/shared.py` | shared implementation |
| `requirements.txt` | Python packages |
| `LICENSE` | CC BY 4.0 license text |

The full rebuild needs the complete release, sky images included. It first
writes the image signal and the window scans into `params/`, then the table,
then the figures:

```bash
python scripts/image_signal.py --dataset-dir <extracted dataset dir> --out params/image_signal.csv --jobs 16
python scripts/scan_windows.py --image-signal params/image_signal.csv \
    --pv <extracted dataset dir>/2017_pv_raw.csv <extracted dataset dir>/2018_pv_raw.csv <extracted dataset dir>/2019_pv_raw.csv \
    --out params/offset_windows.csv
python scripts/fit_offset_table.py --windows params/offset_windows.csv \
    --image-signal params/image_signal.csv --out-dir params
sh scripts/quickstart.sh <extracted dataset dir>
python scripts/make_figures.py --params params --out evidence \
    --pv <extracted dataset dir>/2017_pv_raw.csv <extracted dataset dir>/2018_pv_raw.csv <extracted dataset dir>/2019_pv_raw.csv \
    --pv-aligned results/2017_pv_aligned.csv results/2018_pv_aligned.csv results/2019_pv_aligned.csv
```

## Data source

> Y. Nie, X. Li, A. Scott, Y. Sun, V. Venugopal, A. Brandt.
> *SKIPP'D: A SKy Images and Photovoltaic Power Generation Dataset for short-term solar forecasting.*
> Solar Energy 255 (2023) 171-179. https://doi.org/10.1016/j.solener.2023.03.043

Raw release (Stanford Digital Repository): [2017](https://purl.stanford.edu/sm043zf7254),
[2018](https://purl.stanford.edu/fb002mq9407), [2019](https://purl.stanford.edu/jj716hx9049).
