#!/bin/sh
# Align the published PV of 2017-2019 with the offset table (params/offsets_daily.csv).
# Download 2017_pv_raw.csv, 2018_pv_raw.csv and 2019_pv_raw.csv from the SKIPP'D release
# into one folder, then run from the package root:
#   sh scripts/quickstart.sh <folder with the PV CSVs>   (PYTHON=python3 by default)
# Writes results/<YYYY>_pv_aligned.csv.
set -e
PV_DIR=${1:?usage: sh scripts/quickstart.sh <folder with 2017_pv_raw.csv, 2018_pv_raw.csv, 2019_pv_raw.csv>}
PY=${PYTHON:-python3}
mkdir -p results
for YEAR in 2017 2018 2019; do
    $PY scripts/align_pv.py --pv "$PV_DIR/${YEAR}_pv_raw.csv" \
        --table params/offsets_daily.csv --out "results/${YEAR}_pv_aligned.csv"
done
