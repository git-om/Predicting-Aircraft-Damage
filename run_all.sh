#!/bin/bash
# Runs the whole project from start to end. Run from the project root.
# The data file data/Public.xlsx must be downloaded from https://wildlife.faa.gov/ first.
set -e
export PYTHONUNBUFFERED=1
if [ ! -f data/strikes.parquet ]; then
    python src/00_convert_data.py
fi
python src/01_eda.py               > results/eda_output.txt
python src/02_train_models.py      > results/train_output.txt
python src/03_analysis.py          > results/analysis_output.txt
python src/04_extra_experiments.py > results/extra_output.txt
python src/05_paired_bootstrap.py  > results/paired_bootstrap_output.txt
echo "all steps finished"
