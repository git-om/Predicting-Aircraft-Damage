# Predicting Aircraft Damage from Wildlife Strikes

Om Ashokkumar Patel 
CS 584 Machine Learning

## Review the results

The main model comparison is in [main_results.csv](results/tables/main_results.csv). The change from adding species is in [paired_bootstrap_gains.csv](results/tables/paired_bootstrap_gains.csv). The other tables and figures contain the split, tuning results, side experiments, model explanations, and individual errors used in the report. The [run log](results/run_all_log.txt) records the completed rerun.

## Rerun the project

Create a `data` directory in this folder. Download the public Excel export and save the workbook as `data/Public.xlsx`. The export used for the submitted results had 362,278 rows and 102 columns, with a last incident date of December 1, 2026. A later export can give different counts and scores. [FAA National Wildlife Strike Database](https://wildlife.faa.gov/)

Run these commands from this folder with Python 3 and Bash. On Windows, use Git Bash.

```bash
python -m pip install -r requirements.txt
bash run_all.sh
```

The scripts create the Parquet data, train the models, save the predictions, and regenerate the analysis and bootstrap results.
