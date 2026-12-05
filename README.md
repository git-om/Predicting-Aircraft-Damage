# Predicting Aircraft Damage from Wildlife Strikes

Om Ashokkumar Patel | CS 584 Machine Learning | Fall 2026

I trained models to predict whether a reported wildlife strike damaged the aircraft. I compared three sets of inputs to see how much the reported size and counts help, and how much knowing the species adds after that. The full analysis is in the [project report](report.pdf).

## Data

I used the public Excel export from the FAA National Wildlife Strike Database. It contained 362,278 reports and 102 columns. The latest incident in that export was on December 1, 2026. A later export can give different counts and scores. [FAA National Wildlife Strike Database](https://wildlife.faa.gov/)

I kept the 234,217 reports with a recorded damage level. Of those, 22,388 (9.56%) recorded damage, including reports marked `M?`, where the extent of damage was undetermined. The results describe damage among reported strikes with a known outcome. [FAA field definitions](https://wildlife.faa.gov/assets/fieldlist.pdf)

## Run the project

The project was run with Python 3.13. Use Bash on macOS or Linux, or Git Bash on Windows. Open the folder containing `run_all.sh` in your terminal.

1. Create the data directory.

   ```bash
   mkdir -p data
   ```

2. Download the public Excel export, extract the workbook, and save it as `data/Public.xlsx`. [FAA database download page](https://wildlife.faa.gov/)

3. Create a virtual environment. If your terminal uses `python3`, use `python3 -m venv .venv` for this step.

   ```bash
   python -m venv .venv
   ```

   Activate it in Git Bash on Windows.

   ```bash
   source .venv/Scripts/activate
   ```

   Activate it in Bash on macOS or Linux.

   ```bash
   source .venv/bin/activate
   ```

4. Install the packages and start the project.

   ```bash
   python -m pip install -r requirements.txt
   bash run_all.sh
   ```

The script converts the workbook to `data/strikes.parquet` when that file is absent. It then prepares the data, trains and evaluates the models, and saves the analysis, side experiments, and paired bootstrap results. The full run took about 90 minutes, most of it spent training the models.

## Approach

I used a split by incident year so the models were fitted on older reports and evaluated on newer ones. I chose settings and decision thresholds on validation.

| Split | Incident years | Reports | Damage rate |
| --- | --- | ---: | ---: |
| Training | 1990 to 2020 | 162,173 | 11.10% |
| Validation | 2021 to 2022 | 18,703 | 7.32% |
| Test | 2023 to 2026 | 53,341 | 5.65% |

I compared logistic regression, a decision tree, random forest, and XGBoost. For each model I started with aircraft and flight conditions, then added wildlife size and counts, and finally added species. The baselines were a constant score and a lookup using the training damage rate for each animal size.

## Results

The table shows average precision on the test set, called PR-AUC in the report. The constant baseline scored **0.057** and the size-only lookup scored **0.218**.

| Model | Conditions only | Add size and counts | Add species |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.177 | 0.348 | 0.393 |
| Decision tree | 0.209 | 0.350 | 0.377 |
| Random forest | 0.235 | 0.379 | 0.411 |
| XGBoost | 0.253 | 0.386 | **0.420** |

XGBoost had the highest PR-AUC with all inputs. Adding species raised its score by **0.035**, with a paired 95% bootstrap interval of **0.027 to 0.043**. At the threshold selected on validation, its precision was **41.8%** and its recall was **48.8%** on test.

## Files and outputs

| File or folder | Contents |
| --- | --- |
| [`report.pdf`](report.pdf) | Project report, references, and appendix |
| [`src/`](src/) | Numbered pipeline scripts and shared preprocessing and scoring code |
| [`run_all.sh`](run_all.sh) and [`requirements.txt`](requirements.txt) | Run script and Python dependencies |
| [`results/tables/`](results/tables/) | Data summaries, model scores, tuning, side experiments, bootstrap, and error analysis |
| [`results/figures/`](results/figures/) | Data summaries, model comparisons, and diagnostic plots |
| [`results/predictions/`](results/predictions/) | Saved validation and test labels and scores |
| [`results/run_all_log.txt`](results/run_all_log.txt) | Record of the completed run. The `*_output.txt` files contain the output of each stage. |

For the numeric results, start with the [main model comparison](results/tables/main_results.csv) and the [paired bootstrap gains](results/tables/paired_bootstrap_gains.csv). The [feature importance plot](results/figures/feature_importance_xgb.png) shows how the full XGBoost model used its inputs. The fitted models are created under `models/` when the project runs.
