"""
Step 5: paired bootstrap test for the feature-set comparisons.

In 02_train_models.py each model got its own bootstrap confidence interval.
Comparing two separate intervals is a weak test, because both models are
scored on the SAME test strikes: when the test sample happens to be easy,
both scores go up together. The right way is a paired bootstrap:

  1. resample the test rows with replacement
  2. compute PR-AUC of BOTH models on that same resample
  3. keep the difference (with species - without species)
  4. repeat 2000 times -> 95% interval of the difference

If the whole interval of the difference is above 0, the gain is real and not
just luck of the test sample. Needs the predictions saved by 02_train_models.py.

Run from the project root:
    python src/05_paired_bootstrap.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PRED = "results/predictions"
TAB = "results/tables"
N_BOOT = 2000
MODELS = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]
COMPARISONS = [
    ("species gain", "conditions_wildlife", "conditions_wildlife_species"),
    ("wildlife gain", "conditions", "conditions_wildlife"),
]


def load(fs, model):
    return pd.read_parquet(f"{PRED}/test_{fs}__{model}.parquet")


rng = np.random.default_rng(0)
rows = []
for name, fs_a, fs_b in COMPARISONS:
    for model in MODELS:
        a, b = load(fs_a, model), load(fs_b, model)
        y = a["y"].values
        if not a.index.is_unique or not a.index.equals(b.index) or not a["y"].equals(b["y"]):
            raise ValueError(f"Predictions for {model} must use the same test rows in the same order")
        pa, pb = a["prob"].values, b["prob"].values
        observed = average_precision_score(y, pb) - average_precision_score(y, pa)
        diffs = []
        n = len(y)
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            diffs.append(average_precision_score(y[idx], pb[idx]) - average_precision_score(y[idx], pa[idx]))
        diffs = np.array(diffs)
        rows.append({
            "comparison": name, "model": model,
            "pr_auc_without": average_precision_score(y, pa),
            "pr_auc_with": average_precision_score(y, pb),
            "gain": observed,
            "gain_ci_low": np.percentile(diffs, 2.5),
            "gain_ci_high": np.percentile(diffs, 97.5),
            "share_of_resamples_gain_le_0": (diffs <= 0).mean(),
        })
        print(f"{name:13s} {model:20s} gain={observed:+.4f} "
              f"95% CI [{rows[-1]['gain_ci_low']:+.4f}, {rows[-1]['gain_ci_high']:+.4f}] "
              f"resamples with gain<=0: {rows[-1]['share_of_resamples_gain_le_0']:.4f}")

out = pd.DataFrame(rows)
out.to_csv(f"{TAB}/paired_bootstrap_gains.csv", index=False)
print("\nSaved", f"{TAB}/paired_bootstrap_gains.csv")
