"""
Step 2: train and compare the models.

For each feature set (conditions / +wildlife / +species) and each model:
  1. fit on TRAIN (1990-2020) with every setting in a small grid
  2. pick the setting with the best PR-AUC on VALIDATION (2021-2022)
  3. pick the decision threshold that maximizes F1 on VALIDATION
  4. only then score the TEST set (2023-2026) once

Random forest and XGBoost are random (bootstrap rows / column sampling), so the
chosen setting is re-trained with 5 different seeds to see how much the test
score moves. I also bootstrap the test set to get a confidence interval.

Run from the project root (takes ~15-25 min on a laptop):
    python src/02_train_models.py
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from data_prep import FEATURE_SETS, get_xy, load_data, make_preprocessor, split_by_year
from metrics_utils import all_metrics, best_f1_threshold, bootstrap_ci

TAB = "results/tables"
PRED = "results/predictions"
MODELS = "models"
for d in [TAB, PRED, MODELS]:
    os.makedirs(d, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]

# ----------------------------------------------------------------- the grids
# kept small on purpose: each fit on 160k rows takes a while, and I care more
# about comparing feature sets than squeezing out the last 0.001
GRIDS = {
    "logistic_regression": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
    "decision_tree": [{"max_depth": d, "min_samples_leaf": leaf}
                      for d in [4, 8, 12, None] for leaf in [20, 100]],
    "random_forest": [{"min_samples_leaf": leaf, "max_features": mf}
                      for leaf in [3, 10] for mf in ["sqrt", 0.2]],
    "xgboost": [{"max_depth": d, "min_child_weight": mcw}
                for d in [4, 6, 8] for mcw in [1, 10]],
}


def make_model(name, params, seed):
    if name == "logistic_regression":
        return LogisticRegression(C=params["C"], max_iter=3000, solver="lbfgs")
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, **params)
    if name == "xgboost":
        # early stopping on the validation set picks the number of trees
        return XGBClassifier(n_estimators=2000, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="aucpr",
                             early_stopping_rounds=50, tree_method="hist",
                             n_jobs=-1, random_state=seed, **params)
    raise ValueError(name)


def fit_model(name, model, X_tr, y_tr, X_va, y_va):
    if name == "xgboost":
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        model.fit(X_tr, y_tr)
    return model


def main():
    start_all = time.time()
    df = load_data(verbose=False)
    train, val, test = split_by_year(df)
    print(f"train={len(train):,} val={len(val):,} test={len(test):,}")

    tuning_rows = []
    result_rows = []
    seed_rows = []

    # ------------------------------------------------------------ baselines
    y_tr, y_va, y_te = train["DAMAGED"].values, val["DAMAGED"].values, test["DAMAGED"].values

    # (a) majority class: always "no damage". Score = constant training rate.
    p_tr = y_tr.mean()
    va_prob = np.full(len(val), p_tr)
    te_prob = np.full(len(test), p_tr)
    m = all_metrics(y_te, te_prob, threshold=0.5)  # predicts 0 for everyone
    m.update({"feature_set": "none", "model": "majority_baseline", "params": "-",
              "val_pr_auc": average_precision_score(y_va, va_prob)})
    result_rows.append(m)
    pd.DataFrame({"y": y_te, "prob": te_prob}).to_parquet(f"{PRED}/test_none__majority_baseline.parquet")

    # (b) bird-size lookup: P(damage | size) from training data. This is the
    #     simple "rule of thumb" a safety person might use.
    size_rate = train.groupby(train["SIZE"].fillna("missing"))["DAMAGED"].mean()
    va_prob = val["SIZE"].fillna("missing").map(size_rate).fillna(p_tr).values
    te_prob = test["SIZE"].fillna("missing").map(size_rate).fillna(p_tr).values
    thr = best_f1_threshold(y_va, va_prob)
    m = all_metrics(y_te, te_prob, thr)
    m.update({"feature_set": "size only", "model": "size_lookup_baseline", "params": "-",
              "val_pr_auc": average_precision_score(y_va, va_prob)})
    lo, hi = bootstrap_ci(y_te, te_prob, average_precision_score)
    m.update({"pr_auc_ci_low": lo, "pr_auc_ci_high": hi})
    result_rows.append(m)
    pd.DataFrame({"y": y_va, "prob": va_prob}).to_parquet(f"{PRED}/val_size_only__size_lookup_baseline.parquet")
    pd.DataFrame({"y": y_te, "prob": te_prob}).to_parquet(f"{PRED}/test_size_only__size_lookup_baseline.parquet")
    print("baselines done")

    # ------------------------------------------------------------- models
    for fs_name, (cats, nums) in FEATURE_SETS.items():
        X_tr_raw, y_tr = get_xy(train, cats, nums)
        X_va_raw, y_va = get_xy(val, cats, nums)
        X_te_raw, y_te = get_xy(test, cats, nums)

        # fit the preprocessing on TRAIN only (one-hot categories, medians, scaler)
        pre_scaled = make_preprocessor(cats, nums, scale=True).fit(X_tr_raw)
        pre_plain = make_preprocessor(cats, nums, scale=False).fit(X_tr_raw)
        mats = {}
        for key, pre in [("scaled", pre_scaled), ("plain", pre_plain)]:
            mats[key] = (pre.transform(X_tr_raw), pre.transform(X_va_raw), pre.transform(X_te_raw))
        print(f"\n=== feature set: {fs_name}  ({mats['plain'][0].shape[1]} encoded columns)")

        for model_name, grid in GRIDS.items():
            key = "scaled" if model_name == "logistic_regression" else "plain"
            pre = pre_scaled if key == "scaled" else pre_plain
            X_tr, X_va, X_te = mats[key]

            # ---- tuning on validation (seed 0)
            best = None
            for params in grid:
                t0 = time.time()
                model = fit_model(model_name, make_model(model_name, params, 0), X_tr, y_tr, X_va, y_va)
                va_prob = model.predict_proba(X_va)[:, 1]
                score = average_precision_score(y_va, va_prob)
                extra = ""
                if model_name == "xgboost":
                    extra = f" trees={model.best_iteration + 1}"
                elif model_name == "decision_tree":
                    extra = f" leaves={model.get_n_leaves()}"
                tr_score = average_precision_score(y_tr, model.predict_proba(X_tr)[:, 1])
                tuning_rows.append({"feature_set": fs_name, "model": model_name,
                                    "params": str(params) + extra, "train_pr_auc": tr_score,
                                    "val_pr_auc": score, "seconds": time.time() - t0})
                print(f"  {model_name:20s} {str(params):45s}{extra:12s} "
                      f"train PR-AUC={tr_score:.4f} val PR-AUC={score:.4f} ({time.time() - t0:.0f}s)")
                if best is None or score > best[0]:
                    best = (score, params, model, va_prob)

            best_score, best_params, best_model, va_prob = best
            thr = best_f1_threshold(y_va, va_prob)

            # ---- final test evaluation for the chosen setting
            te_prob = best_model.predict_proba(X_te)[:, 1]
            m = all_metrics(y_te, te_prob, thr)
            lo, hi = bootstrap_ci(y_te, te_prob, average_precision_score)
            m.update({"feature_set": fs_name, "model": model_name, "params": str(best_params),
                      "val_pr_auc": best_score, "pr_auc_ci_low": lo, "pr_auc_ci_high": hi})

            # ---- repeat with other seeds (only matters for random models)
            seed_scores = [m["pr_auc"]]
            seed_rows.append({"feature_set": fs_name, "model": model_name, "seed": 0,
                              "test_pr_auc": m["pr_auc"], "test_f1": m["f1"]})
            if model_name in ("random_forest", "xgboost"):
                for seed in SEEDS[1:]:
                    mdl = fit_model(model_name, make_model(model_name, best_params, seed),
                                    X_tr, y_tr, X_va, y_va)
                    s_va = mdl.predict_proba(X_va)[:, 1]
                    s_te = mdl.predict_proba(X_te)[:, 1]
                    s_m = all_metrics(y_te, s_te, best_f1_threshold(y_va, s_va))
                    seed_scores.append(s_m["pr_auc"])
                    seed_rows.append({"feature_set": fs_name, "model": model_name, "seed": seed,
                                      "test_pr_auc": s_m["pr_auc"], "test_f1": s_m["f1"]})
            m["pr_auc_seed_mean"] = float(np.mean(seed_scores))
            m["pr_auc_seed_std"] = float(np.std(seed_scores))
            result_rows.append(m)
            print(f"  -> best {model_name} {best_params}: val PR-AUC={best_score:.4f} "
                  f"test PR-AUC={m['pr_auc']:.4f} [{lo:.4f},{hi:.4f}] "
                  f"seed std={m['pr_auc_seed_std']:.4f} F1={m['f1']:.3f}")

            # ---- save predictions and the fitted model (seed 0) for the analysis script
            tag = f"{fs_name}__{model_name}".replace("+", "_")
            pd.DataFrame({"y": y_va, "prob": va_prob}).to_parquet(f"{PRED}/val_{tag}.parquet")
            pd.DataFrame({"y": y_te, "prob": te_prob}, index=test.index).to_parquet(f"{PRED}/test_{tag}.parquet")
            joblib.dump({"preprocessor": pre, "model": best_model, "threshold": thr,
                         "cat_cols": cats, "num_cols": nums, "params": best_params},
                        f"{MODELS}/{tag}.joblib")

    # ---------------------------------------------------------------- save
    cols = ["feature_set", "model", "params", "val_pr_auc", "pr_auc", "pr_auc_ci_low",
            "pr_auc_ci_high", "pr_auc_seed_mean", "pr_auc_seed_std", "roc_auc", "f1",
            "precision", "recall", "balanced_acc", "accuracy", "mcc", "threshold",
            "tp", "fp", "fn", "tn"]
    results = pd.DataFrame(result_rows)[cols]
    results.to_csv(f"{TAB}/main_results.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(f"{TAB}/tuning_log.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(f"{TAB}/seed_runs.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nMAIN RESULTS (test set 2023-2026)")
    print(results[["feature_set", "model", "val_pr_auc", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high",
                   "pr_auc_seed_std", "roc_auc", "f1", "precision", "recall", "balanced_acc"]]
          .round(4).to_string(index=False))
    print(f"\nTotal time: {(time.time() - start_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
