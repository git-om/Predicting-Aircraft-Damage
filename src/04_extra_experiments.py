"""
Step 4: extra experiments (things I tried besides the main comparison).

All use XGBoost with the best settings found in 02_train_models.py on the
full feature set, so the only thing that changes is the one idea being tested.

  A. add the "struck parts" columns           -> how much do post-flight inspection fields leak?
  B. only the missing-value pattern            -> how much signal is just "how complete is the report"?
  C. add YEAR as a feature                     -> does knowing the year help with the drift?
  D. train only on recent years (2010-2020)    -> is old data hurting because reporting changed?
  E. class weighting (scale_pos_weight)        -> does reweighting the rare class help?
  F. random split instead of time split        -> how optimistic would a random split be?
  G. refit on train+val before testing         -> does using the newest data help?
  H. different target: only substantial/destroyed damage

Run from the project root:
    python src/04_extra_experiments.py
"""
import ast

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from data_prep import (FEATURE_SETS, STRUCK_PARTS, get_xy, load_data, make_preprocessor,
                       split_by_year, RANDOM_STATE)
from metrics_utils import all_metrics, best_f1_threshold

TAB = "results/tables"
FS_FULL = "conditions+wildlife+species"

results = pd.read_csv(f"{TAB}/main_results.csv")
row = results[(results["feature_set"] == FS_FULL) & (results["model"] == "xgboost")].iloc[0]
BEST_PARAMS = ast.literal_eval(row["params"])
print("Using XGBoost params:", BEST_PARAMS)

df = load_data(verbose=False)
# second target for experiment H: only substantial (S) or destroyed (D) damage
df["SEVERE"] = df["DAMAGE_LEVEL"].isin(["S", "D"]).astype(int)
train, val, test = split_by_year(df)
CATS, NUMS = FEATURE_SETS[FS_FULL]
rows = []


def run_xgb(name, tr, va, te, cats, nums, target="DAMAGED", n_trees=None, **extra):
    """Fit preprocessing + XGBoost on tr, early stop on va, report on te."""
    X_tr, _ = get_xy(tr, cats, nums)
    X_va, _ = get_xy(va, cats, nums)
    X_te, _ = get_xy(te, cats, nums)
    y_tr, y_va, y_te = tr[target].values, va[target].values, te[target].values
    pre = make_preprocessor(cats, nums).fit(X_tr)
    A_tr, A_va, A_te = pre.transform(X_tr), pre.transform(X_va), pre.transform(X_te)
    params = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
                  tree_method="hist", n_jobs=-1, random_state=0, **BEST_PARAMS)
    params.update(extra)
    if n_trees is None:
        model = XGBClassifier(n_estimators=2000, early_stopping_rounds=50, **params)
        model.fit(A_tr, y_tr, eval_set=[(A_va, y_va)], verbose=False)
    else:
        model = XGBClassifier(n_estimators=n_trees, **params)
        model.fit(A_tr, y_tr)
    va_prob = model.predict_proba(A_va)[:, 1]
    te_prob = model.predict_proba(A_te)[:, 1]
    m = all_metrics(y_te, te_prob, best_f1_threshold(y_va, va_prob))
    out = {"experiment": name, "val_pr_auc": average_precision_score(y_va, va_prob),
           "test_pr_auc": m["pr_auc"], "test_roc_auc": m["roc_auc"], "test_f1": m["f1"],
           "test_precision": m["precision"], "test_recall": m["recall"],
           "test_base_rate": y_te.mean(), "mean_pred_test": te_prob.mean(),
           "n_trees": (model.best_iteration + 1) if n_trees is None else n_trees}
    rows.append(out)
    print(f"{name:55s} val={out['val_pr_auc']:.4f} test PR-AUC={out['test_pr_auc']:.4f} "
          f"ROC={out['test_roc_auc']:.4f} F1={out['test_f1']:.3f} trees={out['n_trees']}")
    return model, out


# reference: same as the main result
ref_model, ref = run_xgb("reference (main model)", train, val, test, CATS, NUMS)

# A. struck parts (inspection fields)
run_xgb("A. + struck/ingested parts (leaky)", train, val, test, CATS + STRUCK_PARTS, NUMS)

# B. missingness only: replace every feature by 1 if missing / 0 if present
def missing_only(frame):
    out = pd.DataFrame(index=frame.index)
    for c in CATS + NUMS:
        if c == "SPECIES":
            out["miss_SPECIES"] = (frame["SPECIES_KNOWN"] == "unknown").astype(int).astype(str)
        else:
            out["miss_" + c] = frame[c].isna().astype(int).astype(str)
    out["DAMAGED"] = frame["DAMAGED"]
    return out


miss_cols = ["miss_" + c for c in CATS + NUMS]
run_xgb("B. only which fields are missing", missing_only(train), missing_only(val), missing_only(test),
        miss_cols, [])

# C. year as a numeric feature
run_xgb("C. + YEAR as a feature", train, val, test, CATS, NUMS + ["YEAR"])

# D. train only on 2010-2020
recent = train[train["YEAR"] >= 2010]
run_xgb("D. train on 2010-2020 only", recent, val, test, CATS, NUMS)

# E. class weighting
spw = (train["DAMAGED"] == 0).sum() / (train["DAMAGED"] == 1).sum()
run_xgb(f"E. scale_pos_weight={spw:.1f} (balanced)", train, val, test, CATS, NUMS, scale_pos_weight=spw)

# E2. logistic regression with class_weight=balanced vs none (same C as main)
lr_row = results[(results["feature_set"] == FS_FULL) & (results["model"] == "logistic_regression")].iloc[0]
lr_C = ast.literal_eval(lr_row["params"])["C"]
X_tr, y_tr = get_xy(train, CATS, NUMS)
X_va, y_va = get_xy(val, CATS, NUMS)
X_te, y_te = get_xy(test, CATS, NUMS)
pre = make_preprocessor(CATS, NUMS, scale=True).fit(X_tr)
for cw in [None, "balanced"]:
    lr = LogisticRegression(C=lr_C, class_weight=cw, max_iter=3000).fit(pre.transform(X_tr), y_tr)
    va_p = lr.predict_proba(pre.transform(X_va))[:, 1]
    te_p = lr.predict_proba(pre.transform(X_te))[:, 1]
    m = all_metrics(y_te, te_p, best_f1_threshold(y_va, va_p))
    rows.append({"experiment": f"E2. logistic regression class_weight={cw}",
                 "val_pr_auc": average_precision_score(y_va, va_p), "test_pr_auc": m["pr_auc"],
                 "test_roc_auc": m["roc_auc"], "test_f1": m["f1"], "test_precision": m["precision"],
                 "test_recall": m["recall"], "test_base_rate": y_te.mean(), "mean_pred_test": te_p.mean(),
                 "n_trees": np.nan})
    print(f"E2. LR class_weight={cw}: test PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.3f} "
          f"threshold={m['threshold']:.3f} mean pred={te_p.mean():.3f}")

# F. random stratified split (2/3 train, 1/6 val, 1/6 test) on ALL years
r_train, r_rest = train_test_split(df, test_size=1 / 3, stratify=df["DAMAGED"], random_state=RANDOM_STATE)
r_val, r_test = train_test_split(r_rest, test_size=0.5, stratify=r_rest["DAMAGED"], random_state=RANDOM_STATE)
run_xgb("F. random split (all years mixed)", r_train, r_val, r_test, CATS, NUMS)

# G. refit on train+val with the number of trees found by early stopping
#    (threshold still comes from the validation predictions of this model, so
#    F1 here is a bit optimistic; PR-AUC does not use a threshold)
run_xgb("G. refit on train+val (1990-2022)", pd.concat([train, val]), val, test, CATS, NUMS,
        n_trees=ref["n_trees"])

# H. severe damage only (substantial or destroyed)
print(f"severe damage rate: train={train['SEVERE'].mean():.4f} test={test['SEVERE'].mean():.4f}")
run_xgb("H. target = substantial/destroyed only", train, val, test, CATS, NUMS, target="SEVERE")

out = pd.DataFrame(rows)
out.to_csv(f"{TAB}/extra_experiments.csv", index=False)
pd.set_option("display.width", 200)
print("\nEXTRA EXPERIMENTS")
print(out.round(4).to_string(index=False))
