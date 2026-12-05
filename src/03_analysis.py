"""
Step 3: analysis of the trained models (needs 02_train_models.py first).

  - main results figure (PR-AUC with CIs) + PR curves + confusion matrix
  - feature importance: permutation importance (model-agnostic),
    SHAP values from XGBoost (pred_contribs), logistic regression coefficients
  - the worst individual errors with what pushed each prediction
  - performance by group (aircraft mass, operator, wildlife size, species known, year...)
  - calibration (predicted vs real damage rate)
  - where does species information help? (with vs without species, per group)

Run from the project root:
    python src/03_analysis.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline

from data_prep import get_xy, load_data, split_by_year
from metrics_utils import all_metrics

FIG = "results/figures"
TAB = "results/tables"
PRED = "results/predictions"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)

FS_FULL = "conditions+wildlife+species"
FS_NOSP = "conditions+wildlife"
FS_COND = "conditions"
NICE_FS = {FS_COND: "conditions only", FS_NOSP: "+ wildlife size/count", FS_FULL: "+ species"}
NICE_MODEL = {"logistic_regression": "Logistic regr.", "decision_tree": "Decision tree",
              "random_forest": "Random forest", "xgboost": "XGBoost",
              "majority_baseline": "Majority class", "size_lookup_baseline": "Size lookup"}


def tag(fs, model):
    return f"{fs}__{model}".replace("+", "_").replace(" ", "_")


def load_model(fs, model):
    return joblib.load(f"models/{tag(fs, model)}.joblib")


def raw_feature_of(encoded_name, raw_cols):
    """Map an encoded column name (e.g. 'cat__SIZE_Large') back to its raw feature."""
    name = encoded_name.split("__", 1)[1]
    name = name.replace("missingindicator_", "")
    for c in sorted(raw_cols, key=len, reverse=True):
        if name == c or name.startswith(c + "_"):
            return c
    return name


df = load_data(verbose=False)
train, val, test = split_by_year(df)
results = pd.read_csv(f"{TAB}/main_results.csv")
base_rate = test["DAMAGED"].mean()

# ===================================================================
# 1. main results figure
# ===================================================================
fig, ax = plt.subplots(figsize=(9, 4.5))
models = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]
width = 0.25
for i, fs in enumerate([FS_COND, FS_NOSP, FS_FULL]):
    sub = results[results["feature_set"] == fs].set_index("model").loc[models]
    x = np.arange(len(models)) + (i - 1) * width
    err = [sub["pr_auc"] - sub["pr_auc_ci_low"], sub["pr_auc_ci_high"] - sub["pr_auc"]]
    ax.bar(x, sub["pr_auc"], width, yerr=err, capsize=3, label=NICE_FS[fs])
size_row = results[results["model"] == "size_lookup_baseline"].iloc[0]
ax.axhline(size_row["pr_auc"], color="k", ls="--", lw=1, label=f"size-lookup baseline ({size_row['pr_auc']:.3f})")
ax.axhline(base_rate, color="gray", ls=":", lw=1.5, label=f"majority/random baseline ({base_rate:.3f})")
ax.set_xticks(np.arange(len(models)))
ax.set_xticklabels([NICE_MODEL[m] for m in models])
ax.set_ylabel("PR-AUC on test (2023-2026)")
ax.set_title("Test PR-AUC by model and feature set (error bars = 95% bootstrap CI)")
ax.legend(fontsize=8, loc="upper left", ncol=2)
ax.set_ylim(0, 0.6)
fig.tight_layout()
fig.savefig(f"{FIG}/main_results_pr_auc.png", dpi=150)
plt.close(fig)

# PR curves for the best of each family on the full feature set
fig, ax = plt.subplots(figsize=(6, 5))
curves = [("none", "majority_baseline"), ("size only", "size_lookup_baseline")] + \
         [(FS_FULL, m) for m in models] + [(FS_COND, "xgboost")]
for fs, m in curves:
    p = pd.read_parquet(f"{PRED}/test_{tag(fs, m)}.parquet")
    prec, rec, _ = precision_recall_curve(p["y"], p["prob"])
    lab = NICE_MODEL[m] + ("" if fs in (FS_FULL, "none", "size only") else f" ({NICE_FS[fs]})")
    ax.step(rec, prec, where="post", label=f"{lab}  AP={average_precision_score(p['y'], p['prob']):.3f}")
ax.set_xlabel("recall")
ax.set_ylabel("precision")
ax.set_title("Precision-recall curves on test")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG}/pr_curves_test.png", dpi=150)
plt.close(fig)

# ===================================================================
# 2. best model: confusion matrix
# ===================================================================
best = load_model(FS_FULL, "xgboost")
X_te, y_te = get_xy(test, best["cat_cols"], best["num_cols"])
X_te_enc = best["preprocessor"].transform(X_te)
prob_te = best["model"].predict_proba(X_te_enc)[:, 1]
pred_te = (prob_te >= best["threshold"]).astype(int)
print(f"Best model: XGBoost on {FS_FULL}, threshold from validation = {best['threshold']:.3f}")
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y_te, pred_te, display_labels=["no damage", "damage"],
                                        ax=ax, colorbar=False, values_format=",d")
ax.set_title("XGBoost (all features), test set")
fig.tight_layout()
fig.savefig(f"{FIG}/confusion_matrix_xgb_full.png", dpi=150)
plt.close(fig)

# ===================================================================
# 3. feature importance
# ===================================================================
raw_cols = best["cat_cols"] + best["num_cols"]

# (a) permutation importance on raw columns: shuffle one column at a time in the
#     test set and measure how much PR-AUC drops. Works for any model.
pipe = Pipeline([("pre", best["preprocessor"]), ("model", best["model"])])
rng = np.random.default_rng(0)
sample_idx = rng.choice(len(X_te), size=min(25000, len(X_te)), replace=False)
perm = permutation_importance(pipe, X_te.iloc[sample_idx], y_te[sample_idx],
                              scoring="average_precision", n_repeats=5, random_state=0, n_jobs=1)
perm_df = pd.DataFrame({"feature": raw_cols, "pr_auc_drop_mean": perm.importances_mean,
                        "pr_auc_drop_std": perm.importances_std}).sort_values("pr_auc_drop_mean", ascending=False)
perm_df.to_csv(f"{TAB}/permutation_importance_xgb_full.csv", index=False)
print("\nPermutation importance (drop in test PR-AUC when the column is shuffled)")
print(perm_df.round(4).to_string(index=False))

# same for the logistic regression, to see if the two models agree
lr = load_model(FS_FULL, "logistic_regression")
X_te_lr, _ = get_xy(test, lr["cat_cols"], lr["num_cols"])
pipe_lr = Pipeline([("pre", lr["preprocessor"]), ("model", lr["model"])])
perm_lr = permutation_importance(pipe_lr, X_te_lr.iloc[sample_idx], y_te[sample_idx],
                                 scoring="average_precision", n_repeats=5, random_state=0, n_jobs=1)
perm_lr_df = pd.DataFrame({"feature": raw_cols, "pr_auc_drop_mean": perm_lr.importances_mean,
                           "pr_auc_drop_std": perm_lr.importances_std}).sort_values("pr_auc_drop_mean", ascending=False)
perm_lr_df.to_csv(f"{TAB}/permutation_importance_lr_full.csv", index=False)

# (b) SHAP values. XGBoost can compute exact TreeSHAP contributions itself
#     (pred_contribs=True). Each prediction (in log-odds) = bias + sum of contributions.
enc_names = best["preprocessor"].get_feature_names_out()
booster = best["model"].get_booster()
dm = xgb.DMatrix(X_te_enc, feature_names=[f"f{i}" for i in range(X_te_enc.shape[1])])
booster.feature_names = [f"f{i}" for i in range(X_te_enc.shape[1])]
contribs = booster.predict(dm, pred_contribs=True, iteration_range=(0, best["model"].best_iteration + 1))
shap_enc = contribs[:, :-1]
shap_bias = contribs[:, -1]
groups = np.array([raw_feature_of(n, raw_cols) for n in enc_names])
shap_raw = pd.DataFrame({c: shap_enc[:, groups == c].sum(axis=1) for c in raw_cols}, index=test.index)
shap_imp = shap_raw.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_frame()
shap_imp.to_csv(f"{TAB}/shap_importance_xgb_full.csv")
print("\nMean |SHAP| per raw feature (log-odds units)")
print(shap_imp.round(4).to_string())

# which individual encoded columns (category values) push most, on average when present
enc_df = pd.DataFrame({"encoded": enc_names, "feature": groups})
present_mean = []
X_dense_present = X_te_enc.toarray() if hasattr(X_te_enc, "toarray") else X_te_enc
for j, n in enumerate(enc_names):
    if n.startswith("cat__"):
        mask = X_dense_present[:, j] > 0
        present_mean.append(shap_enc[mask, j].mean() if mask.sum() >= 30 else np.nan)
    else:
        present_mean.append(np.nan)
enc_df["mean_shap_when_present"] = present_mean
enc_df["n_test_rows"] = (X_dense_present > 0).sum(axis=0)
top_vals = enc_df.dropna().sort_values("mean_shap_when_present")
top_vals.to_csv(f"{TAB}/shap_by_category_value.csv", index=False)
print("\nCategory values that push most toward DAMAGE (mean SHAP when present, >=30 test rows)")
print(top_vals.tail(15).round(3).to_string(index=False))
print("\nCategory values that push most toward NO damage")
print(top_vals.head(10).round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
p = perm_df.sort_values("pr_auc_drop_mean")
axes[0].barh(p["feature"], p["pr_auc_drop_mean"], xerr=p["pr_auc_drop_std"], color="steelblue")
axes[0].set_xlabel("drop in PR-AUC when shuffled")
axes[0].set_title("Permutation importance (XGBoost, test)")
s = shap_imp.sort_values("mean_abs_shap")
axes[1].barh(s.index, s["mean_abs_shap"], color="darkorange")
axes[1].set_xlabel("mean |SHAP| (log-odds)")
axes[1].set_title("SHAP importance (XGBoost, test)")
fig.tight_layout()
fig.savefig(f"{FIG}/feature_importance_xgb.png", dpi=150)
plt.close(fig)

# (c) logistic regression coefficients (numeric features are standardized,
#     one-hot columns are 0/1, so coefficient = change in log-odds)
coef = pd.DataFrame({"encoded": lr["preprocessor"].get_feature_names_out(),
                     "coef": lr["model"].coef_[0]})
coef["odds_ratio"] = np.exp(coef["coef"])
coef = coef.sort_values("coef")
coef.to_csv(f"{TAB}/logreg_coefficients_full.csv", index=False)
print("\nLogistic regression: most positive coefficients")
print(coef.tail(15).round(3).to_string(index=False))
print("Most negative coefficients")
print(coef.head(10).round(3).to_string(index=False))

# ===================================================================
# 4. individual errors
# ===================================================================
show_cols = ["YEAR", "SPECIES", "SIZE", "NUM_STRUCK", "AC_MASS", "TYPE_ENG", "OPERATOR_TYPE",
             "PHASE_OF_FLIGHT", "HEIGHT", "SPEED", "DAMAGE_LEVEL"]
err = test[show_cols + ["REMARKS"]].copy()
err["prob"] = prob_te
err["y"] = y_te


def top_contribs(idx, k=4):
    row = shap_raw.loc[idx].sort_values()
    neg = ", ".join(f"{c} {v:+.2f}" for c, v in row.head(k).items() if v < 0)
    pos = ", ".join(f"{c} {v:+.2f}" for c, v in row.tail(k)[::-1].items() if v > 0)
    return pos, neg


fn = err[(y_te == 1) & (pred_te == 0)].sort_values("prob").head(8).copy()
fp = err[(y_te == 0) & (pred_te == 1)].sort_values("prob", ascending=False).head(8).copy()
for frame in (fn, fp):
    pc = [top_contribs(i) for i in frame.index]
    frame["pushed_toward_damage"] = [a for a, _ in pc]
    frame["pushed_toward_no_damage"] = [b for _, b in pc]
    frame["REMARKS"] = frame["REMARKS"].fillna("").str.slice(0, 160)
fn.to_csv(f"{TAB}/worst_false_negatives.csv")
fp.to_csv(f"{TAB}/worst_false_positives.csv")
print(f"\nBias (average log-odds) = {shap_bias[0]:.3f}")
print("\nWORST FALSE NEGATIVES (damaged, but lowest predicted probability)")
print(fn.drop(columns=["REMARKS"]).round(3).to_string())
print(fn["REMARKS"].to_string())
print("\nWORST FALSE POSITIVES (not damaged, but highest predicted probability)")
print(fp.drop(columns=["REMARKS"]).round(3).to_string())
print(fp["REMARKS"].to_string())

# error counts by kind: how many missed damages had small/unknown size?
miss = (y_te == 1) & (pred_te == 0)
print("\nAmong all false negatives, distribution of wildlife SIZE:")
print(test.loc[miss, "SIZE"].fillna("missing").value_counts(normalize=True).round(3))
print("Among all true positives, distribution of wildlife SIZE:")
print(test.loc[(y_te == 1) & (pred_te == 1), "SIZE"].fillna("missing").value_counts(normalize=True).round(3))
print("Damage level of false negatives vs true positives:")
print(pd.crosstab(test["DAMAGE_LEVEL"][y_te == 1], pred_te[y_te == 1], normalize="columns").round(3))

# recall separately for each damage level: does the model catch serious damage better?
rec_lvl = []
for lvl in ["M?", "M", "S", "D"]:
    m = (test["DAMAGE_LEVEL"] == lvl).values
    rec_lvl.append({"damage_level": lvl, "test_rows": int(m.sum()),
                    "recall": pred_te[m].mean() if m.sum() else np.nan,
                    "mean_predicted_prob": prob_te[m].mean() if m.sum() else np.nan})
rec_lvl = pd.DataFrame(rec_lvl)
rec_lvl.to_csv(f"{TAB}/recall_by_damage_level.csv", index=False)
print("\nRecall by damage level (test)")
print(rec_lvl.round(3).to_string(index=False))

# ===================================================================
# 5. performance by group
# ===================================================================
def test_probabilities(feature_set):
    predictions = pd.read_parquet(f"{PRED}/test_{tag(feature_set, 'xgboost')}.parquet")
    if not predictions.index.equals(test.index) or not np.array_equal(predictions["y"], y_te):
        raise ValueError(f"Saved predictions for {feature_set} do not match the test rows")
    return predictions["prob"].to_numpy()


nosp = test_probabilities(FS_NOSP)
cond = test_probabilities(FS_COND)


def group_table(col, values=None, min_pos=20):
    rows = []
    g = test[col].fillna("missing").astype(str)
    for val_ in (values or sorted(g.unique())):
        m = (g == val_).values
        yy = y_te[m]
        if m.sum() == 0 or yy.sum() < min_pos or yy.sum() == m.sum():
            continue
        mt = all_metrics(yy, prob_te[m], best["threshold"])
        rows.append({
            "group": f"{col}={val_}", "rows": int(m.sum()), "damaged": int(yy.sum()),
            "base_rate": yy.mean(), "pr_auc": mt["pr_auc"], "lift": mt["pr_auc"] / yy.mean(),
            "roc_auc": mt["roc_auc"], "recall": mt["recall"], "precision": mt["precision"],
            "pr_auc_no_species": average_precision_score(yy, nosp[m]),
            "pr_auc_conditions_only": average_precision_score(yy, cond[m]),
            "mean_pred": prob_te[m].mean(),
        })
    return pd.DataFrame(rows)


group_specs = [
    ("AC_MASS", ["1", "2", "3", "4", "5"]),
    ("OPERATOR_TYPE", None),
    ("SIZE", ["Small", "Medium", "Large", "missing"]),
    ("SPECIES_KNOWN", None),
    ("PHASE_OF_FLIGHT", ["Approach", "Climb", "Take-off Run", "Landing Roll", "En Route", "Descent", "missing"]),
    ("TIME_OF_DAY", None),
    ("YEAR", None),
]
group_res = pd.concat([group_table(c, v) for c, v in group_specs], ignore_index=True)
group_res.to_csv(f"{TAB}/performance_by_group.csv", index=False)
print("\nPERFORMANCE BY GROUP (XGBoost all features; threshold from validation)")
print(group_res.round(3).to_string(index=False))

# ===================================================================
# 6. calibration: are the predicted probabilities right on the newer data?
# ===================================================================
fig, ax = plt.subplots(figsize=(5, 5))
val_prob = pd.read_parquet(f"{PRED}/val_{tag(FS_FULL, 'xgboost')}.parquet")
for name, yy, pp in [("validation 2021-22", val_prob["y"], val_prob["prob"]), ("test 2023-26", y_te, prob_te)]:
    frac, mean_pred = calibration_curve(yy, pp, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, marker="o", label=f"{name} (mean pred {np.mean(pp):.3f} vs real {np.mean(yy):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("mean predicted probability")
ax.set_ylabel("observed damage rate")
ax.set_title("Calibration (XGBoost, all features)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG}/calibration_xgb_full.png", dpi=150)
plt.close(fig)
train_prob_mean = best["model"].predict_proba(
    best["preprocessor"].transform(get_xy(train, best["cat_cols"], best["num_cols"])[0]))[:, 1].mean()
print(f"\nCalibration: mean predicted prob train={train_prob_mean:.4f} (real {train['DAMAGED'].mean():.4f}), "
      f"test={prob_te.mean():.4f} (real {y_te.mean():.4f})")

# ===================================================================
# 7. where does species help? compare with and without species per group
# ===================================================================
sp_help = group_res[group_res["group"].str.startswith(("SIZE", "SPECIES_KNOWN", "AC_MASS", "OPERATOR_TYPE"))][
    ["group", "rows", "damaged", "base_rate", "pr_auc_conditions_only", "pr_auc_no_species", "pr_auc"]].copy()
sp_help["gain_from_species"] = sp_help["pr_auc"] - sp_help["pr_auc_no_species"]
sp_help.to_csv(f"{TAB}/species_gain_by_group.csv", index=False)
print("\nWHERE SPECIES HELPS (test PR-AUC, XGBoost)")
print(sp_help.round(3).to_string(index=False))

# the biggest per-row probability changes when species is added
diff = pd.DataFrame({"SPECIES": test["SPECIES"].values, "SIZE": test["SIZE"].fillna("missing").values,
                     "y": y_te, "p_nosp": nosp, "p_full": prob_te})
diff["change"] = diff["p_full"] - diff["p_nosp"]
by_sp = diff.groupby("SPECIES").agg(rows=("y", "size"), damage_rate=("y", "mean"),
                                    p_without_species=("p_nosp", "mean"), p_with_species=("p_full", "mean"),
                                    mean_change=("change", "mean"))
by_sp = by_sp[by_sp["rows"] >= 100].sort_values("mean_change")
by_sp.to_csv(f"{TAB}/species_probability_change.csv")
print("\nSpecies whose predicted risk changes the most when species is added (>=100 test rows)")
print(pd.concat([by_sp.head(6), by_sp.tail(8)]).round(3).to_string())

# ===================================================================
# 8. a small (depth 3) decision tree just to SEE the main splits
# ===================================================================
from sklearn.tree import DecisionTreeClassifier, plot_tree
X_tr_small, y_tr_small = get_xy(train, best["cat_cols"], best["num_cols"])
small_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0)
small_tree.fit(best["preprocessor"].transform(X_tr_small), y_tr_small)
names = [n.split("__", 1)[1] for n in enc_names]
fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(small_tree, feature_names=names, class_names=["no dmg", "dmg"], filled=True,
          proportion=True, impurity=False, fontsize=8, ax=ax)
ax.set_title("Depth-3 decision tree (train 1990-2020), for illustration only")
fig.tight_layout()
fig.savefig(f"{FIG}/small_decision_tree.png", dpi=150)
plt.close(fig)
small_te = average_precision_score(y_te, small_tree.predict_proba(X_te_enc)[:, 1])
print(f"\nDepth-3 tree test PR-AUC = {small_te:.4f}")

print("\nAll analysis tables saved in", TAB, "and figures in", FIG)
