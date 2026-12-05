"""
Step 1: cleaning log + exploratory data analysis.

Saves:
  results/tables/cleaning_log.csv      every cleaning step and how many rows it touched
  results/tables/split_summary.csv     size and damage rate of train/val/test
  results/tables/class_distribution.csv
  results/tables/missing_values.csv    % missing per feature + damage rate when missing
  results/tables/damage_rate_by_*.csv
  results/figures/eda_*.png

Run from the project root:
    python src/01_eda.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import (CONDITION_CAT, CONDITION_NUM, SPECIES_CAT, WILDLIFE_CAT,
                       load_data, split_by_year)

FIG = "results/figures"
TAB = "results/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

df, clean_log = load_data(return_log=True)
clean_log.to_csv(f"{TAB}/cleaning_log.csv", index=False)

# ---------------------------------------------------------------- size / split
train, val, test = split_by_year(df)
rows = []
for name, part in [("train", train), ("validation", val), ("test", test), ("all", df)]:
    rows.append({
        "split": name,
        "years": f"{part['YEAR'].min()}-{part['YEAR'].max()}",
        "rows": len(part),
        "damaged": int(part["DAMAGED"].sum()),
        "not_damaged": int((1 - part["DAMAGED"]).sum()),
        "damage_rate": round(part["DAMAGED"].mean(), 4),
    })
split_summary = pd.DataFrame(rows)
split_summary.to_csv(f"{TAB}/split_summary.csv", index=False)
print("\nSplit summary")
print(split_summary.to_string(index=False))

# ------------------------------------------------------------ class distribution
level_names = {"N": "None", "M": "Minor", "M?": "Extent undetermined",
               "S": "Substantial", "D": "Destroyed"}
cls = df["DAMAGE_LEVEL"].map(level_names).value_counts().rename("count").to_frame()
cls["percent"] = (100 * cls["count"] / len(df)).round(2)
cls.to_csv(f"{TAB}/class_distribution.csv")
print("\nDamage level distribution (DAMAGED=1 is everything except None)")
print(cls)

# -------------------------------------------------------------- missing values
all_feats = CONDITION_CAT + CONDITION_NUM + WILDLIFE_CAT + SPECIES_CAT
miss_rows = []
for c in all_feats:
    is_missing = df[c].isna()
    if c == "SPECIES":
        is_missing = df["SPECIES_KNOWN"] == "unknown"  # "Unknown bird" = species missing
    miss_rows.append({
        "feature": c,
        "pct_missing": round(100 * is_missing.mean(), 1),
        "damage_rate_if_missing": round(df.loc[is_missing, "DAMAGED"].mean(), 4) if is_missing.any() else np.nan,
        "damage_rate_if_present": round(df.loc[~is_missing, "DAMAGED"].mean(), 4),
    })
missing = pd.DataFrame(miss_rows).sort_values("pct_missing", ascending=False)
missing.to_csv(f"{TAB}/missing_values.csv", index=False)
print("\nMissing values")
print(missing.to_string(index=False))

# ---------------------------------------------------------- damage rate tables
def rate_table(col, order=None):
    t = df.groupby(df[col].fillna("missing"))["DAMAGED"].agg(["mean", "size"])
    t.columns = ["damage_rate", "rows"]
    t["damage_rate"] = t["damage_rate"].round(4)
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    t.to_csv(f"{TAB}/damage_rate_by_{col.lower()}.csv")
    return t

size_t = rate_table("SIZE", ["Small", "Medium", "Large", "missing"])
mass_t = rate_table("AC_MASS", ["1", "2", "3", "4", "5", "missing"])
phase_t = rate_table("PHASE_OF_FLIGHT")
op_t = rate_table("OPERATOR_TYPE")
struck_t = rate_table("NUM_STRUCK", ["1", "2-10", "11-100", "More than 100", "missing"])
eng_t = rate_table("TYPE_ENG")
for name, t in [("SIZE", size_t), ("AC_MASS", mass_t), ("PHASE", phase_t),
                ("OPERATOR_TYPE", op_t), ("NUM_STRUCK", struck_t), ("TYPE_ENG", eng_t)]:
    print(f"\nDamage rate by {name}")
    print(t.to_string())

# species with the most strikes and their damage rate
sp = df.groupby("SPECIES")["DAMAGED"].agg(["mean", "size"])
sp.columns = ["damage_rate", "rows"]
sp = sp.sort_values("rows", ascending=False)
sp.head(40).round(4).to_csv(f"{TAB}/damage_rate_by_species_top40.csv")
print("\nNumber of distinct species:", df["SPECIES"].nunique())
print("Species with >= 20 rows:", (sp["rows"] >= 20).sum())
print("Most damaging species (>= 100 strikes):")
print(sp[sp["rows"] >= 100].sort_values("damage_rate", ascending=False).head(15).round(3))

# ------------------------------------------------------------------- figures
# 1) damage rate and number of reports per year (shows the reporting drift)
yr = df.groupby("YEAR")["DAMAGED"].agg(["mean", "size"])
fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.bar(yr.index, yr["size"], color="lightgray", label="reports")
ax1.set_ylabel("number of reports (bars)")
ax2 = ax1.twinx()
ax2.plot(yr.index, 100 * yr["mean"], color="crimson", marker="o", ms=3, label="damage rate")
ax2.set_ylabel("damage rate % (line)")
for y0, y1, lab in [(2020.5, 2022.5, "val"), (2022.5, 2026.5, "test")]:
    ax1.axvspan(y0, y1, alpha=0.12, color="tab:blue" if lab == "val" else "tab:orange")
    ax1.text((y0 + y1) / 2, yr["size"].max() * 0.95, lab, ha="center")
ax1.set_xlabel("year")
ax1.set_title("Report counts and damage rates by year (known outcomes)")
fig.tight_layout()
fig.savefig(f"{FIG}/eda_reports_and_damage_rate_by_year.png", dpi=150)
plt.close(fig)

# 2) damage rate by a few key categorical features
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
plots = [
    (size_t.drop("missing", errors="ignore"), "Wildlife size"),
    (mass_t.drop("missing", errors="ignore"), "Aircraft mass class (1=lightest)"),
    (op_t.sort_values("damage_rate"), "Operator type"),
    (phase_t[phase_t["rows"] > 1000].sort_values("damage_rate"), "Phase of flight"),
]
for ax, (t, title) in zip(axes, plots):
    ax.barh(t.index.astype(str), 100 * t["damage_rate"], color="steelblue")
    ax.axvline(100 * df["DAMAGED"].mean(), color="k", ls="--", lw=1)
    ax.set_title(title)
    ax.set_xlabel("damage rate %")
fig.suptitle("Damage rate by group (dashed line = overall rate)")
fig.tight_layout()
fig.savefig(f"{FIG}/eda_damage_rate_by_group.png", dpi=150)
plt.close(fig)

# 3) height distribution for damaged vs not damaged
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0, np.log1p(20000), 40)
for lab, color in [(0, "tab:blue"), (1, "tab:red")]:
    h = np.log1p(df.loc[df["DAMAGED"] == lab, "HEIGHT"].dropna())
    ax.hist(h, bins=bins, density=True, alpha=0.5, color=color,
            label="damaged" if lab else "not damaged")
ticks = [0, 10, 100, 1000, 10000]
ax.set_xticks(np.log1p(ticks))
ax.set_xticklabels(ticks)
ax.set_xlabel("height above ground (ft, log scale)")
ax.set_ylabel("density")
ax.legend()
ax.set_title("Height of the strike")
fig.tight_layout()
fig.savefig(f"{FIG}/eda_height_damaged_vs_not.png", dpi=150)
plt.close(fig)

# 4) missing values
fig, ax = plt.subplots(figsize=(7, 5))
m = missing.sort_values("pct_missing")
ax.barh(m["feature"], m["pct_missing"], color="gray")
ax.set_xlabel("% missing")
ax.set_title("Missing values per feature (clean data)")
fig.tight_layout()
fig.savefig(f"{FIG}/eda_missing_values.png", dpi=150)
plt.close(fig)

# 5) how the damage labels are used over time (label drift)
lev = pd.crosstab(df["YEAR"], df["DAMAGE_LEVEL"], normalize="index") * 100
lev = lev[["M", "M?", "S", "D"]]
lev.round(2).to_csv(f"{TAB}/damage_level_by_year.csv")
print("\nDamage level (% of reports) by year, last 15 years")
print(lev.loc[2012:].round(2).to_string())
fig, ax = plt.subplots(figsize=(9, 4))
ax.stackplot(lev.index, lev["S"] + lev["D"], lev["M"], lev["M?"],
             labels=["Substantial / destroyed", "Minor", "Extent undetermined (M?)"],
             colors=["darkred", "orange", "khaki"])
ax.set_ylabel("% of reports")
ax.set_xlabel("year")
ax.set_title("Which damage label is used changes over time")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG}/eda_damage_level_by_year.png", dpi=150)
plt.close(fig)

print("\nSaved tables to", TAB, "and figures to", FIG)
