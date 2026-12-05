"""
Data loading, cleaning, feature lists and the train/val/test split.

All the other scripts import from here so every experiment uses exactly the
same rows, split, and preprocessing.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PARQUET_PATH = "data/strikes.parquet"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Time-based split. Reporting practice changed a lot over the years (the damage
# rate drops from ~20% in the 90s to ~5% now), so a random split would let the
# model "see the future". Train on the past, tune on the next 2 years, and
# test on the most recent years, like it would be used in real life.
# ---------------------------------------------------------------------------
TRAIN_YEARS = (1990, 2020)
VAL_YEARS = (2021, 2022)
TEST_YEARS = (2023, 2026)

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
# Aircraft + flight conditions (no information about the animal)
CONDITION_CAT = [
    "MONTH",           # month of year (seasonality, bird migration)
    "TIME_OF_DAY",     # Dawn / Day / Dusk / Night
    "FAAREGION",       # FAA region of the airport (rough geography)
    "AIRPORT_KNOWN",   # strike at a known airport or not (en-route strikes have ZZZZ)
    "OPERATOR_TYPE",   # airline / business / private / government / unknown
    "AC_CLASS",        # airplane vs helicopter etc.
    "AC_MASS",         # 5 weight classes of the aircraft
    "TYPE_ENG",        # piston / turbofan / turboprop ...
    "NUM_ENGS",        # number of engines
    "ENG_1_POS",       # where engine 1 is mounted
    "PHASE_OF_FLIGHT", # approach, climb, take-off run ...
    "SKY",             # cloud cover
    "PRECIP",          # rain / fog / snow / none-reported
    "WARNED",          # was the pilot warned about wildlife
]
CONDITION_NUM = [
    "HEIGHT",    # feet above ground level
    "SPEED",     # indicated airspeed in knots
    "DISTANCE",  # nautical miles from the airport
    "HOUR",      # hour of the day from TIME
]

# Wildlife information that does NOT need the species identified
WILDLIFE_CAT = [
    "SIZE",        # small / medium / large (reported)
    "NUM_SEEN",    # how many animals were seen
    "NUM_STRUCK",  # how many were hit
]

# Species identity
SPECIES_CAT = ["SPECIES"]

# Parts of the aircraft that were struck. These are filled in after the flight
# (during inspection) and a damaged part is almost always also marked struck,
# so I do NOT use them in the main model. Only used in one side experiment.
STRUCK_PARTS = [
    "STR_RAD", "STR_WINDSHLD", "STR_NOSE", "STR_ENG1", "STR_ENG2", "STR_ENG3",
    "STR_ENG4", "STR_PROP", "STR_WING_ROT", "STR_FUSE", "STR_LG", "STR_TAIL",
    "STR_LGHTS", "STR_OTHER", "ING_ENG1", "ING_ENG2", "ING_ENG3", "ING_ENG4",
    "INGESTED_OTHER",
]

# Columns that directly tell the outcome or describe the reporting process
# after the event. Listed here only to document what I removed and why.
LEAKY_COLUMNS = [
    "DAMAGE_LEVEL", "INDICATED_DAMAGE", "COST_REPAIRS", "COST_OTHER",
    "COST_REPAIRS_INFL_ADJ", "COST_OTHER_INFL_ADJ", "AOS", "EFFECT",
    "EFFECT_OTHER", "NR_INJURIES", "NR_FATALITIES", "REMARKS", "COMMENTS",
    "SOURCE", "PERSON", "REMAINS_COLLECTED", "REMAINS_SENT", "IMAGE",
    "LUPDATE", "OTHER_SPECIFY",
]  # the DAM_* columns (damage per part) are also never used

FEATURE_SETS = {
    # name: (categorical columns, numeric columns)
    "conditions": (CONDITION_CAT, CONDITION_NUM),
    "conditions+wildlife": (CONDITION_CAT + WILDLIFE_CAT, CONDITION_NUM),
    "conditions+wildlife+species": (CONDITION_CAT + WILDLIFE_CAT + SPECIES_CAT, CONDITION_NUM),
}


def operator_type(opid):
    """Turn the operator code into a small number of operator categories.

    The FAA uses special codes for non-airline operators:
    BUS = business, PVT = private, GOV/USCG/USCBP = government, UNK = unknown.
    Everything else is an airline/cargo carrier code (e.g. SWA, UAL, FDX).
    """
    if opid in ("BUS",):
        return "business"
    if opid in ("PVT",):
        return "private"
    if opid in ("GOV", "USCG", "USCBP") or str(opid).startswith("1A"):
        return "government"
    if opid in ("UNK", "UNKC"):
        return "unknown"
    return "airline"


def to_number(series):
    return pd.to_numeric(series, errors="coerce")


def load_data(path=PARQUET_PATH, verbose=True, return_log=False):
    """Load the raw strike records and clean them step by step.

    Every cleaning step is written to a log (step, rows affected, reason) so I
    can report exactly what was done. 01_eda.py saves this log as a csv.
    """
    raw = pd.read_parquet(path)
    log = []

    def note(step, affected, reason):
        log.append({"step": step, "rows_affected": int(affected), "reason": reason})
        if verbose:
            print(f"[clean] {step}: {affected:,} rows. {reason}")

    note("raw data", len(raw), "all records in the FAA export (1990-2026)")

    # 1) drop rows where the damage level was never recorded.
    #    Most of them are "carcass found" reports with no aircraft info.
    #    Almost all have INDICATED_DAMAGE=0 despite the unknown damage level.
    no_level = raw["DAMAGE_LEVEL"].isna()
    carcass = (raw["PERSON"] == "Carcass Found") & no_level
    note("drop: damage level missing", no_level.sum(),
         f"label unknown ({carcass.sum():,} of these are carcass-found reports)")
    df = raw[~no_level].copy()

    # 2) the target: 1 = any damage, including damage of undetermined extent
    df["DAMAGED"] = df["INDICATED_DAMAGE"].astype(int)
    df["YEAR"] = df["INCIDENT_YEAR"].astype(int)
    note("target created", df["DAMAGED"].sum(),
         "DAMAGED=1 if DAMAGE_LEVEL is M, M?, S or D (these are the positives)")

    # 3) build/clean features
    df["MONTH"] = df["INCIDENT_MONTH"].astype(int).astype(str)

    # TIME is "HH:MM" text; blanks/spaces become missing
    hour = pd.to_datetime(df["TIME"].str.strip(), format="%H:%M", errors="coerce").dt.hour
    note("TIME -> HOUR", hour.isna().sum(), "rows with blank/invalid time set to missing")
    df["HOUR"] = hour

    df["AIRPORT_KNOWN"] = np.where(df["AIRPORT_ID"] == "ZZZZ", "no", "yes")
    note("AIRPORT_ID -> AIRPORT_KNOWN", (df["AIRPORT_ID"] == "ZZZZ").sum(),
         "airport code ZZZZ means unknown/en-route; 2,800 airport codes too many to one-hot")

    df["OPERATOR_TYPE"] = df["OPID"].map(operator_type)
    note("OPID -> OPERATOR_TYPE", len(df),
         "600+ operator codes grouped into airline/business/private/government/unknown")

    df["AC_CLASS"] = df["AC_CLASS"].str.strip()  # values had trailing spaces ("A  ")

    # precipitation is only filled in ~5% of reports; group the combinations
    precip = df["PRECIPITATION"].fillna("not reported")
    precip = precip.where(~precip.str.contains("Rain"), "rain")
    precip = precip.where(~precip.str.contains("Snow"), "snow")
    precip = precip.where(~precip.str.contains("Fog"), "fog")
    precip = precip.where(precip.isin(["rain", "snow", "fog", "not reported"]), "none")
    df["PRECIP"] = precip
    note("PRECIPITATION -> PRECIP", df["PRECIPITATION"].notna().sum(),
         "10 combinations (e.g. 'Fog, Rain') grouped into rain/snow/fog/none/not reported")

    for col in ["HEIGHT", "SPEED", "DISTANCE"]:
        df[col] = to_number(df[col])
    # a few speeds are impossible for these aircraft (up to 2200 knots) -> typo
    bad_speed = df["SPEED"] > 500
    note("SPEED > 500 knots set to missing", bad_speed.sum(), "physically unrealistic, likely typos")
    df.loc[bad_speed, "SPEED"] = np.nan

    # the "Unknown" category in PHASE_OF_FLIGHT is just missing info
    unk_phase = df["PHASE_OF_FLIGHT"] == "Unknown"
    note("PHASE_OF_FLIGHT 'Unknown' -> missing", unk_phase.sum(), "same meaning as blank")
    df.loc[unk_phase, "PHASE_OF_FLIGHT"] = np.nan

    # species: flag whether it was identified (used for group analysis only)
    df["SPECIES_KNOWN"] = np.where(
        df["SPECIES"].str.lower().str.startswith("unknown"), "unknown", "identified"
    )

    for col in STRUCK_PARTS:
        df[col] = df[col].astype(int)

    note("leaky columns not used", 0,
         f"{len(LEAKY_COLUMNS) + 14} columns (costs, 14 damage-per-part flags, effect, remarks, "
         "report source etc.) reveal the outcome, so they are never given to a model")
    note("final clean data", len(df), f"damage rate {df['DAMAGED'].mean():.4f}")

    if return_log:
        return df, pd.DataFrame(log)
    return df


def split_by_year(df):
    """Return train / validation / test dataframes using the year ranges."""
    def between(a, b):
        return df[(df["YEAR"] >= a) & (df["YEAR"] <= b)]

    train = between(*TRAIN_YEARS)
    val = between(*VAL_YEARS)
    test = between(*TEST_YEARS)
    return train, val, test


def make_preprocessor(cat_cols, num_cols, scale=False, min_frequency=20):
    """Preprocessing for the models.

    categorical: missing -> "missing" category, then one-hot encoding.
        Rare categories (fewer than min_frequency rows in training) are merged
        into one "infrequent" column so the model doesn't memorize tiny groups
        (important for SPECIES which has ~860 values).
    numeric: log(1+x) because height/distance are very skewed, then median
        imputation with a missing-indicator column (missing here is not random,
        e.g. speed is more often filled in for damaging strikes).
        Scaling only for logistic regression (trees don't need it).
    """
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency)),
    ])
    num_steps = [
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    transformers = [("cat", cat_pipe, cat_cols)]
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    return ColumnTransformer(transformers)


def get_xy(df, cat_cols, num_cols):
    X = df[cat_cols + num_cols].copy()
    # all categorical columns as plain strings (OneHotEncoder needs one type)
    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
    y = df["DAMAGED"].values
    return X, y


if __name__ == "__main__":
    data = load_data()
    tr, va, te = split_by_year(data)
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        print(f"{name:5s} {part['YEAR'].min()}-{part['YEAR'].max()} rows={len(part):7,d} "
              f"damaged={part['DAMAGED'].sum():6,d} rate={part['DAMAGED'].mean():.4f}")
    for name, (cats, nums) in FEATURE_SETS.items():
        X, y = get_xy(tr, cats, nums)
        pre = make_preprocessor(cats, nums)
        Xt = pre.fit_transform(X)
        print(f"{name:30s} raw cols={X.shape[1]:3d}  encoded cols={Xt.shape[1]}")
