"""Data loading, sample construction and feature coding for the statistical-learning notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

SEED = 501
ROOT = Path(__file__).resolve().parents[1]
RAW_PATHS = [ROOT / "data/raw/hmda_2025_az.csv.csv", Path.home() / "Downloads/hmda_2025_az.csv.csv"]
OUT_DIR = ROOT / "outputs/stat_learning"
FIG_DIR = ROOT / "figures/stat_learning"

LOAN_TYPES = {1: "Conventional", 2: "FHA", 3: "VA", 4: "USDA"}
MODEL_TYPES = ["Conventional", "FHA", "VA"]
DTI_LEVELS = ["30-<36", "<20", "20-<30", "36-39", "40-44", "45-48", "49", "50-60", ">60", "Missing", "Exempt"]
DTI_ORDER = ["<20", "20-<30", "30-<36", "36-39", "40-44", "45-48", "49", "50-60", ">60", "Missing", "Exempt"]
AGE_LEVELS = ["25-34", "<25", "35-44", "45-54", "55-64", "65-74", ">74", "Unknown"]
SEX_LEVELS = ["Female", "Male", "Joint", "Sex Not Available"]
RACE_LEVELS = ["White", "Black or African American", "American Indian or Alaska Native", "Asian",
               "Native Hawaiian or Other Pacific Islander", "2 or more minority races", "Joint",
               "Race Not Available"]
ETH_LEVELS = ["Not Hispanic or Latino", "Hispanic or Latino", "Joint", "Ethnicity Not Available"]
COUNTY_NAMES = {4001: "Apache", 4003: "Cochise", 4005: "Coconino", 4007: "Gila", 4009: "Graham",
                4011: "Greenlee", 4012: "La Paz", 4013: "Maricopa", 4015: "Mohave", 4017: "Navajo",
                4019: "Pima", 4021: "Pinal", 4023: "Santa Cruz", 4025: "Yavapai", 4027: "Yuma"}
CATEGORIES = {"dti_cat": DTI_LEVELS, "loan_type": MODEL_TYPES, "age": AGE_LEVELS, "sex": SEX_LEVELS,
              "race": RACE_LEVELS, "eth": ETH_LEVELS, "conforming": ["C", "NC"],
              "preapproval": ["Not requested", "Requested"]}


def load_raw():
    """Read the raw HMDA file (never written to)."""
    path = next(p for p in RAW_PATHS if p.exists())
    return pd.read_csv(path, low_memory=False)


def build_sample(raw):
    """Apply the proposal's filters one at a time and return (sample, waterfall table)."""
    d = raw
    steps = [
        ("Raw Arizona HMDA 2025", lambda x: x.index == x.index),
        ("loan_purpose == 1 (home purchase)", lambda x: x.loan_purpose == 1),
        ("lien_status == 1 (first lien)", lambda x: x.lien_status == 1),
        ("occupancy_type == 1 (principal residence)", lambda x: x.occupancy_type == 1),
        ("construction_method == 1 (site-built)", lambda x: x.construction_method == 1),
        ("total_units == '1'", lambda x: x.total_units.astype(str) == "1"),
        ("reverse_mortgage != 1", lambda x: x.reverse_mortgage != 1),
        ("open-end_line_of_credit != 1", lambda x: x["open-end_line_of_credit"] != 1),
        ("business_or_commercial_purpose != 1", lambda x: x.business_or_commercial_purpose != 1),
        ("action_taken in {1, 2, 3}", lambda x: x.action_taken.isin([1, 2, 3])),
        # 1111 marks an exempt response; those rows are dropped to match the proposal counts
        ("drop exempt (1111) in the three flag columns",
         lambda x: (x.reverse_mortgage == 2) & (x["open-end_line_of_credit"] == 2)
         & (x.business_or_commercial_purpose == 2)),
    ]
    rows = []
    for label, f in steps:
        d = d[f(d)]
        rows.append({"step": label, "rows": len(d), "denials": int((d.action_taken == 3).sum())})
    wf = pd.DataFrame(rows)
    wf["rows_dropped"] = (-wf["rows"].diff()).fillna(0).astype(int)
    wf["denial_rate_pct"] = (100 * wf.denials / wf.rows).round(2)
    return d.copy(), wf


def _dti_category(s):
    """Collapse the mix of bin labels and single numeric strings into one set of categories."""
    s = s.astype("string").str.strip()
    out = pd.Series("Missing", index=s.index, dtype=object)
    labels = {"<20%": "<20", "20%-<30%": "20-<30", "30%-<36%": "30-<36", "50%-60%": "50-60", ">60%": ">60",
              "Exempt": "Exempt"}
    for k, v in labels.items():
        out[s == k] = v
    num = pd.to_numeric(s, errors="coerce")
    out[num.notna()] = pd.cut(num[num.notna()], [36, 40, 45, 49, 50], right=False,
                              labels=["36-39", "40-44", "45-48", "49"]).astype(object)
    return pd.Categorical(out, categories=DTI_LEVELS)


def _flag(s, labels):
    """Map a coded flag to labels; 1111 (exempt) and anything unexpected becomes 'Exempt'."""
    return s.map(labels).fillna("Exempt")


def add_features(df):
    """Return a modelling frame with the outcome, coded categoricals and cleaned numerics."""
    m = pd.DataFrame(index=df.index)
    m["denied"] = (df.action_taken == 3).astype(int)
    m["lei"] = df.lei
    m["loan_type_code"] = df.loan_type
    m["loan_type"] = df.loan_type.map(LOAN_TYPES)
    m["dti_cat"] = _dti_category(df.debt_to_income_ratio)
    m["age"] = df.applicant_age.astype(str).replace({"8888": "Unknown"})
    m["sex"] = df.derived_sex
    m["race"] = df.derived_race.replace({"Free Form Text Only": "Race Not Available"})
    m["eth"] = df.derived_ethnicity.replace({"Free Form Text Only": "Ethnicity Not Available"})
    m["conforming"] = df.conforming_loan_limit.astype(str).where(df.conforming_loan_limit.astype(str).isin(["C", "NC"]))
    m["preapproval"] = _flag(df.preapproval, {1: "Requested", 2: "Not requested"})
    m["county"] = df.county_code.map(lambda v: "Missing" if pd.isna(v) else str(int(v)))
    m["county_name"] = df.county_code.map(COUNTY_NAMES).fillna("Missing")
    m["income"] = df.income                                     # thousands of dollars; may be <= 0 or NaN
    m["loan_amount"] = df.loan_amount
    m["ltv"] = pd.to_numeric(df.loan_to_value_ratio, errors="coerce")
    m["property_value"] = pd.to_numeric(df.property_value, errors="coerce")
    m["loan_term"] = pd.to_numeric(df.loan_term, errors="coerce")
    m["tract_min"] = df.tract_minority_population_percent
    m["tract_inc"] = df.tract_to_msa_income_percentage
    m["lender_n"] = m.groupby("lei").lei.transform("size")
    m["lender_size"] = pd.cut(m.lender_n, [0, 9, 99, 999, np.inf], labels=["<10", "10-99", "100-999", "1000+"])
    for col, levels in CATEGORIES.items():
        if col == "loan_type":
            continue
        m[col] = pd.Categorical(m[col], categories=levels)
    return m


def clean_extreme_ltv(m, upper=150.0):
    """Set LTV outside (0, upper] to missing (data-entry errors such as 57,143%). Returns rows changed."""
    bad = m.ltv.notna() & ((m.ltv <= 0) | (m.ltv > upper))
    m.loc[bad, "ltv"] = np.nan
    return int(bad.sum())


def make_split(m, seed=SEED):
    """80/20 split stratified on denied x loan_type, plus 5 lender-grouped folds. m = main-model frame."""
    strata = m.denied.astype(str) + "_" + m.loan_type.astype(str)
    tr, te = train_test_split(m.index, test_size=0.2, stratify=strata, random_state=seed)
    out = pd.DataFrame({"row_id": m.index, "lei": m.lei.values, "loan_type": m.loan_type.values,
                        "denied": m.denied.values})
    out["split"] = np.where(m.index.isin(te), "test", "train")
    groups = pd.factorize(m.lei)[0]
    out["lender_fold"] = -1
    for k, (_, idx) in enumerate(GroupKFold(n_splits=5).split(m, m.denied, groups)):
        out.iloc[idx, out.columns.get_loc("lender_fold")] = k
    return out


def cv_folds(n=5, seed=SEED):
    """Shuffled 5-fold splitter shared by every model (stratified on the label passed to split)."""
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
