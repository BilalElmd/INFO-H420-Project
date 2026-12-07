"""Steps 0 & 1 -- data preparation.

Asset graph (each asset writes its result to disk, the next one reads it):

    raw_adult  ->  clean_adult  ->  adult_splits

Files produced in data/processed/:
    adult_raw.parquet      raw table, with column names, nothing changed
    adult_clean.parquet    cleaned table, Age and Sex binarised, target y
    train/val/test.parquet the three splits
    split_ids.parquet      row_id -> split, reused by the private pipeline (step 4)
"""
import shutil
import urllib.request
import zipfile

import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset
from sklearn.model_selection import train_test_split

from pipeline import config as C

SPLITS = ("train", "val", "test")


def split_path(name: str):
    return C.PROCESSED_DIR / f"{name}.parquet"


def load_splits() -> dict[str, pd.DataFrame]:
    """Helper used by downstream assets (baseline, fairness, ...)."""
    return {name: pd.read_parquet(split_path(name)) for name in SPLITS}


# --------------------------------------------------------------------------- step 0
@asset(group_name="data_prep")
def raw_adult() -> MaterializeResult:
    """Get adult.data (from the local zip, or download it) and save it with column names."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not C.RAW_DATA.exists():
        if C.RAW_ZIP.exists():  # step 0 was done by hand: the zip from the UCI page
            with zipfile.ZipFile(C.RAW_ZIP) as z, z.open("adult.data") as src, \
                    open(C.RAW_DATA, "wb") as dst:
                shutil.copyfileobj(src, dst)
        else:                   # fallback so a teammate can run the pipeline from scratch
            urllib.request.urlretrieve(C.ADULT_DATA_URL, C.RAW_DATA)

    # The file has no header, values are separated by ", " and missing values are "?".
    df = pd.read_csv(
        C.RAW_DATA, names=C.RAW_COLUMNS, skipinitialspace=True, na_values="?",
    )
    df = df.dropna(how="all")  # the file ends with an empty line
    df.insert(0, "row_id", range(len(df)))  # stable id = line number in adult.data
    df.to_parquet(C.PROCESSED_DIR / "adult_raw.parquet", index=False)

    return MaterializeResult(metadata={
        "rows": len(df),
        "missing_per_column": MetadataValue.json(
            {k: int(v) for k, v in df.isna().sum().items() if v > 0}
        ),
    })


# --------------------------------------------------------------------------- step 1: cleaning
@asset(group_name="data_prep", deps=[raw_adult])
def clean_adult() -> MaterializeResult:
    """Clean the data, build the target, binarise Age and Sex."""
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_raw.parquet")

    # 1) Missing values ("?") only occur in 3 categorical columns. We keep the rows and
    #    make "Missing" an explicit category: rows with missing values are mostly <=50K,
    #    so dropping them would change the population we study (selection bias).
    for col in ["workclass", "occupation", "native-country"]:
        df[col] = df[col].fillna("Missing")

    # 2) Target: 1 if income > 50K. (adult.test writes ">50K." with a dot, hence rstrip.)
    df[C.TARGET] = (df["income"].str.rstrip(".") == ">50K").astype(int)

    # 3) Sensitive attributes as binary 0/1 columns.
    df["age_bin"] = (df["age"] >= C.AGE_THRESHOLD).astype(int)
    df["sex_bin"] = (df["sex"] == C.SEX_POSITIVE).astype(int)

    # 4) Drop what the model must not / need not see:
    #    - age, sex: replaced by their binary versions. Keeping the exact age would
    #      leak Age and make the local differential privacy of step 4 pointless.
    #    - fnlwgt: census sampling weight, describes the survey, not the person.
    #    - education: 1-to-1 with education-num (redundant).
    #    - income: replaced by y.
    keep = ["row_id"] + C.FEATURES + [C.TARGET]
    df = df[keep]
    df.to_parquet(C.PROCESSED_DIR / "adult_clean.parquet", index=False)

    crosstab = pd.crosstab(df["age_bin"], df["sex_bin"])
    return MaterializeResult(metadata={
        "rows": len(df),
        "positive_rate": float(df[C.TARGET].mean()),
        "age_bin_share": float(df["age_bin"].mean()),
        "sex_bin_share": float(df["sex_bin"].mean()),
        "age_x_sex_counts": MetadataValue.md(crosstab.to_markdown()),
    })


# --------------------------------------------------------------------------- step 1: split
@asset(group_name="data_prep", deps=[clean_adult])
def adult_splits() -> MaterializeResult:
    """Fixed stratified 60/20/20 split into train / validation / test."""
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_clean.parquet")

    # Stratify on (y, age_bin, sex_bin): every split keeps the same proportion of each of
    # the 8 combinations, so group-level fairness metrics are comparable across splits.
    strata = df[C.TARGET].astype(str) + df["age_bin"].astype(str) + df["sex_bin"].astype(str)

    train_val, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=strata, random_state=C.SEED,
    )
    # VAL_SIZE is a fraction of the whole data, so rescale it for the remaining 80%.
    val_frac = C.VAL_SIZE / (1 - C.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=strata.loc[train_val.index],
        random_state=C.SEED,
    )

    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        part.to_parquet(split_path(name), index=False)

    # row_id -> split mapping: step 4 will apply it to the *private* data set so that the
    # private classifier is trained/tested on exactly the same people.
    split_ids = pd.concat(
        [pd.DataFrame({"row_id": p["row_id"], "split": n}) for n, p in parts.items()]
    ).sort_values("row_id")
    split_ids.to_parquet(C.PROCESSED_DIR / "split_ids.parquet", index=False)

    summary = pd.DataFrame({
        n: {"rows": len(p), "positive_rate": round(p[C.TARGET].mean(), 4),
            "age_bin_share": round(p["age_bin"].mean(), 4),
            "sex_bin_share": round(p["sex_bin"].mean(), 4)}
        for n, p in parts.items()
    }).T
    return MaterializeResult(metadata={"summary": MetadataValue.md(summary.to_markdown())})
