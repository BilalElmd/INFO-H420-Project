"""Step 8 -- free exploration: responsible-AI insights found by playing with the data.

Each asset answers one question and saves small tidy tables in artifacts/exploration/.
The Streamlit page app/views/exploration.py ("8. Free exploration") reads them and tells the story.

    raw_adult            ->  data_audit                 Is the data what we think it is?
    clean_adult          ->  sex_gap_by_marital_status  Where does the women / men gap in >50K come from?
    adult_splits         ->  proxy_strength             Can sex and age be guessed from the other columns?

Files produced in artifacts/exploration/ (plain pandas, readable labels next to the codes):
    data_quality.parquet         issue, column, value, next_value, n, share, positive_rate
    representation.parquet       attribute, group, n, share, weighted_share, positive_rate,
                                 weighted_positive_rate (weights = fnlwgt, the census weight)
    sex_gap_by_marital.parquet   marital_status, sex_bin, sex, n, share_of_sex, positive_rate
    sex_gap.json                 raw gap and gap after giving women the men's marital-status mix
    proxy_features.parquet       sensitive, attribute, feature, roc_auc (one column alone)
    proxy_models.parquet         sensitive, attribute, roc_auc, accuracy (all other columns together)
"""
import numpy as np
import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset
from sklearn.metrics import roc_auc_score

from src import config as C
from src.assets.data_prep import adult_splits, clean_adult, load_splits, raw_adult
from src.assets.fairness import write_json
from src.ml import evaluate, train_classifier

OUT_DIR = C.ARTIFACTS_DIR / "exploration"

# Every model input except the two sensitive attributes.
OTHER_FEATURES = [f for f in C.FEATURES if f not in C.SENSITIVE]
# Readable names of the sensitive columns, used in every saved table.
ATTRIBUTE_NAMES = {"age_bin": f"age (>={C.AGE_THRESHOLD})", "sex_bin": "sex"}


def load_raw() -> pd.DataFrame:
    """Raw table (exact age, sex as text, fnlwgt, missing values as NaN) + the 0/1 target."""
    raw = pd.read_parquet(C.PROCESSED_DIR / "adult_raw.parquet")
    raw[C.TARGET] = (raw["income"].str.rstrip(".") == ">50K").astype(int)
    return raw


def md(df: pd.DataFrame) -> MetadataValue:
    """Small table shown in the Dagster UI."""
    return MetadataValue.md(df.round(3).to_markdown(index=False))


# =========================================================================== 1. data audit
@asset(group_name="exploration", deps=[raw_adult])
def data_audit() -> MaterializeResult:
    """Data quality problems and who is (not) represented in the data."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()

    def issue(name, column, mask, value=None, next_value=None):
        return {"issue": name, "column": column, "value": value, "next_value": next_value,
                "n": int(mask.sum()), "share": float(mask.mean()),
                "positive_rate": float(raw.loc[mask, C.TARGET].mean()) if mask.any() else np.nan}

    issues = [
        # Same answers on every column: the same person twice, or two people we cannot tell apart.
        issue("duplicate row", "all", raw.drop(columns="row_id").duplicated()),
        # relationship and sex contradict each other: a data-entry error in one of the two.
        issue("husband recorded as female", "relationship / sex",
              (raw["relationship"] == "Husband") & (raw["sex"] == "Female")),
        issue("wife recorded as male", "relationship / sex",
              (raw["relationship"] == "Wife") & (raw["sex"] == "Male")),
    ]
    # Top-coding: the census replaces every value above a cap by the cap itself, to protect
    # the privacy of extreme people (and it hides their real value from us). A cap shows up
    # as a maximum far above the next value, shared by many people.
    for col in ["capital-gain", "age", "hours-per-week"]:
        values = np.sort(raw[col].unique())
        issues.append(issue("top-coded value (maximum)", col, raw[col] == values[-1],
                            value=float(values[-1]), next_value=float(values[-2])))
    quality = pd.DataFrame(issues)
    quality.to_parquet(OUT_DIR / "data_quality.parquet", index=False)

    # Representation. fnlwgt = how many people of the US population each row stands for.
    # If weighted and unweighted numbers agree, dropping fnlwgt in step 1 changed nothing.
    raw["country"] = np.select(
        [raw["native-country"] == "United-States", raw["native-country"].isna()],
        ["United-States", "Missing"], "other countries")
    raw["everyone"] = "everyone"
    rows = []
    for attribute in ["everyone", "sex", "race", "country"]:
        for group, g in raw.groupby(attribute):
            rows.append({
                "attribute": attribute, "group": group, "n": len(g),
                "share": len(g) / len(raw),
                "weighted_share": g["fnlwgt"].sum() / raw["fnlwgt"].sum(),
                "positive_rate": g[C.TARGET].mean(),
                "weighted_positive_rate": np.average(g[C.TARGET], weights=g["fnlwgt"]),
            })
    representation = pd.DataFrame(rows)
    representation.to_parquet(OUT_DIR / "representation.parquet", index=False)

    return MaterializeResult(metadata={
        "quality": md(quality), "representation": md(representation),
    })


# =========================================================================== 2. sex gap
@asset(group_name="exploration", deps=[clean_adult])
def sex_gap_by_marital_status() -> MaterializeResult:
    """Share of >50K for women and men, inside each marital status.

    Overall, men are ~3x more often >50K than women. If the gap mostly disappears inside each
    marital status, the overall gap comes from the *mix*: most men in the data are married,
    most women are not (a composition effect, the mechanism behind Simpson's paradox).
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_clean.parquet")

    table = (df.groupby(["marital-status", "sex_bin"])
               .agg(n=(C.TARGET, "size"), positive_rate=(C.TARGET, "mean"))
               .reset_index()
               .rename(columns={"marital-status": "marital_status"}))
    table["share_of_sex"] = table["n"] / table.groupby("sex_bin")["n"].transform("sum")
    table.insert(2, "sex", table["sex_bin"].map(C.SEX_LABELS))
    table.to_parquet(OUT_DIR / "sex_gap_by_marital.parquet", index=False)

    # Direct standardisation: what would the women's >50K rate be if they had the same
    # marital-status mix as the men (same rate inside each status, men's shares as weights)?
    wide = table.pivot(index="marital_status", columns="sex_bin")
    rate_w, rate_m = wide["positive_rate"][0], wide["positive_rate"][1]
    mix_w, mix_m = wide["share_of_sex"][0], wide["share_of_sex"][1]
    women, men = float((rate_w * mix_w).sum()), float((rate_m * mix_m).sum())
    women_with_men_mix = float((rate_w * mix_m).sum())
    married = "Married-civ-spouse"
    summary = {
        "positive_rate_women": women,
        "positive_rate_men": men,
        "gap": men - women,
        "positive_rate_women_with_men_marital_mix": women_with_men_mix,
        "gap_with_same_marital_mix": men - women_with_men_mix,
        "share_married_women": float(mix_w[married]),
        "share_married_men": float(mix_m[married]),
        "positive_rate_married_women": float(rate_w[married]),
        "positive_rate_married_men": float(rate_m[married]),
    }
    write_json(summary, OUT_DIR / "sex_gap.json")
    return MaterializeResult(metadata={
        "by_marital_status": md(table), "summary": MetadataValue.json(summary),
    })


# =========================================================================== 3. proxies
@asset(group_name="exploration", deps=[adult_splits])
def proxy_strength() -> MaterializeResult:
    """How well can sex and age be guessed from the other model inputs (on the test set)?

    AUC 0.5 = the column says nothing about the attribute, 1 = it gives it away.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    train, val, test = splits["train"], splits["val"], splits["test"]

    per_feature, models = [], []
    for sensitive in C.SENSITIVE:
        # One column alone: the best guess for a person is the share of men (or of older
        # people) among the training people who have the same value in that column.
        for col in OTHER_FEATURES:
            share = train.groupby(col)[sensitive].mean()
            score = test[col].map(share).fillna(train[sensitive].mean())  # unseen value
            per_feature.append({"sensitive": sensitive, "attribute": ATTRIBUTE_NAMES[sensitive],
                                "feature": col, "roc_auc": roc_auc_score(test[sensitive], score)})

        # All the other columns together, with the same model and selection as the classifier.
        model, _ = train_classifier(train, val, features=OTHER_FEATURES, target=sensitive)
        m = evaluate(model, test, OTHER_FEATURES, sensitive)
        models.append({"sensitive": sensitive, "attribute": ATTRIBUTE_NAMES[sensitive],
                       "roc_auc": m["roc_auc"], "accuracy": m["accuracy"]})

    per_feature = pd.DataFrame(per_feature).sort_values(["sensitive", "roc_auc"],
                                                        ascending=[True, False])
    models = pd.DataFrame(models)
    per_feature.to_parquet(OUT_DIR / "proxy_features.parquet", index=False)
    models.to_parquet(OUT_DIR / "proxy_models.parquet", index=False)
    return MaterializeResult(metadata={"all_columns": md(models), "one_column": md(per_feature)})
