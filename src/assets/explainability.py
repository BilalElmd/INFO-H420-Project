"""Step 6 -- explainability of the private classifier.

    private_classifiers  ->  confident_wrong  ->  (SHAP explanations, counterfactual: next steps)

"Wrong but highly confident": the private classifier gives a probability of at least
C.CONFIDENCE_THRESHOLD (0.9) to the wrong class. We look for them on the private test set
(declared age / sex, what the model really sees), and keep the real age / sex next to them,
as allowed by the brief, to check later whether the noise is responsible.

Files produced in artifacts/explainability/:
    confident_wrong.csv          one row per (epsilon, confident-but-wrong person)
    confident_wrong_summary.csv  one row per epsilon: counts and flip rates
"""
import joblib
import numpy as np
import pandas as pd
import shap
from dagster import MaterializeResult, MetadataValue, asset

from src import config as C
from src.assets.data_prep import load_splits
from src.assets.privacy import load_private_splits, private_classifiers, private_model_path

OUT_DIR = C.ARTIFACTS_DIR / "explainability"


def private_test_with_real(epsilon: float) -> pd.DataFrame:
    """Private test set (declared age_bin / sex_bin) + the real values in age_bin_real / sex_bin_real."""
    test = load_private_splits(epsilon)["test"]
    real = load_splits()["test"][["row_id"] + C.SENSITIVE]
    test = test.merge(real, on="row_id", suffixes=("", "_real"))
    # flipped = the randomized response changed this person's answer
    test["age_flipped"] = test["age_bin"] != test["age_bin_real"]
    test["sex_flipped"] = test["sex_bin"] != test["sex_bin_real"]
    test["any_flipped"] = test["age_flipped"] | test["sex_flipped"]
    return test


def add_predictions(model, df: pd.DataFrame) -> pd.DataFrame:
    """Probability of >50K, predicted class, confidence (probability of the predicted class)."""
    df = df.copy()
    df["proba"] = model.predict_proba(df[C.FEATURES])[:, 1]
    df["pred"] = (df["proba"] >= 0.5).astype(int)
    df["confidence"] = np.maximum(df["proba"], 1 - df["proba"])
    df["wrong"] = df["pred"] != df[C.TARGET]
    df["confident_wrong"] = df["wrong"] & (df["confidence"] >= C.CONFIDENCE_THRESHOLD)
    # FN: earns >50K but predicted <=50K;  FP: earns <=50K but predicted >50K
    df["error_type"] = np.where(df[C.TARGET] == 1, "FN", "FP")
    return df


# --------------------------------------------------------------------------- step 6.1
@asset(group_name="explainability", deps=[private_classifiers])
def confident_wrong() -> MaterializeResult:
    """Find the confident-but-wrong predictions of the private classifier, for every epsilon."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases, summary = [], []
    for eps in C.EPSILONS:
        model = joblib.load(private_model_path(eps))
        test = add_predictions(model, private_test_with_real(eps))
        cw = test[test["confident_wrong"]]

        keep = ["row_id", C.TARGET, "pred", "proba", "confidence", "error_type",
                "age_bin", "age_bin_real", "sex_bin", "sex_bin_real",
                "age_flipped", "sex_flipped", "any_flipped"] + C.CATEGORICAL + C.NUMERIC
        part = cw[keep].copy()
        part.insert(0, "epsilon", round(eps, 2))
        cases.append(part)

        summary.append({
            "epsilon": round(eps, 2),
            "n_test": len(test),
            "n_wrong": int(test["wrong"].sum()),
            "n_confident_wrong": len(cw),
            "n_FN": int((cw["error_type"] == "FN").sum()),
            "n_FP": int((cw["error_type"] == "FP").sum()),
            # If the noise caused these errors, flipped answers should be over-represented here.
            "flip_rate_confident_wrong": float(cw["any_flipped"].mean()),
            "flip_rate_all_test": float(test["any_flipped"].mean()),
        })

    pd.concat(cases, ignore_index=True).to_csv(OUT_DIR / "confident_wrong.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "confident_wrong_summary.csv", index=False)
    return MaterializeResult(metadata={
        "summary": MetadataValue.md(summary.round(3).to_markdown(index=False)),
    })

# --------------------------------------------------------------------------- step 6.2
def shap_by_feature(model, df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP values of the private classifier, one column per ORIGINAL feature.

    The model works on one-hot columns (e.g. marital-status_Married-civ-spouse). SHAP values
    are additive, so we sum the one-hot columns of a feature to get one value per feature,
    easier to read. Units: log-odds of >50K (the model's internal score before the sigmoid);
    positive = pushes towards >50K, negative = towards <=50K.
    Returns (one row per person, one column per feature) and the base value (average score).
    """
    pre, gbm = model.named_steps["preprocess"], model.named_steps["model"]
    X = pre.transform(df[C.FEATURES])
    explanation = shap.TreeExplainer(gbm)(X)       # exact and fast for tree models

    names = pre.get_feature_names_out()
    owner = [next((c for c in C.CATEGORICAL if n.startswith(c + "_")), n) for n in names]
    values = pd.DataFrame(explanation.values, columns=names, index=df.index)
    values = values.T.groupby(owner).sum().T            # one-hot columns -> original feature
    return values[C.FEATURES], float(np.ravel(explanation.base_values)[0])


@asset(group_name="explainability", deps=[confident_wrong])
def shap_explanations() -> MaterializeResult:
    """Explain the private classifier (epsilon = ln 3) with SHAP: globally, and for every
    confident-but-wrong person."""
    eps = C.XAI_EPSILON
    model = joblib.load(private_model_path(eps))
    test = add_predictions(model, private_test_with_real(eps))
    values, base = shap_by_feature(model, test)
    cw = test["confident_wrong"]

    # Global importance = mean |SHAP| per feature, for everyone and for the confident-wrong.
    importance = pd.DataFrame({
        "all_test": values.abs().mean(),
        "confident_wrong": values[cw].abs().mean(),
    }).sort_values("all_test", ascending=False)
    importance.index.name = "feature"
    importance.to_csv(OUT_DIR / "shap_importance.csv")

    # Local explanations: one row per confident-but-wrong person.
    local = values[cw].copy()
    local.insert(0, "row_id", test.loc[cw, "row_id"])
    local.insert(1, "base_value", base)
    local.insert(2, "proba", test.loc[cw, "proba"])
    local.insert(3, "error_type", test.loc[cw, "error_type"])
    local.to_csv(OUT_DIR / "shap_confident_wrong.csv", index=False)

    # Share of the explanation carried by age and sex, for each confident-wrong person.
    abs_vals = values[cw].abs()
    age_sex_share = (abs_vals[C.SENSITIVE].sum(axis=1) / abs_vals.sum(axis=1))
    return MaterializeResult(metadata={
        "epsilon": round(eps, 2),
        "n_confident_wrong": int(cw.sum()),
        "mean_age_sex_share_confident_wrong": float(age_sex_share.mean()),
        "importance": MetadataValue.md(importance.round(3).to_markdown()),
    })

# --------------------------------------------------------------------------- step 6.3
@asset(group_name="explainability", deps=[confident_wrong])
def noise_counterfactual() -> MaterializeResult:
    """Is the noise responsible? For every person, replace the declared age / sex by the real
    ones and predict again with the same private classifier ("what if they had told the truth?").
    If the noise caused a confident-wrong error, the corrected prediction should become right."""
    cases, summary = [], []
    for eps in C.EPSILONS:
        model = joblib.load(private_model_path(eps))
        test = add_predictions(model, private_test_with_real(eps))

        truthful = test.copy()
        for col in C.SENSITIVE:
            truthful[col] = test[f"{col}_real"]
        test["proba_real"] = model.predict_proba(truthful[C.FEATURES])[:, 1]
        test["pred_real"] = (test["proba_real"] >= 0.5).astype(int)
        test["fixed"] = test["wrong"] & (test["pred_real"] == test[C.TARGET])
        test["proba_change"] = test["proba_real"] - test["proba"]

        cw = test[test["confident_wrong"]]
        flipped_cw = cw[cw["any_flipped"]]
        part = cw[["row_id", "error_type", "any_flipped", "proba", "proba_real", "proba_change", "fixed"]].copy()
        part.insert(0, "epsilon", round(eps, 2))
        cases.append(part)
        summary.append({
            "epsilon": round(eps, 2),
            "n_confident_wrong": len(cw),
            "n_with_flipped_answer": len(flipped_cw),
            "n_fixed_by_real_values": int(cw["fixed"].sum()),
            "mean_abs_proba_change": float(cw["proba_change"].abs().mean()),
            "max_abs_proba_change": float(cw["proba_change"].abs().max()) if len(cw) else 0.0,
            # same test on every wrong prediction, not only the confident ones
            "n_wrong": int(test["wrong"].sum()),
            "n_wrong_fixed_by_real_values": int(test["fixed"].sum()),
        })

    pd.concat(cases, ignore_index=True).to_csv(OUT_DIR / "noise_counterfactual.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "noise_counterfactual_summary.csv", index=False)
    return MaterializeResult(metadata={
        "summary": MetadataValue.md(summary.round(3).to_markdown(index=False)),
    })