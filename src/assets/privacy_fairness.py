"""Step 5 -- privacy + fairness: a fair version of each private classifier.

Same fairness metric and mitigation as step 3 (src/assets/fairness.py):
    metric:     equal opportunity = same true positive rate (TPR) in each Age x Sex group
    mitigation: post-processing, one decision threshold per group (fairlearn
                ThresholdOptimizer), learned on the validation set.
The only difference: the deployer only knows the DECLARED (noisy) age and sex, so the
thresholds are learned and applied with the noisy groups. An auditor then checks the
result with the REAL groups (next asset).
"""
import json

import joblib
import numpy as np
import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset

from src import config as C
from src.assets.data_prep import group_label, load_splits
from src.assets.fairness import by_group_table, fairness_comparison, gaps_table
from src.assets.privacy import load_private_splits, private_classifiers, private_model_path
from src.ml import (fairness_gaps, fit_fair_classifier, predict_fair, prediction_metrics, thresholds_table,)

OUT_DIR = C.ARTIFACTS_DIR / "privacy_fairness"


def private_fair_path(epsilon: float):
    return OUT_DIR / f"private_fair_classifier_eps_{epsilon:.2f}.joblib"


def readable_thresholds(fair) -> pd.DataFrame:
    """One row per group: the threshold(s) used and the average threshold.

    ThresholdOptimizer may mix two thresholds in a group: with probability p0 it uses
    threshold0, otherwise threshold1. The mean threshold p0*t0 + p1*t1 is easier to read.
    """
    t = pd.DataFrame(thresholds_table(fair))
    codes = t.pop("group").str.split(",", expand=True).astype(int)   # "0,1" -> age_bin, sex_bin
    t.insert(0, "group", [group_label(a, s) for a, s in zip(codes[0], codes[1])])
    t["mean_threshold"] = t["p0"] * t["threshold0"] + t["p1"] * t["threshold1"]
    return t


# --------------------------------------------------------------------------- step 5.1
@asset(group_name="privacy_fairness", deps=[private_classifiers])
def private_fair_classifiers() -> MaterializeResult:
    """For every epsilon: per-group thresholds for the private classifier, learned on the
    private validation set with the declared (noisy) age and sex."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tables = []
    for eps in C.EPSILONS:
        val = load_private_splits(eps)["val"]            # noisy age_bin / sex_bin
        model = joblib.load(private_model_path(eps))     # private classifier of step 4
        fair = fit_fair_classifier(model, val[C.FEATURES], val[C.TARGET], val[C.SENSITIVE])
        joblib.dump(fair, private_fair_path(eps))

        t = readable_thresholds(fair)
        t.insert(0, "epsilon", round(eps, 2))
        tables.append(t)

    thresholds = pd.concat(tables, ignore_index=True)
    thresholds.to_csv(OUT_DIR / "private_fair_thresholds.csv", index=False)

    # Overview: mean threshold per group (columns) for every epsilon (rows), plus the
    # thresholds of the step-3 fair classifier (real groups) as a reference.
    overview = thresholds.pivot(index="epsilon", columns="group", values="mean_threshold")
    ref = pd.DataFrame(json.loads((C.ARTIFACTS_DIR / "fairness" / "fair_thresholds.json").read_text()))
    ref["mean_threshold"] = ref["p0"] * ref["threshold0"] + ref["p1"] * ref["threshold1"]
    overview.loc["fair (real groups)"] = ref.set_index("group")["mean_threshold"]

    return MaterializeResult(metadata={
        "mean_thresholds": MetadataValue.md(overview.round(3).to_markdown()),
    })

# --------------------------------------------------------------------------- step 5.2
def audit_one_epsilon(epsilon: float) -> dict:
    """Predictions on the private test set, then fairness measured with the REAL age / sex.

    The private test set has the declared (noisy) age_bin / sex_bin: that is what the
    deployed classifiers see and use (the private+fair one picks its threshold from them).
    The auditor joins the real age_bin / sex_bin back on row_id and measures with those.
    """
    test = load_private_splits(epsilon)["test"]
    real = load_splits()["test"][["row_id"] + C.SENSITIVE]
    test = test.merge(real, on="row_id", suffixes=("", "_real"))   # adds age_bin_real, sex_bin_real

    # Same rows, but with the real sensitive values: used ONLY to measure fairness.
    audit_view = test.copy()
    for col in C.SENSITIVE:
        audit_view[col] = test[f"{col}_real"]

    X, y, noisy_groups = test[C.FEATURES], test[C.TARGET], test[C.SENSITIVE]
    fair = joblib.load(private_fair_path(epsilon))
    preds = {
        "private_classifier": joblib.load(private_model_path(epsilon)).predict(X),
        # thresholds chosen from the DECLARED groups: the deployer knows nothing else
        "private_fair_classifier": predict_fair(fair, X, noisy_groups),
    }

    out = {"by_group": [], "gaps": [], "summary": []}
    for name, pred in preds.items():
        t = by_group_table(y, pred, audit_view)            # per REAL group
        t.insert(0, "model", name)
        t.insert(1, "epsilon", round(epsilon, 2))
        out["by_group"].append(t)

        gaps = {g: fairness_gaps(y, pred, audit_view[cols]) for g, cols in C.FAIRNESS_GROUPINGS.items()}
        g = gaps_table(gaps)
        g.insert(0, "model", name)
        g.insert(1, "epsilon", round(epsilon, 2))
        out["gaps"].append(g)

        perf = prediction_metrics(y, pred)
        out["summary"].append({
            "model": name, "epsilon": round(epsilon, 2),
            "accuracy": perf["accuracy"], "balanced_accuracy": perf["balanced_accuracy"],
            "f1": perf["f1"],
            "TPR_gap_age_x_sex": gaps["age_x_sex"]["TPR_gap"],          # auditor, real groups
            "TPR_gap_age": gaps["age"]["TPR_gap"],
            "TPR_gap_sex": gaps["sex"]["TPR_gap"],
            # What the deployer would believe if it measured with the declared groups.
            "TPR_gap_age_x_sex_declared": fairness_gaps(y, pred, noisy_groups)["TPR_gap"],
        })

    # The fair classifiers randomise between two thresholds for some people: like step 3,
    # also report the real-group gap averaged over 20 random seeds.
    seed_gaps = [fairness_gaps(y, predict_fair(fair, X, noisy_groups, random_state=r),
                               audit_view[C.SENSITIVE])["TPR_gap"] for r in range(20)]
    out["summary"][-1]["TPR_gap_age_x_sex_mean_20_seeds"] = float(np.mean(seed_gaps))
    return out


def step3_reference() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """The classifier and fair classifier of step 3 (real groups), in the same format."""
    src = C.ARTIFACTS_DIR / "fairness"
    by_group = pd.read_parquet(src / "comparison_by_group.parquet")
    gaps = pd.read_parquet(src / "comparison_gaps.parquet")
    by_group.insert(1, "epsilon", np.nan)        # no privacy
    gaps.insert(1, "epsilon", np.nan)
    comp = json.loads((src / "comparison.json").read_text())
    summary = []
    for name, v in comp.items():
        summary.append({
            "model": name, "epsilon": np.nan,
            "accuracy": v["performance"]["accuracy"],
            "balanced_accuracy": v["performance"]["balanced_accuracy"],
            "f1": v["performance"]["f1"],
            "TPR_gap_age_x_sex": v["gaps"]["age_x_sex"]["TPR_gap"],
            "TPR_gap_age": v["gaps"]["age"]["TPR_gap"],
            "TPR_gap_sex": v["gaps"]["sex"]["TPR_gap"],
            "TPR_gap_age_x_sex_declared": v["gaps"]["age_x_sex"]["TPR_gap"],  # real = declared
            "TPR_gap_age_x_sex_mean_20_seeds": v.get("TPR_gap_age_x_sex_mean_20_seeds", np.nan),
        })
    return by_group, gaps, summary


@asset(group_name="privacy_fairness", deps=[private_fair_classifiers, fairness_comparison])
def privacy_fairness_audit() -> MaterializeResult:
    """Auditor view: fairness of the private and private+fair classifiers, measured with the
    REAL age / sex, next to the classifier and fair classifier of step 3."""
    ref_by_group, ref_gaps, summary = step3_reference()
    by_group, gaps = [ref_by_group], [ref_gaps]
    for eps in C.EPSILONS:
        res = audit_one_epsilon(eps)
        by_group += res["by_group"]
        gaps += res["gaps"]
        summary += res["summary"]

    pd.concat(by_group, ignore_index=True).to_parquet(OUT_DIR / "comparison_by_group.parquet", index=False)
    pd.concat(gaps, ignore_index=True).to_parquet(OUT_DIR / "comparison_gaps.parquet", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "audit_summary.csv", index=False)

    show = summary[["model", "epsilon", "accuracy", "TPR_gap_age_x_sex",
                    "TPR_gap_age_x_sex_declared", "TPR_gap_age", "TPR_gap_sex"]]
    return MaterializeResult(metadata={
        "audit_summary": MetadataValue.md(show.round(3).to_markdown(index=False)),
    })