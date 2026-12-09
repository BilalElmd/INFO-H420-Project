"""Step 3 -- group fairness of the classifier, and the fair classifier.

    baseline_classifier  ->  baseline_fairness  ----------------\
                         ->  fair_classifier    ->  fairness_comparison

Metric: equal opportunity (same TPR in each Age x Sex group).
Mitigation: post-processing, one threshold per group (fairlearn ThresholdOptimizer),
learned on the validation set. Everything is measured on the test set.

Files produced in artifacts/fairness/:
    baseline_by_group.parquet   per-group metrics of the classifier (3 groupings)
    fair_classifier.joblib      the fitted ThresholdOptimizer (wraps the step-1 model)
    fair_thresholds.json        the learned per-group thresholds, human-readable
    comparison_by_group.parquet per-group metrics, classifier vs fair classifier
    comparison.json             overall performance + fairness gaps of both classifiers
"""
import json

import joblib
import numpy as np
import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset

from src import config as C
from src.assets.baseline import MODEL_PATH, baseline_classifier
from src.assets.data_prep import load_splits
from src.ml import (
    bootstrap_tpr_gap, fairness_gaps, fit_fair_classifier, group_metrics, predict_fair,
    prediction_metrics, thresholds_table,
)

OUT_DIR = C.ARTIFACTS_DIR / "fairness"
FAIR_MODEL_PATH = OUT_DIR / "fair_classifier.joblib"


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2))


def by_group_table(y, pred, df: pd.DataFrame) -> pd.DataFrame:
    """Per-group metrics for every grouping of C.FAIRNESS_GROUPINGS, in one long table."""
    tables = []
    for grouping, cols in C.FAIRNESS_GROUPINGS.items():
        t = group_metrics(y, pred, df[cols]).by_group.reset_index()
        t.insert(0, "grouping", grouping)
        tables.append(t)
    # age_bin / sex_bin are NaN in the rows of groupings that do not use them.
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------------------------------- assessment
@asset(group_name="fairness", deps=[baseline_classifier])
def baseline_fairness() -> MaterializeResult:
    """How fair is the step-1 classifier? Per-group metrics on the test set."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test = load_splits()["test"]
    pred = joblib.load(MODEL_PATH).predict(test[C.FEATURES])

    table = by_group_table(test[C.TARGET], pred, test)
    table.to_parquet(OUT_DIR / "baseline_by_group.parquet", index=False)

    gaps = {g: fairness_gaps(test[C.TARGET], pred, test[cols])
            for g, cols in C.FAIRNESS_GROUPINGS.items()}
    return MaterializeResult(metadata={
        "TPR_gap_age_x_sex": gaps["age_x_sex"]["TPR_gap"],
        "gaps": MetadataValue.json(gaps),
        "by_group": MetadataValue.md(table.round(3).to_markdown(index=False)),
    })


# --------------------------------------------------------------------------- mitigation
@asset(group_name="fairness", deps=[baseline_classifier])
def fair_classifier() -> MaterializeResult:
    """Learn per-group thresholds on the validation set (the step-1 model is unchanged)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val = load_splits()["val"]
    model = joblib.load(MODEL_PATH)

    fair = fit_fair_classifier(model, val[C.FEATURES], val[C.TARGET], val[C.SENSITIVE])
    joblib.dump(fair, FAIR_MODEL_PATH)
    thresholds = thresholds_table(fair)
    write_json(thresholds, OUT_DIR / "fair_thresholds.json")

    # Sanity check on the data the thresholds were fitted on: the gap should be ~0 here.
    pred_val = predict_fair(fair, val[C.FEATURES], val[C.SENSITIVE])
    val_gap = fairness_gaps(val[C.TARGET], pred_val, val[C.SENSITIVE])["TPR_gap"]
    return MaterializeResult(metadata={
        "val_TPR_gap_age_x_sex": val_gap,
        "thresholds": MetadataValue.md(pd.DataFrame(thresholds).round(3).to_markdown(index=False)),
    })


# --------------------------------------------------------------------------- comparison
@asset(group_name="fairness", deps=[baseline_fairness, fair_classifier])
def fairness_comparison() -> MaterializeResult:
    """Classifier vs fair classifier on the test set: performance and fairness."""
    test = load_splits()["test"]
    X, y, s = test[C.FEATURES], test[C.TARGET], test[C.SENSITIVE]
    preds = {
        "classifier": joblib.load(MODEL_PATH).predict(X),
        "fair_classifier": predict_fair(joblib.load(FAIR_MODEL_PATH), X, s),
    }

    tables, summary = [], {}
    for name, pred in preds.items():
        t = by_group_table(y, pred, test)
        t.insert(0, "model", name)
        tables.append(t)
        summary[name] = {
            "performance": prediction_metrics(y, pred),
            "gaps": {g: fairness_gaps(y, pred, test[cols])
                     for g, cols in C.FAIRNESS_GROUPINGS.items()},
            "TPR_gap_age_x_sex_95ci": bootstrap_tpr_gap(y, pred, s),
        }

    # The fair classifier randomises between two thresholds for some people: its gap
    # depends a little on the random seed, so we also report the average over 20 seeds.
    fair = joblib.load(FAIR_MODEL_PATH)
    seed_gaps = [fairness_gaps(y, predict_fair(fair, X, s, random_state=r), s)["TPR_gap"]
                 for r in range(20)]
    summary["fair_classifier"]["TPR_gap_age_x_sex_mean_20_seeds"] = float(np.mean(seed_gaps))

    pd.concat(tables, ignore_index=True).to_parquet(
        OUT_DIR / "comparison_by_group.parquet", index=False)
    write_json(summary, OUT_DIR / "comparison.json")

    rows = {name: {
        "accuracy": v["performance"]["accuracy"],
        "balanced_accuracy": v["performance"]["balanced_accuracy"],
        "TPR_gap (age x sex)": v["gaps"]["age_x_sex"]["TPR_gap"],
        "TPR_gap 95% CI": str(np.round(v["TPR_gap_age_x_sex_95ci"], 3).tolist()),
        "TPR_gap (age)": v["gaps"]["age"]["TPR_gap"],
        "TPR_gap (sex)": v["gaps"]["sex"]["TPR_gap"],
        "selection_rate_gap (age x sex)": v["gaps"]["age_x_sex"]["selection_rate_gap"],
    } for name, v in summary.items()}
    return MaterializeResult(metadata={
        "summary": MetadataValue.md(pd.DataFrame(rows).round(3).to_markdown()),
    })
