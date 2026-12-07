"""Step 1 -- "the classifier" (baseline).

    adult_splits  ->  baseline_classifier  ->  baseline_test_metrics

Files produced in artifacts/baseline/:
    model.joblib           the fitted sklearn Pipeline (preprocessing + model)
    model_selection.json   validation score of every hyper-parameter combination
    test_metrics.json      performance on the test set

Step 2 (energy / SCI measurement) will be added to this file later.
"""
import json

import joblib
import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset

from pipeline import config as C
from pipeline.assets.data_prep import adult_splits, load_splits
from pipeline.ml import evaluate, train_classifier

OUT_DIR = C.ARTIFACTS_DIR / "baseline"
MODEL_PATH = OUT_DIR / "model.joblib"


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2))


@asset(group_name="baseline", deps=[adult_splits])
def baseline_classifier() -> MaterializeResult:
    """Train the classifier on train, choose hyper-parameters on validation."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()

    model, search = train_classifier(splits["train"], splits["val"])
    joblib.dump(model, MODEL_PATH)
    write_json(search, OUT_DIR / "model_selection.json")

    best = max(search, key=lambda r: r["val_roc_auc"])
    return MaterializeResult(metadata={
        "best_params": MetadataValue.json(
            {k: best[k] for k in ("learning_rate", "max_leaf_nodes")}),
        "val_roc_auc": best["val_roc_auc"],
        "grid": MetadataValue.md(pd.DataFrame(search).round(4).to_markdown(index=False)),
    })


@asset(group_name="baseline", deps=[baseline_classifier])
def baseline_test_metrics() -> MaterializeResult:
    """Measure the classifier on the held-out test set (used only once, here)."""
    model = joblib.load(MODEL_PATH)
    metrics = evaluate(model, load_splits()["test"])
    write_json(metrics, OUT_DIR / "test_metrics.json")

    return MaterializeResult(metadata={
        k: float(v) for k, v in metrics.items() if isinstance(v, float)
    } | {"confusion_matrix": MetadataValue.json(metrics["confusion_matrix"])})
