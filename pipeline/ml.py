"""Model building, selection and evaluation, shared by every classifier of the project.

The baseline (step 1) and the private classifier (step 4) must be trained "in the same
manner": they both call train_classifier() below, only the input data differs.
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from pipeline import config as C

# Small hyper-parameter grid, chosen on the validation set (never on the test set).
PARAM_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_leaf_nodes": [15, 31, 63],
}


def build_pipeline(learning_rate: float = 0.1, max_leaf_nodes: int = 31) -> Pipeline:
    """One-hot encode categoricals, pass numbers through, then gradient boosting.

    Trees do not need feature scaling, so numeric columns are left as they are.
    One-hot (instead of HGB's native categorical support) keeps one column per
    category, which makes the SHAP explanations of step 6 easier to read.
    """
    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL)],
        remainder="passthrough",          # NUMERIC + SENSITIVE (already 0/1)
        verbose_feature_names_out=False,
    )
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=200,
        early_stopping=False,  # early stopping uses a random internal split -> less reproducible
        random_state=C.SEED,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(model: Pipeline, df: pd.DataFrame) -> dict:
    """Standard binary-classification metrics at the default 0.5 threshold."""
    X, y = df[C.FEATURES], df[C.TARGET]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        # Reference point: always predicting the majority class "<=50K".
        "majority_class_accuracy": float(1 - y.mean()),
    }


def train_classifier(train: pd.DataFrame, val: pd.DataFrame) -> tuple[Pipeline, list[dict]]:
    """Grid search on the validation set, then return the best model (fit on train only).

    We do not refit on train+val: the validation set stays untouched by training so
    later steps (e.g. fairness post-processing) can still use it for tuning.
    """
    results = []
    best_model, best_auc = None, -np.inf
    for lr, leaves in product(PARAM_GRID["learning_rate"], PARAM_GRID["max_leaf_nodes"]):
        model = build_pipeline(lr, leaves).fit(train[C.FEATURES], train[C.TARGET])
        val_metrics = evaluate(model, val)
        results.append({"learning_rate": lr, "max_leaf_nodes": leaves,
                        "val_roc_auc": val_metrics["roc_auc"],
                        "val_accuracy": val_metrics["accuracy"]})
        if val_metrics["roc_auc"] > best_auc:
            best_model, best_auc = model, val_metrics["roc_auc"]
    return best_model, results
