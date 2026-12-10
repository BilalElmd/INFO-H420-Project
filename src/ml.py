"""Model building, selection and evaluation, shared by every classifier of the project.

The baseline (step 1) and the private classifier (step 4) must be trained "in the same
manner": they both call train_classifier() below, only the input data differs.
Likewise the fair (step 3) and private+fair (step 5) classifiers both use the fairness
helpers at the bottom of this file.
"""
from itertools import product

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame, false_positive_rate, selection_rate, true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config as C

# Small hyper-parameter grid, chosen on the validation set (never on the test set).
PARAM_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_leaf_nodes": [15, 31, 63],
}


def build_pipeline(learning_rate: float = 0.1, max_leaf_nodes: int = 31,
                   features: list[str] = C.FEATURES) -> Pipeline:
    """One-hot encode categoricals, pass numbers through, then gradient boosting.

    Trees do not need feature scaling, so numeric columns are left as they are.
    One-hot (instead of HGB's native categorical support) keeps one column per
    category, which makes the SHAP explanations of step 6 easier to read.

    `features` is only changed by the step-8 exploration (e.g. a model that does not
    see age and sex): the one-hot encoder then only gets the categoricals that are kept.
    """
    categorical = [col for col in C.CATEGORICAL if col in features]
    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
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


def prediction_metrics(y, pred) -> dict:
    """Metrics that only need the 0/1 predictions (works for every classifier)."""
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        # Reference point: always predicting the majority class "<=50K".
        "majority_class_accuracy": float(1 - np.mean(y)),
    }


def evaluate(model: Pipeline, df: pd.DataFrame, features: list[str] = C.FEATURES,
             target: str = C.TARGET) -> dict:
    """Standard binary-classification metrics at the default 0.5 threshold, + ROC AUC."""
    X, y = df[features], df[target]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return prediction_metrics(y, pred) | {"roc_auc": roc_auc_score(y, proba)}


def train_classifier(train: pd.DataFrame, val: pd.DataFrame,
                     features: list[str] = C.FEATURES,
                     target: str = C.TARGET) -> tuple[Pipeline, list[dict]]:
    """Grid search on the validation set, then return the best model (fit on train only).

    We do not refit on train+val: the validation set stays untouched by training so
    later steps (e.g. fairness post-processing) can still use it for tuning.

    Steps 1-6 keep the defaults. Step 8 changes `features` (models that do not see age /
    sex) and `target` (models that guess sex or age from the other columns), so that
    every model of the project is still built and selected in exactly the same way.
    """
    results = []
    best_model, best_auc = None, -np.inf
    for lr, leaves in product(PARAM_GRID["learning_rate"], PARAM_GRID["max_leaf_nodes"]):
        model = build_pipeline(lr, leaves, features).fit(train[features], train[target])
        val_metrics = evaluate(model, val, features, target)
        results.append({"learning_rate": lr, "max_leaf_nodes": leaves,
                        "val_roc_auc": val_metrics["roc_auc"],
                        "val_accuracy": val_metrics["accuracy"]})
        if val_metrics["roc_auc"] > best_auc:
            best_model, best_auc = model, val_metrics["roc_auc"]
    return best_model, results


# =========================================================================== fairness
# Used by step 3 (fair classifier) and step 5 (private+fair classifier). The sensitive
# attributes are always passed *separately* from the features: in step 5 the model and the
# thresholds see the noisy values, while the auditor measures fairness with the real ones.

def fit_fair_classifier(model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series,
                        sensitive_val: pd.DataFrame) -> ThresholdOptimizer:
    """Post-processing: learn one decision threshold per group on the validation set.

    prefit=True: the step-1 model is NOT retrained, only its scores (predict_proba) are
    thresholded differently per group so that every group gets the same TPR.
    """
    fair = ThresholdOptimizer(
        estimator=model,
        constraints=C.FAIRNESS_CONSTRAINT,
        objective=C.FAIRNESS_OBJECTIVE,
        prefit=True,
        predict_method="predict_proba",
    )
    return fair.fit(X_val, y_val, sensitive_features=sensitive_val)


def predict_fair(fair: ThresholdOptimizer, X: pd.DataFrame, sensitive: pd.DataFrame,
                 random_state: int = C.SEED) -> np.ndarray:
    """ThresholdOptimizer may randomise between two thresholds for some people (to hit the
    exact target TPR), so a random_state is needed to make predictions reproducible."""
    return np.asarray(fair.predict(X, sensitive_features=sensitive, random_state=random_state))


def thresholds_table(fair: ThresholdOptimizer) -> list[dict]:
    """Human-readable version of the learned rule: for each group, with probability p0 use
    threshold0, otherwise threshold1 (score > threshold -> predict >50K)."""
    rows = []
    for group, rule in fair.interpolated_thresholder_.interpolation_dict.items():
        rows.append({
            "group": str(group),
            "p0": float(rule["p0"]), "threshold0": float(rule["operation0"].threshold),
            "p1": float(rule["p1"]), "threshold1": float(rule["operation1"].threshold),
        })
    return rows


GROUP_METRICS = {
    "n": lambda y, p: len(y),
    "base_rate": lambda y, p: np.mean(y),      # real share of >50K in the group
    "selection_rate": selection_rate,           # predicted share of >50K (demographic parity)
    "TPR": true_positive_rate,                  # equal opportunity (our chosen metric)
    "FPR": false_positive_rate,
    "accuracy": accuracy_score,
}


def group_metrics(y, pred, sensitive: pd.DataFrame) -> MetricFrame:
    """All per-group metrics at once (a groupby on the sensitive columns)."""
    return MetricFrame(metrics=GROUP_METRICS, y_true=y, y_pred=pred,
                       sensitive_features=sensitive)


def fairness_gaps(y, pred, sensitive: pd.DataFrame) -> dict:
    """Summary of a MetricFrame: best group minus worst group (0 = perfectly fair)."""
    mf = group_metrics(y, pred, sensitive)
    rates = mf.by_group["selection_rate"]
    return {
        "TPR_gap": float(mf.difference()["TPR"]),               # equal opportunity
        "FPR_gap": float(mf.difference()["FPR"]),
        "selection_rate_gap": float(mf.difference()["selection_rate"]),  # demographic parity
        "selection_rate_ratio": float(rates.min() / rates.max()),        # "80% rule"
    }


def bootstrap_tpr_gap(y, pred, sensitive: pd.DataFrame, n_boot: int = C.N_BOOTSTRAP) -> list:
    """95% confidence interval of the TPR gap: resample the people with replacement and
    recompute the gap many times. Wide interval = small groups = noisy estimate."""
    rng = np.random.default_rng(C.SEED)
    y, pred, sensitive = np.asarray(y), np.asarray(pred), sensitive.reset_index(drop=True)
    gaps = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        mf = MetricFrame(metrics=true_positive_rate, y_true=y[idx], y_pred=pred[idx],
                         sensitive_features=sensitive.iloc[idx])
        gaps.append(mf.difference())
    return [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]
