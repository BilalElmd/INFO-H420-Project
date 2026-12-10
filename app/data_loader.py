"""Read the pipeline's artifacts (never retrain, never invent a number).

Every reader is wrapped in @st.cache_data: files are read once per server process, so
switching tabs or moving a slider costs no disk access. A missing file returns None and
the view shows an empty state instead of crashing (e.g. step 5 not materialised yet).

Paths and fixed choices come from src/config.py, the same module the pipeline uses.
"""
import json
import math

import numpy as np
import pandas as pd
import streamlit as st

from src import config as C

A = C.ARTIFACTS_DIR
HOURS_PER_YEAR = 365 * 24


def _json(path):
    return json.loads(path.read_text()) if path.exists() else None


def _parquet(path):
    return pd.read_parquet(path) if path.exists() else None


def _csv(path):
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------- step status
STEPS = [
    (1, "Classification", A / "baseline" / "test_metrics.json"),
    (2, "Sustainability", A / "sustainability" / "sci.json"),
    (3, "Fairness", A / "fairness" / "comparison.json"),
    (4, "Privacy", A / "privacy" / "private_classifier_metrics.csv"),
    (5, "Privacy and Fairness", A / "privacy_fairness"),
    (6, "Explainability", A / "explainability"),
    (7, "Explainability and LLMs", A / "llm"),
    (8, "Free exploration", A / "exploration" / "sex_gap.json"),
]


@st.cache_data(show_spinner=False)
def step_status() -> list[dict]:
    """Which steps have produced artifacts. A directory counts only if it holds files."""
    out = []
    for number, name, path in STEPS:
        done = path.is_file() or (path.is_dir() and any(path.iterdir()))
        out.append({"step": number, "name": name, "done": done})
    return out


# --------------------------------------------------------------------------- step 1
@st.cache_data(show_spinner=False)
def baseline_metrics() -> dict | None:
    return _json(A / "baseline" / "test_metrics.json")


@st.cache_data(show_spinner=False)
def model_selection() -> pd.DataFrame | None:
    """Grid search of step 1: one row per (learning_rate, max_leaf_nodes) with val ROC AUC / accuracy."""
    path = A / "baseline" / "model_selection.json"
    return pd.DataFrame(_json(path)) if path.exists() else None


@st.cache_data(show_spinner=False)
def missing_values() -> pd.DataFrame | None:
    """Columns with '?' values and the >50K rate with / without them (step 1 choice)."""
    return _parquet(A / "data_prep" / "missing_values.parquet")


@st.cache_data(show_spinner=False)
def age_sex_counts() -> pd.DataFrame | None:
    return _parquet(A / "data_prep" / "age_sex_crosstab.parquet")


@st.cache_data(show_spinner=False)
def split_summary() -> pd.DataFrame | None:
    return _parquet(A / "data_prep" / "split_summary.parquet")


# --------------------------------------------------------------------------- step 2
@st.cache_data(show_spinner=False)
def sci() -> dict | None:
    return _json(A / "sustainability" / "sci.json")


@st.cache_data(show_spinner=False)
def energy() -> dict | None:
    return _json(A / "sustainability" / "energy.json")


@st.cache_data(show_spinner=False)
def carbon_aware() -> dict | None:
    return _json(A / "sustainability" / "carbon_aware.json")


@st.cache_data(show_spinner=False)
def locations() -> pd.DataFrame | None:
    return _parquet(A / "sustainability" / "location.parquet")


@st.cache_data(show_spinner=False)
def time_profile() -> pd.DataFrame | None:
    return _parquet(A / "sustainability" / "time_profile.parquet")


@st.cache_data(show_spinner=False)
def if_summary() -> dict | None:
    """SCI scores and carbon-aware results as computed by the GSF Impact Framework (if_sci)."""
    return _json(A / "sustainability" / "if_summary.json")


@st.cache_data(show_spinner=False)
def if_check() -> pd.DataFrame | None:
    """Impact Framework vs pandas, one row per quantity (columns pandas, impact_framework, rel_diff)."""
    return _parquet(A / "sustainability" / "if_check.parquet")


def training_sci(energy_kwh: float, duration_s: float, intensity: float,
                 lifetime_years: float, embodied_kg: float,
                 resource_share: float = C.RESOURCE_SHARE) -> dict:
    """SCI of one training run, same formula as src/assets/sustainability.py.

    operational = E * I ;  embodied M = TE * (TiR / EL) * (RR / ToR)
    Recomputed here only so the simulator can vary I and EL live.
    """
    operational = energy_kwh * intensity
    embodied = embodied_kg * 1000 * (duration_s / 3600) / (lifetime_years * HOURS_PER_YEAR) * resource_share
    return {"operational_g": operational, "embodied_g": embodied, "sci_g": operational + embodied}


# --------------------------------------------------------------------------- step 3
@st.cache_data(show_spinner=False)
def fairness_comparison() -> dict | None:
    return _json(A / "fairness" / "comparison.json")


@st.cache_data(show_spinner=False)
def fairness_by_group() -> pd.DataFrame | None:
    return _parquet(A / "fairness" / "comparison_by_group.parquet")


@st.cache_data(show_spinner=False)
def fairness_gaps() -> pd.DataFrame | None:
    return _parquet(A / "fairness" / "comparison_gaps.parquet")


@st.cache_data(show_spinner=False)
def fair_thresholds() -> pd.DataFrame | None:
    return _parquet(A / "fairness" / "fair_thresholds.parquet")


# --------------------------------------------------------------------------- step 4
@st.cache_data(show_spinner=False)
def private_metrics() -> pd.DataFrame | None:
    return _csv(A / "privacy" / "private_classifier_metrics.csv")


@st.cache_data(show_spinner=False)
def crosstab_estimation() -> pd.DataFrame | None:
    """One row per (epsilon, repetition, age_bin, sex_bin): true / noisy / estimated counts."""
    df = _csv(A / "privacy" / "crosstab_estimation.csv")
    if df is None:
        return None
    df["group"] = df["age_bin"].map(C.AGE_LABELS) + " " + df["sex_bin"].map(C.SEX_LABELS)
    return df


@st.cache_data(show_spinner=False)
def true_crosstab() -> pd.DataFrame | None:
    """Real Age x Sex counts: rows age_bin (0/1), columns sex_bin ("0"/"1" as read from CSV)."""
    path = A / "privacy" / "true_crosstab.csv"
    return pd.read_csv(path, index_col="age_bin") if path.exists() else None


@st.cache_data(show_spinner=False)
def crosstab_summary() -> pd.DataFrame | None:
    """One row per epsilon: abs_error, rel_error (fraction), noisy_abs_error, averaged by
    privacy.py over the 4 cells and the LDP_REPETITIONS draws."""
    return _csv(A / "privacy" / "crosstab_error_summary.csv")


@st.cache_data(show_spinner=False)
def flipped_sample(eps: float) -> dict | None:
    """Compare the private data set of one epsilon with the real data, person by person.

    The private parquet files live in data/processed/private/ (asset private_datasets, seed 42);
    only age_bin and sex_bin differ from adult_clean.parquet, joined on row_id.
    Returns the share of flipped ages / sexes and the first 10 people for a preview.
    """
    private_path = C.PRIVATE_DIR / f"adult_private_eps_{eps:.2f}.parquet"
    clean_path = C.PROCESSED_DIR / "adult_clean.parquet"
    if not (private_path.exists() and clean_path.exists()):
        return None
    cols = ["row_id", "age_bin", "sex_bin"]
    both = pd.read_parquet(clean_path, columns=cols).merge(
        pd.read_parquet(private_path, columns=cols), on="row_id", suffixes=("_true", "_private"))
    return {
        "age_flipped": float((both["age_bin_true"] != both["age_bin_private"]).mean()),
        "sex_flipped": float((both["sex_bin_true"] != both["sex_bin_private"]).mean()),
        "n": len(both),
        "preview": both.sort_values("row_id").head(10).reset_index(drop=True),
    }


def epsilons() -> list[float]:
    """Epsilon grid actually present in the privacy artifacts (fallback: config)."""
    pm = private_metrics()
    if pm is not None:
        return sorted(pm["epsilon"].dropna().unique().tolist())
    return list(C.EPSILONS)


def eps_label(eps: float) -> str:
    """ln 3 is the course's example budget: name it, other values print as numbers."""
    if abs(eps - math.log(3)) < 0.01:
        return "ln 3 ≈ 1.10"
    return f"{eps:g}"


def private_row(eps: float, test_data: str) -> pd.Series | None:
    """Metrics of the private classifier for one epsilon and one test set (private/real)."""
    pm = private_metrics()
    if pm is None:
        return None
    rows = pm[(pm["model"] == "private") & np.isclose(pm["epsilon"], eps) & (pm["test_data"] == test_data)]
    return rows.iloc[0] if len(rows) else None


def crosstab_error_row(eps: float) -> pd.Series | None:
    err = crosstab_summary()
    if err is None:
        return None
    rows = err[np.isclose(err["epsilon"], eps)]
    return rows.iloc[0] if len(rows) else None


# --------------------------------------------------------------------------- step 5
@st.cache_data(show_spinner=False)
def pf_summary() -> pd.DataFrame | None:
    """One row per (model, epsilon): accuracy, F1, TPR gaps (real and declared groups)."""
    return _csv(A / "privacy_fairness" / "audit_summary.csv")


@st.cache_data(show_spinner=False)
def pf_by_group() -> pd.DataFrame | None:
    """Per real group metrics, same format as the step-3 table plus an epsilon column."""
    return _parquet(A / "privacy_fairness" / "comparison_by_group.parquet")


@st.cache_data(show_spinner=False)
def pf_thresholds() -> pd.DataFrame | None:
    """Thresholds of the private+fair classifiers, learned on the declared groups."""
    return _csv(A / "privacy_fairness" / "private_fair_thresholds.csv")


# --------------------------------------------------------------------------- step 6
@st.cache_data(show_spinner=False)
def xai_cw_summary() -> pd.DataFrame | None:
    """One row per epsilon: number of confident-but-wrong predictions, FN / FP, flip rates."""
    return _csv(A / "explainability" / "confident_wrong_summary.csv")


@st.cache_data(show_spinner=False)
def xai_cw() -> pd.DataFrame | None:
    """One row per (epsilon, confident-but-wrong person), with declared and real age / sex."""
    return _csv(A / "explainability" / "confident_wrong.csv")


@st.cache_data(show_spinner=False)
def xai_importance() -> pd.DataFrame | None:
    """Mean |SHAP| per feature (epsilon = ln 3), all test people vs confident-but-wrong."""
    return _csv(A / "explainability" / "shap_importance.csv")


@st.cache_data(show_spinner=False)
def xai_local() -> pd.DataFrame | None:
    """SHAP value of every feature for each confident-but-wrong person (epsilon = ln 3)."""
    return _csv(A / "explainability" / "shap_confident_wrong.csv")


@st.cache_data(show_spinner=False)
def xai_cf_summary() -> pd.DataFrame | None:
    """One row per epsilon: errors fixed when the real age / sex are given back."""
    return _csv(A / "explainability" / "noise_counterfactual_summary.csv")


@st.cache_data(show_spinner=False)
def xai_cf() -> pd.DataFrame | None:
    """One row per (epsilon, confident-but-wrong person): probability with declared vs real values."""
    return _csv(A / "explainability" / "noise_counterfactual.csv")


# --------------------------------------------------------------------------- step 7
@st.cache_data(show_spinner=False)
def llm_shap_test() -> pd.DataFrame | None:
    """SHAP values of the private classifier (eps = ln 3) for every test person."""
    return _parquet(A / "llm" / "shap_test.parquet")


# --------------------------------------------------------------------------- step 8
@st.cache_data(show_spinner=False)
def exploration(name: str) -> pd.DataFrame | None:
    """One table of artifacts/exploration/ (step 8), e.g. exploration("ldp_attack").
    The tables and their columns are listed in the docstring of src/assets/exploration.py."""
    return _parquet(A / "exploration" / f"{name}.parquet")


@st.cache_data(show_spinner=False)
def sex_gap() -> dict | None:
    """Women / men >50K rates, raw and with the same marital-status mix (step 8)."""
    return _json(A / "exploration" / "sex_gap.json")
