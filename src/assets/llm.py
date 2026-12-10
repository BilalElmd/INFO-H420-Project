"""Step 7 -- natural-language interface to the SHAP explanations of step 6.

    private_classifiers -> shap_test

Explainability method: SHAP (TreeExplainer) on the private classifier at eps = ln 3, the same
explanations as step 6. shap_test extends them to EVERY test person (step 6 only kept the
confident-but-wrong ones), so the Streamlit page can explain anyone.

The text itself is NOT generated here: the Streamlit page calls the local LLM (Ollama, model
in src/config.py) when the user asks for an explanation, with the functions of src/llm.py.
We assume whoever runs the app has Ollama running with that model (see README).

File produced in artifacts/llm/:
    shap_test.parquet   one row per test person: values the model saw, proba, shap_<feature>
"""
import joblib
import numpy as np
from dagster import MaterializeResult, asset

from src import config as C
from src.assets.explainability import add_predictions, private_test_with_real, shap_by_feature
from src.assets.privacy import private_classifiers, private_model_path

OUT_DIR = C.ARTIFACTS_DIR / "llm"


@asset(group_name="llm", deps=[private_classifiers])
def shap_test() -> MaterializeResult:
    """SHAP values of the private classifier (eps = ln 3) for every test person, one column per
    original feature (one-hot columns summed, as in step 6)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(private_model_path(C.XAI_EPSILON))
    test = add_predictions(model, private_test_with_real(C.XAI_EPSILON))
    values, base = shap_by_feature(model, test)

    keep = ["row_id", C.TARGET, "proba", "pred", "confidence", "wrong", "confident_wrong", "error_type",
            "age_bin_real", "sex_bin_real", "any_flipped"] + C.FEATURES
    out = test[keep].copy()
    out["base_value"] = base
    for f in C.FEATURES:
        out[f"shap_{f}"] = values[f]
    # Sanity check: SHAP is additive, base + sum of contributions = the model's log-odds.
    logit = out["base_value"] + values.sum(axis=1)
    assert np.allclose(1 / (1 + np.exp(-logit)), out["proba"], atol=1e-6), "SHAP does not add up"
    out.to_parquet(OUT_DIR / "shap_test.parquet", index=False)
    return MaterializeResult(metadata={
        "n_test": len(out),
        "n_confident_wrong": int(out["confident_wrong"].sum()),   # must match step 6 (85)
    })
