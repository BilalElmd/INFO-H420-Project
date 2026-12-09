"""Step 4 -- local differential privacy (LDP) on Age and Sex.

Asset graph:

    clean_adult  ->  true_crosstab
    clean_adult  ->  private_datasets   (one noisy copy of the data per epsilon)

Age and Sex are the sensitive attributes. We use the binary versions from step 1
(age_bin: age >= 35, sex_bin: Male = 1), as required: the same threshold everywhere.
"""
import numpy as np
import pandas as pd
from dagster import MaterializeResult, MetadataValue, asset
import json
import joblib

from src import config as C
from src.assets.data_prep import clean_adult
from src.assets.baseline import baseline_test_metrics
from src.assets.data_prep import adult_splits, load_splits
from src.ml import evaluate, train_classifier

OUT_DIR = C.ARTIFACTS_DIR / "privacy"


def age_sex_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many people fall in each (age_bin, sex_bin) combination: a 2x2 table.

    Rows = age_bin (0: < 35, 1: >= 35), columns = sex_bin (0: Female, 1: Male).
    Used on the real data (step 1 here) and on the private data (later), so both are
    counted in exactly the same way.
    """
    return pd.crosstab(df["age_bin"], df["sex_bin"])


# --------------------------------------------------------------------------- step 4.1
@asset(group_name="privacy", deps=[clean_adult])
def true_crosstab() -> MaterializeResult:
    """Real Age x Sex counts: the ground truth the private estimates are compared to."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_clean.parquet")

    table = age_sex_crosstab(df)
    table.to_csv(OUT_DIR / "true_crosstab.csv")

    return MaterializeResult(metadata={
        "rows": len(df),
        "age_x_sex_counts": MetadataValue.md(table.to_markdown()),
    })

# --------------------------------------------------------------------------- step 4.2
def keep_probability(epsilon: float) -> float:
    """Probability of telling the truth in randomized response: p = e^eps / (1 + e^eps).

    With this p, the ratio truth/lie is p / (1 - p) = e^eps, which is exactly what
    epsilon-LDP requires. eps -> 0 gives p -> 1/2 (a fair coin, no information).
    """
    return float(np.exp(epsilon) / (1 + np.exp(epsilon)))


def randomized_response(bits: np.ndarray, epsilon: float, rng: np.random.Generator) -> np.ndarray:
    """What each person does on their own device: keep the true bit with probability p,
    otherwise report the opposite bit. Nobody ever sees the true value (local DP)."""
    p = keep_probability(epsilon)
    tell_truth = rng.random(len(bits)) < p     # one coin toss per person
    return np.where(tell_truth, bits, 1 - bits)


def make_private(df: pd.DataFrame, epsilon: float, rng: np.random.Generator) -> pd.DataFrame:
    """Copy of the data where only the two sensitive attributes are randomized."""
    private = df.copy()
    for col in C.SENSITIVE:                     # ["age_bin", "sex_bin"], one coin each
        private[col] = randomized_response(df[col].to_numpy(), epsilon, rng)
    return private


def private_path(epsilon: float):
    return C.PRIVATE_DIR / f"adult_private_eps_{epsilon:.2f}.parquet"


@asset(group_name="privacy", deps=[clean_adult])
def private_datasets() -> MaterializeResult:
    """One private copy of the cleaned data per epsilon (same rows, same row_id)."""
    C.PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_clean.parquet")

    check = []
    for eps in C.EPSILONS:
        rng = np.random.default_rng(C.SEED)     # reproducible noise
        private = make_private(df, eps, rng)
        private.to_parquet(private_path(eps), index=False)

        # Sanity check: the share of flipped values should be close to 1 - p.
        check.append({
            "epsilon": round(eps, 2),
            "p_truth": round(keep_probability(eps), 3),
            "expected_flip": round(1 - keep_probability(eps), 3),
            "age_flipped": round((private["age_bin"] != df["age_bin"]).mean(), 3),
            "sex_flipped": round((private["sex_bin"] != df["sex_bin"]).mean(), 3),
        })

    return MaterializeResult(metadata={
        "flip_check": MetadataValue.md(pd.DataFrame(check).to_markdown(index=False)),
    })

# --------------------------------------------------------------------------- step 4.3
def estimate_true_crosstab(noisy: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    """Undo the randomized response on average to estimate the real Age x Sex counts.

    For ONE attribute, the probability of reporting a value given the true value is
        reported:   0      1
        true 0:   [ p,   1 - p ]
        true 1:   [ 1-p,   p   ]
    Age and Sex are randomized independently, so for the pair (age, sex) the 4x4 matrix M
    is the Kronecker product of this 2x2 matrix with itself, e.g.
    P(report (0,1) | true (0,0)) = p * (1 - p).
    On average: noisy_counts = M @ true_counts, so true_counts = M^-1 @ noisy_counts.
    The cells are flattened in the order (0,0), (0,1), (1,0), (1,1) = (age_bin, sex_bin).
    """
    p = keep_probability(epsilon)
    one_attribute = np.array([[p, 1 - p],
                              [1 - p, p]])
    M = np.kron(one_attribute, one_attribute)
    estimate = np.linalg.solve(M, noisy.to_numpy().flatten())
    # The estimate is unbiased but can be negative or non-integer when the noise is large.
    return pd.DataFrame(estimate.reshape(2, 2), index=noisy.index, columns=noisy.columns)


@asset(group_name="privacy", deps=[true_crosstab])
def crosstab_estimation() -> MaterializeResult:
    """Estimate the Age x Sex counts from private data, for every epsilon, and measure errors."""
    df = pd.read_parquet(C.PROCESSED_DIR / "adult_clean.parquet")
    true = age_sex_crosstab(df)

    rows = []
    for eps in C.EPSILONS:
        for rep in range(C.LDP_REPETITIONS):
            # seed SEED + 0 gives exactly the private data set saved by private_datasets
            rng = np.random.default_rng(C.SEED + rep)
            noisy = age_sex_crosstab(make_private(df, eps, rng))
            estimated = estimate_true_crosstab(noisy, eps)
            for age in (0, 1):
                for sex in (0, 1):
                    rows.append({
                        "epsilon": round(eps, 2), "repetition": rep,
                        "age_bin": age, "sex_bin": sex,
                        "true": int(true.loc[age, sex]),
                        "noisy": int(noisy.loc[age, sex]),
                        "estimated": float(estimated.loc[age, sex]),
                    })

    res = pd.DataFrame(rows)
    res["abs_error"] = (res["estimated"] - res["true"]).abs()
    res["rel_error"] = res["abs_error"] / res["true"]
    res["noisy_abs_error"] = (res["noisy"] - res["true"]).abs()  # error without correction
    res.to_csv(OUT_DIR / "crosstab_estimation.csv", index=False)

    # One line per epsilon: average over the 4 cells and the repetitions.
    summary = res.groupby("epsilon")[["abs_error", "rel_error", "noisy_abs_error"]].mean()
    summary.to_csv(OUT_DIR / "crosstab_error_summary.csv")

    return MaterializeResult(metadata={
        "error_summary": MetadataValue.md(summary.round(3).to_markdown()),
    })

# --------------------------------------------------------------------------- step 4.4
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]


def load_private_splits(epsilon: float) -> dict[str, pd.DataFrame]:
    """Split the private data "in the same manner as in (1)": same people in each part.

    split_ids.parquet (saved in step 1) says for every row_id whether that person is in
    train, val or test. Only age_bin and sex_bin differ from the step 1 splits.
    """
    private = pd.read_parquet(private_path(epsilon))
    split_ids = pd.read_parquet(C.PROCESSED_DIR / "split_ids.parquet")
    private = private.merge(split_ids, on="row_id")
    return {name: private[private["split"] == name] for name in ("train", "val", "test")}


def private_model_path(epsilon: float):
    return OUT_DIR / f"private_model_eps_{epsilon:.2f}.joblib"


@asset(group_name="privacy", deps=[private_datasets, adult_splits, baseline_test_metrics])
def private_classifiers() -> MaterializeResult:
    """Train one private classifier per epsilon, exactly like the baseline, and compare."""
    real_test = load_splits()["test"]   # true age_bin / sex_bin

    # Reference: the classifier of step 1, already evaluated on the real test set.
    baseline = json.loads((C.ARTIFACTS_DIR / "baseline" / "test_metrics.json").read_text())
    rows = [{"model": "baseline", "epsilon": None, "test_data": "real",
             **{m: baseline[m] for m in METRICS}}]

    for eps in C.EPSILONS:
        splits = load_private_splits(eps)
        # Same function as the baseline: same model, same grid, selection on (private) val.
        model, _ = train_classifier(splits["train"], splits["val"])
        joblib.dump(model, private_model_path(eps))

        # Main result: test set with noisy Age/Sex, as the brief asks (deployment setting).
        # Extra: same people with their real Age/Sex, to see if the noise taught wrong rules.
        for test_name, test_df in (("private", splits["test"]), ("real", real_test)):
            metrics = evaluate(model, test_df)
            rows.append({"model": "private", "epsilon": round(eps, 2), "test_data": test_name,
                         **{m: metrics[m] for m in METRICS}})

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "private_classifier_metrics.csv", index=False)

    return MaterializeResult(metadata={
        "metrics": MetadataValue.md(table.round(4).to_markdown(index=False)),
    })