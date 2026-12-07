# CLAUDE.md — INFO-H420 Responsible AI project (Adult dataset)

Project brief: `docs/Business workflow.pdf` (read it first). Course material: `docs/lesson/`, `docs/practice/`.
Goal: study a classifier predicting income `>50K` on UCI Adult through sustainability, fairness,
privacy and explainability. Deliverable: a short report justifying every choice and assumption.

## Working rules

- The user is a CS student who wants to **understand** the code: explain design choices, keep the code
  readable and commented on the *why*, prefer simple explicit code over clever abstractions.
- Work **one step at a time**. Never implement a future step unless explicitly asked.
  Placeholder modules (`fairness.py`, `privacy.py`, `explainability.py`, `streamlit_app.py`) contain only a docstring until their step starts.
- Every project-wide choice lives in `pipeline/config.py`. Later steps import it; never hard-code a threshold, seed or feature list elsewhere.
- All classifiers (baseline, fair, private, private+fair) are trained through `pipeline/ml.py` (`build_pipeline`, `train_classifier`, `evaluate`) so they are trained "in the same manner".
- The test set is used only for final evaluation, never for model selection (that's the validation set).
- Privacy (LDP / randomized response + de-biasing) is implemented by hand in `numpy`, not with a library.
- Do not commit `data/`, `artifacts/`, `.dagster/`, `.venv/`, `.env`, or LLM model files.

## Stack

Python 3.11+ (developed on 3.14) in a standard `venv`; dependencies declared in `pyproject.toml`
and installed with `pip install -e .` (editable: `pipeline` is importable from notebooks and Streamlit). Dagster (software-defined assets),
pandas/numpy/scikit-learn/joblib, codecarbon+psutil (step 2), fairlearn (3, 5), shap (6),
`openai` client pointing to a local LLM — Ollama `http://localhost:11434/v1` or LM Studio `http://localhost:1234/v1` (7),
jupyter/matplotlib/seaborn, streamlit (reads saved artifacts, never retrains).

## Commands (PowerShell, from the repo root)

```powershell
py -3.14 -m venv .venv                    # once (any Python >= 3.11)
.\.venv\Scripts\Activate.ps1              # every new terminal
pip install -e .                          # install dependencies from pyproject.toml
$env:DAGSTER_HOME = "$PWD\.dagster"; New-Item -ItemType Directory -Force .dagster | Out-Null
dagster dev                               # UI on http://localhost:3000, materialize assets there
dagster asset materialize -m pipeline.definitions --select raw_adult,clean_adult,adult_splits,baseline_classifier,baseline_test_metrics
```

(On Windows do not pass `--select '*'`: the `*` is expanded as a file glob.)

## Architecture

Assets write their outputs to disk and downstream assets read those files (`deps=[...]`), so
notebooks and Streamlit can reuse the exact same files without re-running anything.

```
pipeline/
  config.py              paths + every fixed choice (seed, Age threshold, features, split sizes)
  ml.py                  shared model pipeline, grid search on validation, metrics
  definitions.py         Dagster Definitions (only modules of finished steps are registered)
  assets/data_prep.py    raw_adult -> clean_adult -> adult_splits                (steps 0, 1)
  assets/baseline.py     baseline_classifier -> baseline_test_metrics            (step 1; step 2 later)
  assets/fairness.py     step 3 (todo)      assets/privacy.py   steps 4, 5 (todo)
  assets/explainability.py step 6 (todo)    app/streamlit_app.py step 7 (todo)
notebooks/               01_free_exploration (step 8), 02_report_figures
data/raw/                adult.zip / adult.data       data/processed/   parquet tables + split_ids
artifacts/<step>/        models (.joblib), metrics (.json), tables (.parquet), SHAP values
```

## Fixed choices (step 1) — reused by steps 3 to 6

| Choice | Value | Why |
|---|---|---|
| Data | `adult.data` only (32,561 rows); `adult.test` unused | brief asks us to split the data ourselves |
| Missing values (`?` in workclass, occupation, native-country) | kept as category `"Missing"` | rows with missing values are mostly `<=50K` (8.4% vs 4.2%): dropping them biases the population |
| Target `y` | 1 if income `>50K` (24.1% positives) | |
| Age | `age_bin = age >= 35`; raw `age` dropped | ≈ median (37); most balanced Age×Sex crosstab (min cell ≈5.3k) for step 4; raw age would leak Age and defeat LDP |
| Sex | `sex_bin = 1` if Male | binary in the data |
| Dropped columns | `fnlwgt` (survey weight), `education` (= `education-num`) | |
| Sensitive features in the model | `age_bin`, `sex_bin` **are** model inputs | needed so the private classifier (step 4) actually sees the noisy values and step 6 can study them |
| Split | 60/20/20 train/val/test, stratified on (y, age_bin, sex_bin), seed 42; `split_ids.parquet` maps `row_id` → split | step 4 reuses the same split on the private data |
| Model ("the classifier") | One-hot + `HistGradientBoostingClassifier` (200 iter, no early stopping), grid on learning_rate × max_leaf_nodes picked by validation ROC AUC; not refit on train+val | strong on tabular data, supports `sample_weight` (fairlearn), fast SHAP TreeExplainer |
| Decision threshold | 0.5 | |

Step 1 results (test, n=6,513): accuracy 0.873, balanced accuracy 0.803, precision 0.772,
recall 0.669, F1 0.717, ROC AUC 0.929 (majority-class accuracy 0.759). Best params: lr=0.1, max_leaf_nodes=15.

## Step 2 choices (sustainability) — `src/assets/sustainability.py`

Assets: `sci_energy` (codecarbon measurement, ~30 min) → `sci_scores` (SCI from saved E + assumptions,
re-runnable instantly) → `carbon_aware_simulation` (+ `grid_intensity_hourly`, cached Energy-Charts download).

| Choice | Value | Why |
|---|---|---|
| E | codecarbon `OfflineEmissionsTracker`, machine mode, 1 s sampling, one tracker around 100 loops | single run ≈ s, below sampling resolution |
| R training (Provider) | 1 run = full `train_classifier()` (6-fit sweep + selection) | SCI for AI puts sweeps in the provider boundary |
| R inference (Consumer) | 1,000 predictions (test set = 6,513 per loop) | |
| I | codecarbon offline BEL = 149.8 gCO₂eq/kWh (location-based) | where the code runs; offsets excluded by SCI |
| M | TE 250 kgCO₂e (14" laptop, assumption), EL 4 years, RS = 1 | course formula M = TE·(TiR/EL)·(RR/ToR) |
| Time shift | Energy-Charts hourly BE 2025; scheduler picks cleanest hour within 12 h (perfect forecast = upper bound) | Carbon Aware SDK needs paid API keys |
| Location shift | codecarbon yearly intensity for 9 EU countries, same E and M | |

Step 2 results (i3-1115G4): training 16.8 s, 1.25e-4 kWh/run → SCI 0.052 gCO₂e/run (64% embodied);
inference 5.4e-5 gCO₂e / 1,000 predictions. Time shift −9.4% (avg wait 6.1 h; 13 h vs 21 h: −16%);
location from +105% (POL) to −29% (NOR), floored by M.

## Step status

0 ✅ download · 1 ✅ classification · 2 ✅ sustainability (SCI, carbon-aware) · 3 ☐ fairness ·
4 ☐ privacy (LDP) · 5 ☐ privacy+fairness · 6 ☐ explainability · 7 ☐ XAI + local LLM · 8 ☐ free exploration · report ☐
