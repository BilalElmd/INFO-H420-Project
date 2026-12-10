# CLAUDE.md — INFO-H420 Responsible AI project (Adult dataset)

Project brief: `docs/Business workflow.pdf` (read it first). Course material: `docs/lesson/`, `docs/practice/`.
Goal: study a classifier predicting income `>50K` on UCI Adult through sustainability, fairness,
privacy and explainability. Deliverable: a short report justifying every choice and assumption.

## Working rules

- The user is a CS student who wants to **understand** the code: explain design choices, keep the code
  readable and commented on the *why*, prefer simple explicit code over clever abstractions.
- Work **one step at a time**. Never implement a future step unless explicitly asked.
  Placeholder modules (`fairness.py`, `privacy.py`, `explainability.py`, `streamlit_app.py`) contain only a docstring until their step starts.
- Every project-wide choice lives in `src/config.py`. Later steps import it; never hard-code a threshold, seed or feature list elsewhere.
- All classifiers (baseline, fair, private, private+fair) are trained through `src/ml.py` (`build_pipeline`, `train_classifier`, `evaluate`; fairness helpers `fit_fair_classifier`, `predict_fair`, `fairness_gaps`) so they are trained "in the same manner".
- The test set is used only for final evaluation, never for model selection (that's the validation set).
- Privacy (LDP / randomized response + de-biasing) is implemented by hand in `numpy`, not with a library.
- **Outputs feed the Streamlit app (step 7)**: every asset saves tidy files under `artifacts/<step>/` that plain
  pandas can read without Dagster: `.parquet` tables with readable labels (`group` = "younger (<35) men", from
  `C.AGE_LABELS` / `C.SEX_LABELS`) next to the 0/1 codes, long format for plotting (one row per model/group/metric),
  `.json` for small summaries, `.joblib` for models. Streamlit never retrains.
- Do not commit `data/`, `artifacts/`, `.dagster/`, `.venv/`, `node_modules/`, `.env`, or LLM model files.

## Stack

Python 3.11+ (developed on 3.14) in a standard `venv`; dependencies declared in `pyproject.toml`
and installed with `pip install -e .` (editable: `src` is importable from notebooks and Streamlit). Dagster (software-defined assets),
pandas/numpy/scikit-learn/joblib, codecarbon+psutil (step 2), fairlearn (3, 5), shap (6),
`openai` client pointing to a local LLM — Ollama `http://localhost:11434/v1` or LM Studio `http://localhost:1234/v1` (7),
jupyter/matplotlib/seaborn, streamlit (reads saved artifacts, never retrains).

## Commands (PowerShell, from the repo root)

```powershell
py -3.14 -m venv .venv                    # once (any Python >= 3.11)
.\.venv\Scripts\Activate.ps1              # every new terminal
pip install -e .                          # install dependencies from pyproject.toml
npm install                               # Impact Framework (step 2), needs Node.js >= 18
$env:DAGSTER_HOME = "$PWD\.dagster"; New-Item -ItemType Directory -Force .dagster | Out-Null
dagster dev                               # UI on http://localhost:3000, materialize assets there
dagster asset materialize -m src.definitions --select raw_adult,clean_adult,adult_splits,baseline_classifier,baseline_test_metrics,baseline_fairness,fair_classifier,fairness_comparison
```

(On Windows do not pass `--select '*'`: the `*` is expanded as a file glob.)

## Architecture

Assets write their outputs to disk and downstream assets read those files (`deps=[...]`), so
notebooks and Streamlit can reuse the exact same files without re-running anything.

```
src/
  config.py              paths + every fixed choice (seed, Age threshold, features, split sizes)
  ml.py                  shared model pipeline, grid search on validation, metrics
  definitions.py         Dagster Definitions (only modules of finished steps are registered)
  assets/data_prep.py    raw_adult -> clean_adult -> adult_splits                (steps 0, 1)
                         + artifacts/data_prep/: missing_values, age_sex_crosstab, split_summary (.parquet)
  assets/baseline.py     baseline_classifier -> baseline_test_metrics            (step 1; step 2 later)
  assets/sustainability.py sci_energy -> sci_scores -> carbon_aware_simulation; if_manifest -> if_sci (step 2)
  assets/fairness.py     baseline_fairness, fair_classifier -> fairness_comparison (step 3)
  assets/privacy.py, assets/privacy_fairness.py   steps 4, 5
  assets/explainability.py confident_wrong -> shap_explanations, noise_counterfactual (step 6)
  llm.py                 step 7 text functions (facts, prompt, ask_llm, template, checks), no Dagster
  assets/llm.py          shap_test (step 7; the texts are generated live by the Streamlit page)
app/streamlit_app.py     one page per step (views/*.py), reads artifacts only
notebooks/               01_free_exploration (step 8), 02_report_figures
  assets/fairness.py     baseline_fairness, fair_classifier -> fairness_comparison (step 3)      assets/privacy.py   steps 4, 5 (todo)
  assets/explainability.py step 6 (todo)    app/streamlit_app.py step 7 (todo)
  assets/exploration.py  step 8: 3 independent assets -> artifacts/exploration/ (see "Step 8 choices")
notebooks/               02_report_figures
data/raw/                adult.zip / adult.data       data/processed/   parquet tables + split_ids
artifacts/<step>/        models (.joblib), metrics (.json), tables (.parquet), SHAP values
```

## Fixed choices (step 1) — reused by steps 3 to 6

| Choice | Value | Why |
|---|---|---|
| Data | `adult.data` only (32,561 rows); `adult.test` unused | brief asks us to split the data ourselves |
| Missing values (`?` in workclass, occupation, native-country) | kept as category `"Missing"` | rows with missing workclass/occupation are 10% >50K vs 25% otherwise: dropping them biases the population (native-country: no difference) |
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
GSF tool (asked by the brief): `if_manifest` (Python writes `artifacts/sustainability/impact_framework/sci_manifest.yml`)
→ `if_sci` (runs Impact Framework `if-run` via `node`, writes `if_scenarios.parquet`, `if_summary.json`, and
`if_check.parquet`; fails if IF and the pandas assets differ by > `C.IF_CHECK_RTOL`). IF needs `npm install` (package.json pins `@grnsft/if` 1.1.1).

| Choice | Value | Why |
|---|---|---|
| E | codecarbon `OfflineEmissionsTracker`, machine mode, 1 s sampling, one tracker around 100 loops | single run ≈ s, below sampling resolution |
| R training (Provider) | 1 run = full `train_classifier()` (6-fit sweep + selection) | SCI for AI puts sweeps in the provider boundary |
| R inference (Consumer) | 1,000 predictions (test set = 6,513 per loop) | |
| I | codecarbon offline BEL = 149.8 gCO₂eq/kWh (location-based) | where the code runs; offsets excluded by SCI |
| M | TE 250 kgCO₂e (14" laptop, assumption), EL 4 years, RS = 1 | course formula M = TE·(TiR/EL)·(RR/ToR) |
| Time shift | Energy-Charts hourly BE 2025; scheduler picks cleanest hour within 12 h (perfect forecast = upper bound) | free, real hourly data |
| Location shift | codecarbon yearly intensity for 9 EU countries, same E and M | |
| GSF tool | Impact Framework manifest, builtin plugins only: Multiply (E·I), Multiply+Divide (M), Sum, Sci (÷R); one component per scenario (SCI provider/consumer, 8,760 run-now + 8,760 carbon-aware hours, 9 countries) | brief: "Carbon Aware SDK (or IF manifests)". SDK = .NET service whose keyless JSON source cannot forecast; IF computes SCI itself. Not `SciEmbodied` (cloud vCPU model, not our laptop TE) |
| What stays in Python | choosing the start hour (`carbon_aware_schedule`), passed to IF as the chosen hour's I | IF is a calculator, not a scheduler |
| IF inference observation | whole 100-loop block, R = 651.3 thousand predictions | IF's Sci plugin rejects duration < 1 s (one pass = 0.14 s); same ratio |
| Variance | none (one tracker around 100 loops) | justify in report: a single run is shorter than the sampling interval |

Step 2 results (i3-1115G4, latest `energy.json`): training 26.2 s, 2.10e-4 kWh/run → SCI 0.083 gCO₂e/run (62% embodied);
inference 6.9e-5 gCO₂e / 1,000 predictions. Time shift −9.8% (avg wait 6.1 h; 13 h vs 21 h: −17%);
location from +111% (POL) to −31% (NOR), floored by M. Impact Framework reproduces all 43 values (max rel. diff 3e-16).

## Step 3 choices (fairness) — `src/assets/fairness.py`

Assets: `baseline_fairness` (per-group metrics of the classifier) · `fair_classifier` (ThresholdOptimizer
fitted on val) → `fairness_comparison` (test: both classifiers, gaps, bootstrap CI). Outputs in `artifacts/fairness/`:
`baseline_by_group` / `comparison_by_group` (.parquet, columns model, grouping, group, age_bin, sex_bin, n, base_rate,
selection_rate, TPR, FPR, accuracy), `comparison_gaps` (.parquet, model/grouping/metric/value), `fair_thresholds`
(.parquet + .json), `comparison.json` (performance, gaps, CI), `fair_classifier.joblib`.

| Choice | Value | Why |
|---|---|---|
| Metric | equal opportunity = TPR gap (max − min over groups) | income gaps by age are partly real (career); demographic parity would force equal >50K rates. DP, FPR gap and 80%-rule ratio reported for information |
| Groups | 4 Age×Sex groups (intersectional); age-only and sex-only also reported | per-attribute view hides young men (worst TPR) |
| Mitigation | post-processing, fairlearn `ThresholdOptimizer(constraints="true_positive_rate_parity", objective="accuracy_score", prefit=True)` on the val set | course slides 16-19 (per-group thresholds); step-1 model unchanged; val kept free in step 1 for this |
| Randomness | predictions with `random_state=SEED`; gap also averaged over 20 seeds | ThresholdOptimizer randomises between 2 thresholds per group |
| Uncertainty | 500-sample bootstrap 95% CI of the TPR gap on test | only 60 young women earn >50K in test |

Step 3 results (test): classifier acc 0.873, TPR gap age×sex 0.276 [CI 0.20–0.34] (age 0.233, sex 0.049).
Fair classifier acc 0.868, balanced acc 0.770, recall 0.669→0.581; TPR gap age×sex 0.179 [CI 0.12–0.30], 0.141 mean over
20 seeds (age 0.012, sex 0.144 ↑). On val (where thresholds are fitted) the gap is ~0.02: the residual test gap is
small-group noise. Parity is reached partly by *levelling down*: older men TPR 0.725→0.561 (threshold ≈0.65).
Alternative `objective="balanced_accuracy_score"` (not used): TPR gap 0.093, all TPR ≥0.81, but acc 0.834 and FPR gap 0.22.

## Step 7 choices (explainability + LLM) — `src/llm.py`, `src/assets/llm.py`

Asset: `shap_test` (SHAP of the private classifier ε = ln 3 for all 6,513 test people, `artifacts/llm/shap_test.parquet`).
No pre-generated texts: we assume the user runs Ollama with `llama3.2`; `app/views/llm.py` generates the text live
when a person is picked (`st.cache_data` per prompt) and runs `check_faithfulness` on it.
Rule from the user: no asset may take more than 10 minutes (exception: `sci_energy`, step 2).

| Choice | Value | Why |
|---|---|---|
| XAI method | SHAP local (step 6), top `C.LLM_TOP_FEATURES`=5 features | already validated in step 6, additive, one contribution per feature |
| LLM | Ollama `llama3.2` (3B) via `openai` client, temperature 0, seed 42, max 250 tokens | local: personal data never leaves the machine; small enough for a laptop CPU |
| Division of labour | Python writes the facts (value in words, direction, strength: \|SHAP\| ≥1 strong, ≥0.4 moderate); LLM only rephrases | without facts llama3.2 invented causes/stereotypes and wrong directions |
| Both probabilities in the facts | P(>50K) and P(≤50K) | with P(>50K) only, the LLM wrote "≤50K with probability 1.8%" |
| Reference | fixed template from the same facts | always faithful; the LLM must be more readable without losing faithfulness |
| Checks (word rules, `check_faithfulness`) | probability misread, invented numbers, invented features, wrong direction (clause-level), top-3 missing | strength ("moderately" vs "strongly") not checked: limitation |

## Step 8 choices (free exploration) — `src/assets/exploration.py`, `app/views/exploration.py`

Three findings kept for the report (an LDP inference attack, fairness through unawareness, race / precision fairness
and k-anonymity were explored then dropped as too complex). Assets (group `exploration`, a few minutes, mostly the 2
proxy models): `data_audit`, `sex_gap_by_marital_status`, `proxy_strength`. No notebook: the Streamlit page
`app/views/exploration.py` ("8. Free exploration") reads the tables via `D.exploration(name)` and holds the whole story
(evidence, "what we found", "why it matters"). The proxy models go through `ml.train_classifier(..., features=, target=)`
(defaults = steps 1-6, unchanged). Proxy strength is scored with ROC AUC (as in step 1), not from the course slides.

| Insight | Numbers (test set unless said) |
|---|---|
| Data audit | 24 duplicates, 3 husband/wife vs sex contradictions, top-coding (capital-gain 99999 → all >50K, age 90, hours 99); fnlwgt-weighted rates within 1 pt; only working people (`HRSWK>0`); $50K of 1994 ≈ $106K of 2024 |
| Sex gap = marital mix | women 10.9% vs men 30.6% >50K; married women 45.5% vs married men 44.6%; with men's marital mix women → 29.5% (gap 19.6 → 1.1 pt). Label may be joint (AGI) income for married people: hypothesis, not verifiable |
| Proxies | sex guessed from the other columns AUC 0.94, age 0.83 (`relationship`, `marital-status` strongest) |

## Step status

0 ✅ download · 1 ✅ classification · 2 ✅ sustainability (SCI, carbon-aware) · 3 ✅ fairness ·
4 ✅ privacy (LDP) · 5 ✅ privacy+fairness · 6 ✅ explainability · 7 ✅ XAI + local LLM · 8 ☐ free exploration · report ☐
4 ✅ privacy (LDP) · 5 ✅ privacy+fairness · 6 ✅ explainability · 7 ☐ XAI + local LLM · 8 ✅ free exploration · report ☐
