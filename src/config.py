"""Single source of truth for paths and project-wide choices.

Every decision that later steps (3-6) must reuse lives here, so that
"split the private data in the same manner as in (1)" is guaranteed by code,
not by copy-paste.
"""
import math
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

RAW_ZIP = RAW_DIR / "adult.zip"
RAW_DATA = RAW_DIR / "adult.data"
ADULT_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

# --------------------------------------------------------------------------- reproducibility
SEED = 42

# --------------------------------------------------------------------------- step 1 choices
# Column names from adult.names (the raw file has no header).
RAW_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]

# Age is binarised: age_bin = 1 if age >= AGE_THRESHOLD ("older"), else 0 ("younger").
# 35 is close to the median (37) and gives the most balanced Age x Sex cross-tab
# (smallest cell ~5.3k people), which matters for the LDP estimation in step 4.
AGE_THRESHOLD = 35

# Sex is binarised: sex_bin = 1 for "Male", 0 for "Female".
SEX_POSITIVE = "Male"

# Train / validation / test proportions (stratified, fixed seed).
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # fraction of the *whole* dataset

# Feature sets used by every classifier (baseline, fair, private, private+fair).
TARGET = "y"                       # 1 if income > 50K
SENSITIVE = ["age_bin", "sex_bin"]  # protected (step 3) and sensitive (step 4) attributes
CATEGORICAL = [
    "workclass", "marital-status", "occupation", "relationship", "race", "native-country",
]
NUMERIC = ["education-num", "capital-gain", "capital-loss", "hours-per-week"]
FEATURES = CATEGORICAL + NUMERIC + SENSITIVE

# --------------------------------------------------------------------------- step 2 choices
# SCI = ((E * I) + M) / R  (Green Software Foundation, ISO/IEC 21031), measured with codecarbon.

# One training run or one pass over the test set lasts ~1 s: far below codecarbon's
# sampling resolution. We time and measure SCI_LOOPS repetitions in one go and divide.
SCI_LOOPS = 100

# Functional units R.
#   Provider boundary (training): R = 1 training run = the full train_classifier() call,
#     i.e. the hyper-parameter sweep (6 fits) + selection on validation. SCI for AI counts
#     sweeps as part of the provider's training cost, so we do not measure only the last fit.
#   Consumer boundary (inference): R = 1,000 predictions on the test set.
INFERENCE_UNIT = 1_000

# I -- grid carbon intensity. Location-based (no offsets / certificates, per the SCI spec).
# Belgium = where the code runs; the value comes from codecarbon's offline country data.
SCI_COUNTRY = "BEL"

# M -- embodied emissions, M = TE * (TiR / EL) * (RR / ToR).  ASSUMPTIONS (documented in report):
#   TE: manufacturing + transport + end-of-life of a 14" consumer laptop (the dev machine,
#       Intel i3-1115G4, 8 GB RAM). Manufacturer carbon footprint sheets for this class of
#       laptop give ~200-400 kgCO2e in total, mostly manufacturing; we take 250 kgCO2e.
#   EL: expected lifetime 4 years (also the example used in the course).
#   RR/ToR: 1, the whole laptop is reserved for the job while it runs (nothing else useful).
EMBODIED_KG = 250
LIFETIME_YEARS = 4
RESOURCE_SHARE = 1.0

# Carbon-aware simulation (training workload).
#   Time: real hourly carbon intensity of the Belgian grid for a whole year, from the public
#   Energy-Charts API (Fraunhofer ISE, no API key needed). Downloaded once, cached on disk.
#   Location: codecarbon's yearly average intensity for a few European grids / cloud regions.
CARBON_API_URL = "https://api.energy-charts.info/co2eq"
CARBON_YEAR = 2025
SHIFT_WINDOW_HOURS = 12   # a job may be delayed by at most 12 h (e.g. "ready by tomorrow morning")
LOCATIONS = ["BEL", "FRA", "DEU", "NLD", "POL", "SWE", "NOR", "IRL", "ESP"]

# The brief asks for a GSF tool for this simulation: we use the Impact Framework (IF).
# Python writes a manifest (YAML) with E, M, R and every scenario's I; IF's `if-run` computes
# the SCI of each scenario with its builtin plugins. Installed with `npm install` (package.json
# pins the version). Our pandas computation is kept as an independent cross-check.
# Why not the Carbon Aware SDK: it is a .NET service; without a paid WattTime/ElectricityMaps
# key its only data source is a local JSON file, which cannot forecast, so it would only redo
# the same "cleanest hour in the window" lookup we already do. IF computes the SCI itself.
IF_RUN_JS = ROOT / "node_modules" / "@grnsft" / "if" / "build" / "if-run" / "index.js"
# Tolerance of the IF vs pandas cross-check (relative). Both do the same float operations,
# so any real difference (wrong unit, wrong input) would be far larger than this.
IF_CHECK_RTOL = 1e-9

# --------------------------------------------------------------------------- step 3 choices
# Fairness notion: EQUAL OPPORTUNITY = same true positive rate (TPR) in every group, i.e.
# among people who really earn >50K, each group has the same chance of being detected.
# (Demographic parity would force equal >50K prediction rates although real rates differ
# a lot by age; it is reported for information only.)
# Groups: the 4 Age x Sex combinations (intersectional), so no sub-group is hidden.
#
# Mitigation: post-processing with fairlearn's ThresholdOptimizer = one decision threshold
# per group, fitted on the VALIDATION set on top of the unchanged step-1 classifier.
FAIRNESS_CONSTRAINT = "true_positive_rate_parity"
FAIRNESS_OBJECTIVE = "accuracy_score"   # among fair threshold choices, keep the most accurate

# Ways of grouping people when we report fairness metrics.
FAIRNESS_GROUPINGS = {"age": ["age_bin"], "sex": ["sex_bin"], "age_x_sex": SENSITIVE}

# Human-readable names of the 0/1 codes, used in every saved table (Streamlit, report).
AGE_LABELS = {0: f"younger (<{AGE_THRESHOLD})", 1: f"older (>={AGE_THRESHOLD})"}
SEX_LABELS = {0: "women", 1: "men"}

# Groups are small (only 60 young women earn >50K in the test set): we bootstrap the test
# set to give a 95% confidence interval on the TPR gap instead of a single number.
N_BOOTSTRAP = 500

# --------------------------------------------------------------------------- step 4 choices
# Local differential privacy on age_bin and sex_bin with randomized response.
# Each person keeps their true answer with probability p = e^eps / (1 + e^eps), otherwise
# they report the opposite. Small epsilon = lots of noise (strong privacy, little utility);
# large epsilon = little noise. ln(3) ~ 1.1 is the course example (slide 22: p = 3/4).
# Epsilon is the budget PER attribute: Age and Sex together cost 2*eps (sequential composition, slide 17).
EPSILONS = [0.1, 0.5, 1.0, math.log(3), 2.0, 5.0]
PRIVATE_DIR = PROCESSED_DIR / "private"   # one private data set per epsilon
# The noise is random: the estimation error is averaged over this many independent draws.
LDP_REPETITIONS = 20

# --------------------------------------------------------------------------- step 6 choices
# "Wrong but highly confident": probability >= 0.9 for the wrong class.
CONFIDENCE_THRESHOLD = 0.9
# Detailed SHAP explanations are computed for one privacy budget: ln 3, the course example.
XAI_EPSILON = math.log(3)

# --------------------------------------------------------------------------- step 7 choices
# Natural-language interface to the SHAP explanations of step 6 (private classifier, eps = ln 3).
# Principle: Python computes every fact (prediction, top features, direction, strength); the
# LLM only turns these facts into plain sentences. A small model invents numbers easily, so it
# never sees raw SHAP values to interpret, and its text is checked against the facts afterwards.
#
# Local LLM through Ollama's OpenAI-compatible API: personal data (age, sex, origin, income)
# never leaves the machine, consistent with the privacy chapters. llama3.2 = 3B parameters,
# ~2 GB, runs on a laptop CPU (~6 tokens/s on our i3, ~30 s per explanation).
LLM_BASE_URL = "http://localhost:11434/v1"   # LM Studio would be http://localhost:1234/v1
LLM_MODEL = "llama3.2"
LLM_TEMPERATURE = 0.0     # always the most likely word: same facts -> (almost) same text
LLM_MAX_TOKENS = 250      # a short paragraph; also caps the time per explanation

# How many features the explanation talks about: the 5 largest |SHAP|. 13 would drown the
# reader; the top 5 carry most of the prediction for most people.
LLM_TOP_FEATURES = 5

# SHAP values are in log-odds, meaningless to a non-expert. Python turns |SHAP| into a word.
# +1 log-odds multiplies the odds of >50K by e ~ 2.7 ("strong"); 0.4 by ~1.5 ("moderate").
SHAP_STRONG = 1.0
SHAP_MODERATE = 0.4