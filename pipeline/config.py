"""Single source of truth for paths and project-wide choices.

Every decision that later steps (3-6) must reuse lives here, so that
"split the private data in the same manner as in (1)" is guaranteed by code,
not by copy-paste.
"""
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
