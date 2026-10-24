import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATABASE_PATH = DATA_DIR / "msme_credit_risk.db"

# Data file paths
SYNTHETIC_DATASET_PATH = RAW_DATA_DIR / "msme_synthetic_credit_data.csv"
MODEL_PATH = MODELS_DIR / "model.pkl"
PREPROCESSING_PATH = MODELS_DIR / "preprocessing.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Experiment & Pipeline settings
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature Lists
NUMERICAL_FEATURES = [
    "business_age",
    "annual_revenue",
    "annual_expenses",
    "existing_debt",
    "requested_loan_amount",
    "monthly_cash_flow",
    "num_employees",
    "credit_history_months",
    "previous_defaults",
    "repayment_history_score",
    "credit_utilization_ratio"
]

ENGINEERED_FEATURES = [
    "dti_ratio",
    "profit",
    "profit_margin",
    "loan_to_income",
    "debt_ratio",
    "cash_flow_to_loan",
    "cash_flow_margin"
]

ALL_INPUT_FEATURES = NUMERICAL_FEATURES + ENGINEERED_FEATURES
TARGET_COLUMN = "risk_category"

# Risk Categories Mapping
RISK_MAP = {
    0: "LOW",
    1: "MEDIUM",
    2: "HIGH"
}

REVERSE_RISK_MAP = {v: k for k, v in RISK_MAP.items()}

# Ensure key directories exist
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
