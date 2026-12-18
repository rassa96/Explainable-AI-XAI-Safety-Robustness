from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "application_train.csv"
MODEL_PATH = ARTIFACTS_DIR / "loan_model.joblib"
AUTH_DB_PATH = DATA_DIR / "users.sqlite3"

TARGET_COLUMN = "TARGET"
SENSITIVE_COLUMN = "CODE_GENDER"

FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
]

NUMERIC_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

CATEGORICAL_FEATURES = [
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
]

HUMAN_FEATURE_NAMES = {
    "AMT_INCOME_TOTAL": "Total income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Annual payment",
    "AMT_GOODS_PRICE": "Purchase price",
    "DAYS_BIRTH": "Age",
    "DAYS_EMPLOYED": "Employment tenure",
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing type",
}

DEFAULT_APPLICANT = {
    "AMT_INCOME_TOTAL": 180_000.0,
    "AMT_CREDIT": 500_000.0,
    "AMT_ANNUITY": 25_000.0,
    "AMT_GOODS_PRICE": 450_000.0,
    "DAYS_BIRTH": -35 * 365.25,
    "DAYS_EMPLOYED": -5 * 365.25,
    "EXT_SOURCE_1": 0.50,
    "EXT_SOURCE_2": 0.55,
    "EXT_SOURCE_3": 0.50,
    "NAME_EDUCATION_TYPE": "Higher education",
    "NAME_FAMILY_STATUS": "Married",
    "NAME_HOUSING_TYPE": "House / apartment",
}

