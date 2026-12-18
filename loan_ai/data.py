from pathlib import Path

import numpy as np
import pandas as pd

from loan_ai.config import DATASET_PATH, FEATURES, SENSITIVE_COLUMN, TARGET_COLUMN


def generate_demo_data(n_samples: int = 4_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": np.clip(
                rng.lognormal(np.log(160_000), 0.55, n_samples), 30_000, 1_500_000
            ),
            "AMT_CREDIT": np.clip(
                rng.lognormal(np.log(550_000), 0.60, n_samples), 50_000, 3_000_000
            ),
            "AMT_ANNUITY": np.clip(
                rng.lognormal(np.log(27_000), 0.50, n_samples), 5_000, 200_000
            ),
            "AMT_GOODS_PRICE": np.clip(
                rng.lognormal(np.log(500_000), 0.58, n_samples), 50_000, 3_000_000
            ),
            "DAYS_BIRTH": -rng.integers(21 * 365, 70 * 365, n_samples),
            "DAYS_EMPLOYED": -rng.integers(0, 35 * 365, n_samples),
            "EXT_SOURCE_1": rng.beta(2.5, 2.0, n_samples),
            "EXT_SOURCE_2": rng.beta(2.0, 2.3, n_samples),
            "EXT_SOURCE_3": rng.beta(2.3, 2.1, n_samples),
            "NAME_EDUCATION_TYPE": rng.choice(
                ["Secondary / secondary special", "Higher education", "Incomplete higher"],
                n_samples,
                p=[0.66, 0.25, 0.09],
            ),
            "NAME_FAMILY_STATUS": rng.choice(
                ["Married", "Single / not married", "Civil marriage"], n_samples, p=[0.60, 0.27, 0.13]
            ),
            "NAME_HOUSING_TYPE": rng.choice(
                ["House / apartment", "With parents", "Rented apartment"],
                n_samples,
                p=[0.83, 0.12, 0.05],
            ),
            "CODE_GENDER": rng.choice(["F", "M"], n_samples, p=[0.52, 0.48]),
        }
    )
    payment_burden = data["AMT_ANNUITY"] / data["AMT_INCOME_TOTAL"]
    credit_to_income = data["AMT_CREDIT"] / data["AMT_INCOME_TOTAL"]
    risk_score = (
        2.0 * payment_burden
        + 0.45 * credit_to_income
        - 2.1 * data["EXT_SOURCE_1"]
        - 2.3 * data["EXT_SOURCE_2"]
        - 2.0 * data["EXT_SOURCE_3"]
        + rng.normal(0, 0.65, n_samples)
    )
    probability = np.clip(0.10 + 0.35 / (1 + np.exp(-risk_score)), 0.03, 0.55)
    data[TARGET_COLUMN] = rng.binomial(1, probability)
    return data


def load_data(path: Path = DATASET_PATH, max_rows: int | None = None) -> tuple[pd.DataFrame, bool]:
    if path.exists():
        required = set(FEATURES + [TARGET_COLUMN, SENSITIVE_COLUMN])
        raw = pd.read_csv(path, nrows=max_rows)
        missing = required.difference(raw.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
        return raw[list(FEATURES + [TARGET_COLUMN, SENSITIVE_COLUMN])].copy(), False
    return generate_demo_data(n_samples=max_rows or 4_000), True

