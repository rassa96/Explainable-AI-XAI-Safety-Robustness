from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate

from loan_ai.config import FEATURES, NUMERIC_FEATURES
from loan_ai.model import ModelBundle


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: list[str]


VALIDATION_RULES: dict[str, tuple[float, float, str]] = {
    "AMT_INCOME_TOTAL": (0, 100_000_000, "Income"),
    "AMT_CREDIT": (0, 20_000_000, "Loan amount"),
    "AMT_ANNUITY": (0, 5_000_000, "Annual payment"),
    "AMT_GOODS_PRICE": (0, 20_000_000, "Purchase price"),
    "DAYS_BIRTH": (-365.25 * 100, -365.25 * 18, "Age"),
    "DAYS_EMPLOYED": (-365.25 * 80, 0, "Employment tenure"),
    "EXT_SOURCE_1": (0, 1, "External credit score 1"),
    "EXT_SOURCE_2": (0, 1, "External credit score 2"),
    "EXT_SOURCE_3": (0, 1, "External credit score 3"),
}


def validate_applicant(applicant: dict[str, object]) -> ValidationResult:
    errors: list[str] = []
    missing = [feature for feature in FEATURES if feature not in applicant or applicant[feature] is None]
    if missing:
        errors.extend(f"Missing value: {feature}" for feature in missing)

    for feature, (minimum, maximum, label) in VALIDATION_RULES.items():
        if feature not in applicant or applicant[feature] is None:
            continue
        try:
            value = float(applicant[feature])
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number")
            continue
        if not np.isfinite(value) or value < minimum or value > maximum:
            if feature == "DAYS_BIRTH":
                errors.append("Age must be between 18 and 100 years")
            else:
                errors.append(f"{label} must be between {minimum:g} and {maximum:g}")

    if errors:
        return ValidationResult(False, errors)
    return ValidationResult(True, [])


def decision_from_probability(probability: float, review_band: tuple[float, float] = (0.45, 0.55)) -> str:
    lower, upper = review_band
    if not 0 <= lower < upper <= 1:
        raise ValueError("Review band must satisfy 0 <= lower < upper <= 1")
    if lower <= probability <= upper:
        return "HUMAN REVIEW"
    return "REJECT" if probability >= 0.5 else "APPROVE"


def perturb_numeric_features(
    data: pd.DataFrame, magnitude: float = 0.05, seed: int = 42
) -> pd.DataFrame:
    if not 0 <= magnitude <= 1:
        raise ValueError("Perturbation magnitude must be between 0 and 1")
    rng = np.random.default_rng(seed)
    perturbed = data.copy()
    factors = rng.uniform(1 - magnitude, 1 + magnitude, size=(len(data), len(NUMERIC_FEATURES)))
    for index, feature in enumerate(NUMERIC_FEATURES):
        values = pd.to_numeric(perturbed[feature], errors="coerce")
        if feature == "DAYS_BIRTH":
            values = values.clip(-365.25 * 100, -365.25 * 18)
        elif feature == "DAYS_EMPLOYED":
            values = values.clip(-365.25 * 80, 0)
        elif feature.startswith("EXT_SOURCE_"):
            values = values.clip(0, 1)
        perturbed[feature] = (values * factors[:, index]).clip(VALIDATION_RULES[feature][0], VALIDATION_RULES[feature][1])
    return perturbed


def robustness_report(bundle: ModelBundle, test_data: pd.DataFrame, magnitude: float = 0.05) -> dict[str, float]:
    baseline_probability = bundle.pipeline.predict_proba(test_data[FEATURES])[:, 1]
    perturbed = perturb_numeric_features(test_data[FEATURES], magnitude=magnitude)
    stressed_probability = bundle.pipeline.predict_proba(perturbed)[:, 1]
    baseline_decision = baseline_probability >= 0.5
    stressed_decision = stressed_probability >= 0.5
    return {
        "prediction_stability": float(np.mean(baseline_decision == stressed_decision)),
        "prediction_churn": float(np.mean(baseline_decision != stressed_decision)),
        "mean_probability_shift": float(np.mean(np.abs(stressed_probability - baseline_probability))),
    }


def fairness_report(evaluation: pd.DataFrame, sensitive_column: str = "CODE_GENDER") -> pd.DataFrame:
    frame = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "actual_default_rate": lambda truth, prediction: float(np.mean(truth)),
        },
        y_true=evaluation["TARGET"],
        y_pred=evaluation["prediction"],
        sensitive_features=evaluation[sensitive_column],
    )
    report = frame.by_group
    report.insert(0, "samples", evaluation.groupby(sensitive_column, dropna=False).size())
    return report.rename_axis(sensitive_column).reset_index()

