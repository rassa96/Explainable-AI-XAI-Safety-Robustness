from dataclasses import dataclass

import numpy as np
import pandas as pd

from loan_ai.config import HUMAN_FEATURE_NAMES
from loan_ai.model import ModelBundle


@dataclass(frozen=True)
class Explanation:
    feature: str
    contribution: float
    display_value: str


def transformed_values(bundle: ModelBundle, applicant: pd.DataFrame) -> np.ndarray:
    values = bundle.pipeline.named_steps["preprocessor"].transform(applicant)
    return np.asarray(values, dtype=float)


def explain_prediction(bundle: ModelBundle, applicant: pd.DataFrame, top_k: int = 6) -> list[Explanation]:
    import shap

    transformed = transformed_values(bundle, applicant)
    classifier = bundle.pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1])[0]
    else:
        values = np.asarray(shap_values)
        if values.ndim == 3:
            values = values[0, :, 1]
        else:
            values = values[0]

    transformed_names = bundle.pipeline.named_steps["preprocessor"].get_feature_names_out()
    input_values = applicant.iloc[0]
    ranked = np.argsort(np.abs(values))[::-1][:top_k]
    explanations: list[Explanation] = []
    for index in ranked:
        transformed_name = str(transformed_names[index])
        feature = next(
            (candidate for candidate in HUMAN_FEATURE_NAMES if candidate in transformed_name),
            transformed_name,
        )
        label = HUMAN_FEATURE_NAMES.get(feature, feature.replace("_", " "))
        if feature in applicant.columns:
            value = input_values[feature]
            if feature in {"DAYS_BIRTH", "DAYS_EMPLOYED"}:
                display = f"{abs(float(value)) / 365.25:.1f} years"
            elif pd.api.types.is_number(value):
                display = f"{float(value):,.2f}"
            else:
                display = str(value)
        else:
            display = transformed_name.replace("categorical__", "").replace("_", " ")
        explanations.append(Explanation(label, float(values[index]), display))
    return explanations


def explanation_text(explanations: list[Explanation]) -> list[str]:
    messages = []
    for item in explanations:
        direction = "increases default risk" if item.contribution > 0 else "decreases default risk"
        messages.append(f"{item.feature} ({item.display_value}) {direction} ({abs(item.contribution):.3f}).")
    return messages

