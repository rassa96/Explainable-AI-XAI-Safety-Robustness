from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from loan_ai.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    SENSITIVE_COLUMN,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    f1: float
    roc_auc: float


@dataclass
class ModelBundle:
    pipeline: Pipeline
    metrics: Metrics
    dataset_kind: str
    training_rows: int
    feature_names: list[str]
    category_values: dict[str, list[str]]

    def predict_proba(self, applicant: pd.DataFrame) -> float:
        prepared = applicant.reindex(columns=FEATURES)
        return float(self.pipeline.predict_proba(prepared)[0, 1])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError("Artifact is not a compatible ModelBundle")
        return value

    def summary(self) -> dict[str, Any]:
        result = asdict(self)
        result.pop("pipeline")
        return result


def build_pipeline(seed: int = 42) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=220,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline([("preprocessor", preprocessing), ("classifier", classifier)])


def train_model(
    data: pd.DataFrame,
    *,
    demo_data: bool,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[ModelBundle, pd.DataFrame]:
    if data[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Target column must contain both 0 and 1 classes")

    train, test = train_test_split(
        data,
        test_size=test_size,
        random_state=seed,
        stratify=data[TARGET_COLUMN],
    )
    augmented_train = pd.concat(
        [train, augment_with_noise(train, seed=seed, ratio=1.0)],
        ignore_index=True,
    )
    pipeline = build_pipeline(seed)
    pipeline.fit(augmented_train[FEATURES], augmented_train[TARGET_COLUMN])
    probabilities = pipeline.predict_proba(test[FEATURES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = Metrics(
        accuracy=float(accuracy_score(test[TARGET_COLUMN], predictions)),
        f1=float(f1_score(test[TARGET_COLUMN], predictions)),
        roc_auc=float(roc_auc_score(test[TARGET_COLUMN], probabilities)),
    )
    category_values = {
        feature: sorted(data[feature].dropna().astype(str).unique().tolist())
        for feature in CATEGORICAL_FEATURES
    }
    bundle = ModelBundle(
        pipeline=pipeline,
        metrics=metrics,
        dataset_kind="synthetic demo" if demo_data else "Home Credit",
        training_rows=len(train),
        feature_names=FEATURES,
        category_values=category_values,
    )
    held_out = test[[*FEATURES, TARGET_COLUMN, SENSITIVE_COLUMN]].copy()
    held_out["prediction_probability"] = probabilities
    held_out["prediction"] = predictions
    return bundle, held_out


def augment_with_noise(data: pd.DataFrame, *, seed: int = 42, ratio: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    copy = data.copy()
    copy[NUMERIC_FEATURES] = copy[NUMERIC_FEATURES].astype(float)
    sample_size = max(1, int(len(copy) * ratio))
    indexes = copy.index.to_numpy()[rng.choice(len(copy), size=sample_size, replace=False)]
    for column in NUMERIC_FEATURES:
        factors = rng.uniform(0.95, 1.05, len(indexes))
        copy.loc[indexes, column] = pd.to_numeric(copy.loc[indexes, column]) * factors
    return copy

