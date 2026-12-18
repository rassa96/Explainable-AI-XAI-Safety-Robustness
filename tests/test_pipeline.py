import pytest

from loan_ai.data import generate_demo_data
from loan_ai.model import train_model


def test_training_produces_finite_metrics_and_predictions():
    data = generate_demo_data(n_samples=1_000, seed=3)
    bundle, evaluation = train_model(data, demo_data=True, seed=3)
    probability = bundle.predict_proba(evaluation.iloc[[0]])
    assert 0 <= probability <= 1
    assert 0 <= bundle.metrics.accuracy <= 1
    assert 0 <= bundle.metrics.f1 <= 1
    assert 0 <= bundle.metrics.roc_auc <= 1


def test_target_requires_both_classes():
    data = generate_demo_data(n_samples=100, seed=4)
    data["TARGET"] = 0
    with pytest.raises(ValueError, match="both 0 and 1"):
        train_model(data, demo_data=True)

