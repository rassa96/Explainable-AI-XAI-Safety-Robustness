import argparse
from pathlib import Path

from loan_ai.config import DATASET_PATH, MODEL_PATH
from loan_ai.data import load_data
from loan_ai.model import augment_with_noise, train_model
from loan_ai.safety import fairness_report, robustness_report


def train(dataset_path: Path = DATASET_PATH, artifact_path: Path = MODEL_PATH, max_rows: int | None = None) -> None:
    data, is_demo = load_data(dataset_path, max_rows=max_rows)
    bundle, evaluation = train_model(data, demo_data=is_demo)
    report = robustness_report(bundle, evaluation)
    audit = fairness_report(evaluation)
    bundle.save(artifact_path)

    print(f"Dataset: {bundle.dataset_kind} ({len(data):,} rows)")
    print(f"Accuracy: {bundle.metrics.accuracy:.3f}")
    print(f"F1-score: {bundle.metrics.f1:.3f}")
    print(f"ROC AUC: {bundle.metrics.roc_auc:.3f}")
    print(f"5% perturbation stability: {report['prediction_stability']:.3f}")
    print("\nFairness audit by CODE_GENDER:")
    print(audit.to_string(index=False))
    print(f"\nSaved model to {artifact_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the safe loan AI model")
    parser.add_argument("--data", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    train(args.data, args.output, args.max_rows)


if __name__ == "__main__":
    main()

