from sklearn.ensemble import GradientBoostingClassifier

from src.retraining_data import (
    load_retraining_datasets,
    combine_training_data,
)
from src.preprocessing import (
    prepare_features_and_target,
    build_preprocessor,
)

import json
from pathlib import Path
import joblib

from src.trainer import build_model_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import os

# Set before importing MLflow
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.sklearn
import skops.io

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src import config
from src.model_registry import register_model


def load_and_prepare_retraining_data():
    # Load the three simulated datasets
    historical, batch_001, batch_002 = load_retraining_datasets()

    # Combine historical data with the first incoming batch
    combined_training_data = combine_training_data(
        historical,
        batch_001,
    )

    # Separate features and target for the baseline training data
    X_baseline, y_baseline = prepare_features_and_target(historical)

    # Separate features and target for candidate training data
    X_candidate, y_candidate = prepare_features_and_target(
        combined_training_data
    )

    # Keep batch_002 separate for the final evaluation
    X_evaluation, y_evaluation = prepare_features_and_target(batch_002)

    return {
        "X_baseline": X_baseline,
        "y_baseline": y_baseline,
        "X_candidate": X_candidate,
        "y_candidate": y_candidate,
        "X_evaluation": X_evaluation,
        "y_evaluation": y_evaluation,
    }


def train_baseline_and_candidate(data):
    # Build the baseline pipeline using historical data
    baseline_model = build_model_pipeline(
        data["X_baseline"],
        GradientBoostingClassifier(random_state=42),
    )

    # Train baseline only on historical data
    baseline_model.fit(
        data["X_baseline"],
        data["y_baseline"],
    )

    # Build the candidate pipeline using historical + batch_001 data
    candidate_model = build_model_pipeline(
        data["X_candidate"],
        GradientBoostingClassifier(random_state=42),
    )

    # Train candidate on the combined training data
    candidate_model.fit(
        data["X_candidate"],
        data["y_candidate"],
    )

    return baseline_model, candidate_model


def evaluate_model(model, X_evaluation, y_evaluation):
    # Generate class predictions
    predictions = model.predict(X_evaluation)

    # Get probability estimates for the positive class (Churn = 1)
    probabilities = model.predict_proba(X_evaluation)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        "accuracy": accuracy_score(y_evaluation, predictions),
        "precision": precision_score(
            y_evaluation,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_evaluation,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_evaluation,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(y_evaluation, probabilities),
    }

    return metrics


def run_retraining_experiment():
    # 1. Load and prepare the datasets
    data = load_and_prepare_retraining_data()

    # 2. Train baseline and candidate models
    baseline_model, candidate_model = train_baseline_and_candidate(data)

    # 3. Evaluate both models on the same held-out batch
    baseline_metrics = evaluate_model(
        baseline_model,
        data["X_evaluation"],
        data["y_evaluation"],
    )

    candidate_metrics = evaluate_model(
        candidate_model,
        data["X_evaluation"],
        data["y_evaluation"],
    )

    # 4. Display the comparison
    print("\nBaseline vs Candidate")
    print("-" * 60)
    print(f"{'Metric':<15}{'Baseline':>15}{'Candidate':>15}")
    print("-" * 60)

    for metric in baseline_metrics:
        print(
            f"{metric:<15}"
            f"{baseline_metrics[metric]:>15.4f}"
            f"{candidate_metrics[metric]:>15.4f}"
        )

    # 5. Apply the quality gate
    candidate_approved = check_quality_gate(
        baseline_metrics,
        candidate_metrics,
    )

    save_retraining_results(
        baseline_model,
        candidate_model,
        baseline_metrics,
        candidate_metrics,
        candidate_approved,
    )

    candidate_model_uri = log_retraining_to_mlflow(
        baseline_model,
        candidate_model,
        data,
        baseline_metrics,
        candidate_metrics,
    )

    registered_candidate = None

    if candidate_approved:
        client = MlflowClient(
            tracking_uri=config.DEFAULT_TRACKING_URI
        )

        registered_candidate = register_model(
            client,
            candidate_model_uri,
        )

        print(
            f"Registered candidate model version: "
            f"{registered_candidate.version}"
        )
    else:
        print("Candidate failed the quality gate; not registering.")

    if registered_candidate is not None:
        registered_model = client.get_registered_model(
            config.REGISTERED_MODEL_NAME
        )

        print("\nRegistry aliases")
        print("----------------")
        print(f"Challenger: {registered_model.aliases.get(config.CHALLENGER_ALIAS)}")
        print(f"Champion: {registered_model.aliases.get(config.CHAMPION_ALIAS)}")

    return {
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_approved": candidate_approved,
        "candidate_model_uri": candidate_model_uri,
        "registered_candidate": registered_candidate
    }


def check_quality_gate(baseline_metrics, candidate_metrics):
    # Candidate must not regress on either selected metric
    roc_auc_passed = (
        candidate_metrics["roc_auc"] >= baseline_metrics["roc_auc"]
    )

    f1_passed = (
        candidate_metrics["f1"] >= baseline_metrics["f1"]
    )

    candidate_approved = roc_auc_passed and f1_passed

    print("\nQuality Gate")
    print("-" * 40)
    print(f"ROC-AUC check: {'PASS' if roc_auc_passed else 'FAIL'}")
    print(f"F1-score check: {'PASS' if f1_passed else 'FAIL'}")

    if candidate_approved:
        print("Decision: Candidate is eligible for promotion.")
    else:
        print("Decision: Keep the baseline model.")

    return candidate_approved


def save_retraining_results(
    baseline_model,
    candidate_model,
    baseline_metrics,
    candidate_metrics,
    candidate_approved,
):
    # Create a dedicated folder so we don't overwrite existing model files
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "models" / "retraining"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save both models separately
    joblib.dump(baseline_model, output_dir / "baseline_model.joblib")
    joblib.dump(candidate_model, output_dir / "candidate_model.joblib")

    # Save the comparison and quality-gate decision
    report = {
        "data_note": (
            "Simulated batches partitioned from the IBM Telco "
            "Customer Churn historical dataset."
        ),
        "evaluation_batch": "batch_002.csv",
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "quality_gate": {
            "roc_auc_passed": (
                candidate_metrics["roc_auc"] >= baseline_metrics["roc_auc"]
            ),
            "f1_passed": (
                candidate_metrics["f1"] >= baseline_metrics["f1"]
            ),
            "candidate_approved": candidate_approved,
        },
    }

    with open(output_dir / "retraining_report.json", "w") as report_file:
        json.dump(report, report_file, indent=4)

    print(f"\nModels and report saved to: {output_dir}")


def log_retraining_to_mlflow(
    baseline_model,
    candidate_model,
    data,
    baseline_metrics,
    candidate_metrics,
):
    # Use the same local tracking store and experiment as train.py
    mlflow.set_tracking_uri(config.DEFAULT_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    candidate_model_uri = None

    with mlflow.start_run(run_name="churn-retraining-comparison"):
        mlflow.log_param("retraining_method", "historical_plus_batch_001")
        mlflow.log_param("evaluation_batch", "batch_002.csv")
        mlflow.log_param("data_type", "simulated_partition")

        models_to_log = [
            ("baseline", baseline_model, data["X_baseline"], baseline_metrics),
            ("candidate", candidate_model, data["X_candidate"], candidate_metrics),
        ]

        for model_name, model, X_train, metrics in models_to_log:
            with mlflow.start_run(
                run_name=model_name,
                nested=True,
            ):
                mlflow.set_tag("model_role", model_name)
                mlflow.log_metrics(metrics)

                # Use a small training sample to define the model signature
                input_example = X_train.head(5)

                trusted_types = skops.io.get_untrusted_types(
                    data=skops.io.dumps(model)
                )

                model_info = mlflow.sklearn.log_model(
                    sk_model=model,
                    name="model",
                    signature=infer_signature(
                        input_example,
                        model.predict(input_example),
                    ),
                    input_example=input_example,
                    code_paths=[str(config.PROJECT_ROOT / "src")],
                    skops_trusted_types=trusted_types,
                )

                if model_name == "candidate":
                    candidate_model_uri = model_info.model_uri

    print("\nMLflow logging completed.")
    print(f"Candidate model URI: {candidate_model_uri}")

    return candidate_model_uri


if __name__ == "__main__":
    run_retraining_experiment()