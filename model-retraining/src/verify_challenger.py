import mlflow.sklearn

from src.retraining import load_and_prepare_retraining_data
from src import config


def verify_challenger_prediction():
    # Load the existing challenger through its registry alias
    # model_uri = (
    #     f"models:/{config.REGISTERED_MODEL_NAME}@"
    #     f"{config.CHALLENGER_ALIAS}"
    # )
    model_uri = (
        f"models:/{config.REGISTERED_MODEL_NAME}@"
        f"{config.CHAMPION_ALIAS}"
    )

    model = mlflow.sklearn.load_model(model_uri)

    # Use the held-out evaluation batch for a small inference smoke test
    data = load_and_prepare_retraining_data()
    X_evaluation = data["X_evaluation"]

    sample = X_evaluation.head(5)
    predictions = model.predict(sample)

    print(f"Loaded model: {model_uri}")
    print("Predictions for 5 evaluation records:")
    print(predictions)


if __name__ == "__main__":
    verify_challenger_prediction()