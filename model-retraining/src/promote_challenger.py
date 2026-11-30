from mlflow.tracking import MlflowClient

from src import config
from src.model_registry import promote_to_champion


def promote_candidate():
    client = MlflowClient(
        tracking_uri=config.DEFAULT_TRACKING_URI
    )

    current_champion = promote_to_champion(
        client=client,
        version="2",
        replace_existing=False,
    )

    print("Champion alias now points to version 2.")
    print(f"Previous champion: {current_champion}")


if __name__ == "__main__":
    promote_candidate()