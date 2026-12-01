from datetime import datetime, timezone

from airflow.sdk import dag, task


@dag(
    dag_id="dependency_demo",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["learning"],
)
def dependency_demo():

    @task
    def validate_data():
        print("1. Validating data...")
        return "data_validated"

    @task
    def train_model(validation_result: str):
        print(f"2. Training model after: {validation_result}")
        return "model_trained"

    @task
    def evaluate_model(training_result: str):
        print(f"3. Evaluating model after: {training_result}")

    validation_result = validate_data()
    training_result = train_model(validation_result)
    evaluate_model(training_result)


dependency_demo()