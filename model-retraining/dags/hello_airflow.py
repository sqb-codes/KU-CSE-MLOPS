from datetime import datetime, timezone

from airflow.sdk import dag, task


@dag(
    dag_id="hello_airflow",
    schedule=None,  # Trigger manually for now
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["learning"],
)
def hello_airflow():

    @task
    def say_hello():
        print("Hello from Apache Airflow!")

    say_hello()


hello_airflow()