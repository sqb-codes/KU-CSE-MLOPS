from datetime import datetime, timezone

from airflow.sdk import dag, task


@dag(
    dag_id="retry_demo",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["learning"],
)
def retry_demo():

    @task(retries=2, retry_delay=__import__("datetime").timedelta(seconds=10))
    def task_with_retry():
        raise ValueError("Intentional failure to demonstrate retries")

    task_with_retry()


retry_demo()