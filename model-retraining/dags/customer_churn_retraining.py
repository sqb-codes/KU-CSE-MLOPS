from pathlib import Path
import sys

from datetime import datetime, timezone
from airflow.sdk import dag, task


# macOS project path from your previous project output.
# On Windows, replace this with your actual customer-churn-mlops folder path.
PROJECT_ROOT = Path(
    "/Users/ravikanttyagi/Documents/2026_OddSem/KIET/CS/customer-churn-mlops"
)


@dag(
    dag_id="customer_churn_retraining",
    schedule=None,  # Manual trigger while we test
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["mlops", "customer-churn"],
)
def customer_churn_retraining():

    @task
    def run_retraining():
        # Make the project package importable from its root folder.
        sys.path.insert(0, str(PROJECT_ROOT))

        # Import inside the task so the DAG parser doesn't need to load
        # the project's ML dependencies just to discover the DAG.
        from src.retraining import run_retraining_experiment

        # Runs the existing workflow: evaluate, log, and register
        # a passing candidate as challenger. It does not promote champion.
        run_retraining_experiment()

    run_retraining()


customer_churn_retraining()