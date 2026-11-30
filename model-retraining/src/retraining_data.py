import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRAINING_DATA_DIR = PROJECT_ROOT / "data" / "retraining"

# Columns required by our Customer Churn project.
REQUIRED_COLUMNS = {
    "customerID",
    "Churn",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
}

def load_retraining_datasets():
    """
    Load historical and incoming customer datasets.
    """

    historical = pd.read_csv(
        RETRAINING_DATA_DIR / "historical.csv"
    )

    batch_001 = pd.read_csv(
        RETRAINING_DATA_DIR / "batch_001.csv"
    )

    batch_002 = pd.read_csv(
        RETRAINING_DATA_DIR / "batch_002.csv"
    )

    return historical, batch_001, batch_002


def combine_training_data(historical, incoming_batch):
    """
    Combine historical data with a newly received batch.

    Only validated datasets are allowed.
    """

    # Validate both datasets individually.
    validate_dataset(historical, "Historical")
    validate_dataset(incoming_batch, "Incoming Batch")

    # Ensure the same customer does not occur in both.
    validate_no_customer_overlap({
        "historical": historical,
        "incoming_batch": incoming_batch
    })

    # Combine records while preserving the original columns.
    combined = pd.concat(
        [historical, incoming_batch],
        ignore_index=True
    )

    print("\nCombined training dataset created.")
    print("Total records:", len(combined))

    return combined


def validate_dataset(df, dataset_name="dataset"):
    """
    Validate the basic structure and quality of a customer dataset.

    Args:
        df: Pandas DataFrame to validate.
        dataset_name: Name used in validation messages.

    Returns:
        True if validation succeeds.

    Raises:
        ValueError if any validation check fails.
    """

    # 1. Check whether the dataset is empty.
    if df.empty:
        raise ValueError(f"{dataset_name} is empty.")

    # 2. Check whether all required columns exist.
    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing_columns}"
        )

    # 3. Check for duplicate customer IDs.
    if df["customerID"].duplicated().any():
        raise ValueError(
            f"{dataset_name} contains duplicate customer IDs."
        )

    # 4. Check for missing customer IDs.
    if df["customerID"].isna().any():
        raise ValueError(
            f"{dataset_name} contains missing customer IDs."
        )

    # 5. Check target labels.
    valid_labels = {"Yes", "No"}
    actual_labels = set(df["Churn"].dropna().unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"{dataset_name} contains invalid churn labels: {actual_labels}"
        )

    if df["Churn"].isna().any():
        raise ValueError(
            f"{dataset_name} contains missing churn labels."
        )

    print(f"{dataset_name}: validation successful!")

    return True


def validate_no_customer_overlap(datasets):
    """
    Ensure that no customer appears in more than one dataset.

    Args:
        datasets: Dictionary containing dataset names and DataFrames.

    Example:
        {
            "historical": historical_df,
            "batch_001": batch_001_df,
            "batch_002": batch_002_df
        }
    """

    # Store customer IDs already encountered.
    seen_customers = set()

    for dataset_name, df in datasets.items():

        # Extract customer IDs from the current dataset.
        current_customers = set(df["customerID"])

        # Find customers already present in another dataset.
        overlapping_customers = seen_customers.intersection(
            current_customers
        )

        if overlapping_customers:
            raise ValueError(
                f"Customer overlap found in {dataset_name}: "
                f"{len(overlapping_customers)} duplicate customers."
            )

        # Add current IDs to the collection.
        seen_customers.update(current_customers)

    print("Cross-dataset customer ID validation successful!")

    return True


def generate_data_summary(datasets):
    """
    Generate a summary of customer counts and churn distribution
    across historical and incoming datasets.

    Returns:
        Pandas DataFrame containing the summary.
    """

    summary = []

    for dataset_name, df in datasets.items():

        total_customers = len(df)

        # Count customers who churned.
        churned = (df["Churn"] == "Yes").sum()

        # Count customers who stayed.
        retained = (df["Churn"] == "No").sum()

        # Calculate churn percentage.
        churn_rate = (churned / total_customers) * 100

        summary.append({
            "dataset": dataset_name,
            "total_customers": total_customers,
            "churned": churned,
            "retained": retained,
            "churn_rate_percent": round(churn_rate, 2)
        })

    summary_df = pd.DataFrame(summary)

    return summary_df


def detect_churn_rate_shift(datasets, threshold=5.0):
    """
    Compare the churn rate of incoming batches against historical data.

    Args:
        datasets: Dictionary of dataset names and DataFrames.
        threshold: Alert threshold in percentage points.

    Returns:
        List of detected distribution changes.
    """

    historical_df = datasets["historical"]

    historical_rate = (
        (historical_df["Churn"] == "Yes").mean() * 100
    )

    alerts = []

    for dataset_name, df in datasets.items():

        # Historical data is our baseline.
        if dataset_name == "historical":
            continue

        batch_rate = (df["Churn"] == "Yes").mean() * 100

        # Calculate the absolute difference in percentage points.
        difference = abs(batch_rate - historical_rate)

        status = (
            "ALERT"
            if difference >= threshold
            else "NORMAL"
        )

        result = {
            "dataset": dataset_name,
            "historical_churn_rate": round(historical_rate, 2),
            "batch_churn_rate": round(batch_rate, 2),
            "difference_percentage_points": round(difference, 2),
            "status": status
        }

        alerts.append(result)

    return pd.DataFrame(alerts)
