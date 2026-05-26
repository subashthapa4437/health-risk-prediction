"""
Main Entry Point

Run this file to build the official project.

"""


from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path


# ============================================================
# ROOT PROJECT PATH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_ZIP_PATH = RAW_DATA_DIR / "fitbit_raw_data.zip"
HOURLY_DATASET_PATH = PROCESSED_DATA_DIR / "health_risk_hourly_dataset.csv"
DEFAULT_RANDOM_STATE = 42
DEFAULT_MAX_ROWS = 30000

# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


from src.data.data_cleaning import (
    load_csv_from_zip,
    clean_hourly_table,
    clean_daily_activity,
    clean_minute_sleep_to_daily,
    merge_hourly_sources,
    add_hourly_time_features,
    add_hourly_behavior_features,
    add_rolling_hourly_features,
)



def select_final_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only final project-ready columns.
    """

    final_columns = [
        "Id",
        "ActivityHour",
        "ActivityDate",
        "hour",
        "day_of_week",
        "is_weekend",
        "time_period",
        "StepTotal",
        "Calories",
        "TotalIntensity",
        "AverageIntensity",
        "is_active_hour",
        "is_sedentary_hour",
        "is_high_intensity_hour",
        "calories_per_step",
        "hourly_behavior_risk",
        "rolling_6hr_steps",
        "rolling_6hr_calories",
        "rolling_6hr_intensity",
    ]

    return df[final_columns].copy()


def build_hourly_dataset(
    max_rows: Optional[int] = DEFAULT_MAX_ROWS,
    random_state: int = DEFAULT_RANDOM_STATE,
    save_output: bool = True
) -> pd.DataFrame:
    """
    Build the official hourly dataset.

    This function can be reused later by:
    - machine learning models
    - SQL loading scripts
    - Power BI export scripts
    - anomaly detection scripts

    Parameters
    ----------
    max_rows : Optional[int]
        Maximum rows to keep. Use None to keep all rows.

    random_state : int
        Random seed for reproducible synthetic data.

    save_output : bool
        If True, save final dataset as CSV.

    Returns
    -------
    pd.DataFrame
        Final official hourly dataset.
    """

    # Load raw Fitbit files
    steps_raw = load_csv_from_zip(RAW_ZIP_PATH, "hourlySteps_merged.csv")
    calories_raw = load_csv_from_zip(RAW_ZIP_PATH, "hourlyCalories_merged.csv")
    intensity_raw = load_csv_from_zip(RAW_ZIP_PATH, "hourlyIntensities_merged.csv")
    daily_raw = load_csv_from_zip(RAW_ZIP_PATH, "dailyActivity_merged.csv")
    sleep_raw = load_csv_from_zip(RAW_ZIP_PATH, "minuteSleep_merged.csv")

    # Clean hourly data
    steps_clean = clean_hourly_table(
        steps_raw,
        value_columns=["StepTotal"],
        table_name="hourlySteps_merged.csv"
    )

    calories_clean = clean_hourly_table(
        calories_raw,
        value_columns=["Calories"],
        table_name="hourlyCalories_merged.csv"
    )

    intensity_clean = clean_hourly_table(
        intensity_raw,
        value_columns=["TotalIntensity", "AverageIntensity"],
        table_name="hourlyIntensities_merged.csv"
    )

    # Merge hourly activity sources
    hourly_df = merge_hourly_sources(
        steps_clean,
        calories_clean,
        intensity_clean
    )

    # Add hourly engineered features
    hourly_df = add_hourly_time_features(hourly_df)
    hourly_df = add_hourly_behavior_features(hourly_df)
    hourly_df = add_rolling_hourly_features(hourly_df)

    # Merge daily context into hourly data
    final_df = hourly_df

    # Select final clean columns
    final_df = select_final_columns(final_df)

    # Sort for consistency
    final_df = final_df.sort_values(
        ["Id", "ActivityHour"]
    ).reset_index(drop=True)

    # Limit rows for SQL-friendly development
    if max_rows is not None and len(final_df) > max_rows:
        final_df = final_df.head(max_rows)

    # Save dataset
    if save_output:
        final_df.to_csv(HOURLY_DATASET_PATH, index=False)

    return final_df

def main() -> None:
    """
    Run the hourly dataset pipeline and save the final CSV.
    """

    dataset = build_hourly_dataset(
        max_rows=DEFAULT_MAX_ROWS,
        random_state=DEFAULT_RANDOM_STATE,
        save_output=True
    )

    print("Final hourly dataset created successfully.")
    print(f"Output file: {HOURLY_DATASET_PATH}")
    print(f"Final shape: {dataset.shape}")
    print(dataset.head())


if __name__ == "__main__":
    main()