"""
Dataset Pipeline Module

This module builds the official project dataset:

    data/processed/health_risk_hourly_dataset.csv

It connects:
1. data loading
2. data cleaning
3. feature engineering
4. synthetic data generation
5. final merging
6. health risk scoring

This file is reusable later for:
- machine learning
- SQL loading
- Power BI export
- anomaly detection
- clustering
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    RAW_ZIP_PATH,
    HOURLY_DATASET_PATH,
    DEFAULT_RANDOM_STATE,
    DEFAULT_MAX_ROWS,
)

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

from src.data.data_simulation import (
    build_daily_context,
    generate_synthetic_daily_lifestyle_features,
)

from src.data.weather_integration import add_weather_features_to_hourly

def add_daily_context_to_hourly(
    hourly_df: pd.DataFrame,
    daily_context_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge simulated daily health context into hourly records.
    """

    daily_columns = [
        "Id",
        "ActivityDate",
        "DailyTotalSteps",
        "DailyCalories",
        "DailySedentaryMinutes",
        "DailyActiveMinutes",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "TotalTimeInBed",
        "TotalMinutesAsleep",
        "SleepEfficiency",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "caffeine_intake",
        "stress_level",
        "fatigue",
        "headache",
        "mild_illness",
    ]

    final_df = hourly_df.merge(
        daily_context_df[daily_columns],
        on=["Id", "ActivityDate"],
        how="left"
    )

    return final_df


def add_health_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create final health score and target variables.

    Outputs:
    - health_score
    - health_risk_level
    - health_risk_binary
    """

    feature_df = df.copy()

    # Ensure weather columns exist even during unit tests.
    weather_defaults = {
        "temperature_c": 12,
        "humidity_percent": 60,
        "pressure_hpa": 1013,
        "wind_speed_mps": 4,
        "weather_risk_score": 0,
    }

    for column, default_value in weather_defaults.items():
        if column not in feature_df.columns:
            feature_df[column] = default_value

    positive_features = [
        "StepTotal",
        "Calories",
        "TotalIntensity",
        "AverageIntensity",
        "rolling_6hr_steps",
        "DailyTotalSteps",
        "DailyCalories",
        "TotalMinutesAsleep",
        "SleepEfficiency",
        "DailyActiveMinutes",
    ]

    scaler = MinMaxScaler()

    # Positive behavior score
    positive_score = (
        scaler.fit_transform(feature_df[positive_features]).mean(axis=1) * 50
    )

    # Risk penalty score
    negative_score = (
        feature_df["stress_level"] * 2.0
        + feature_df["screen_time_hours"] * 1.2
        + feature_df["sedentary_hours"] * 1.0
        + feature_df["is_sedentary_hour"] * 4.0
        + feature_df["hourly_behavior_risk"] * 5.0
        + feature_df["weather_risk_score"] * 2.0
        + feature_df["fatigue"] * 5.0
        + feature_df["headache"] * 5.0
        + feature_df["mild_illness"] * 8.0
    )

    # Final score between 0 and 100
    feature_df["health_score"] = np.clip(
        100 - negative_score + positive_score,
        0,
        100
    ).round(2)

    # Multi-class risk target
    feature_df["health_risk_level"] = pd.cut(
        feature_df["health_score"],
        bins=[-1, 59, 79, 100],
        labels=["High Risk", "Moderate Risk", "Healthy"]
    ).astype(str)

    # Binary classification target
    feature_df["health_risk_binary"] = (
        feature_df["health_risk_level"] == "High Risk"
    ).astype(int)

    return feature_df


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
        "DailyTotalSteps",
        "DailyCalories",
        "DailySedentaryMinutes",
        "DailyActiveMinutes",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "TotalTimeInBed",
        "TotalMinutesAsleep",
        "SleepEfficiency",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "caffeine_intake",
        "stress_level",
        "fatigue",
        "headache",
        "mild_illness",
        "temperature_c",
        "humidity_percent",
        "pressure_hpa",
        "wind_speed_mps",
        "weather_condition",
        "heat_risk_flag",
        "humidity_risk_flag",
        "wind_risk_flag",
        "rain_flag",
        "weather_risk_score",
        "health_score",
        "health_risk_level",
        "health_risk_binary",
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

    # Clean daily context data
    daily_clean = clean_daily_activity(daily_raw)
    sleep_daily = clean_minute_sleep_to_daily(sleep_raw)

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

    # Build daily context
    daily_context = build_daily_context(
        hourly_df,
        daily_clean,
        sleep_daily
    )

    # Generate synthetic lifestyle variables
    daily_context = generate_synthetic_daily_lifestyle_features(
        daily_context,
        random_state=random_state
    )

    # Merge daily context into hourly data
    final_df = add_daily_context_to_hourly(
        hourly_df,
        daily_context
    )

    # Add environmental weather features before calculating health risk.
    final_df = add_weather_features_to_hourly(
        final_df,
        random_state=random_state
    )

    # Create health risk score and target variables
    final_df = add_health_risk_features(final_df)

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