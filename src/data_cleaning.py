"""
Data Cleaning Module

This module contains only data loading, cleaning, merging, and basic
hourly feature engineering functions.

It does not create synthetic variables and does not export the final dataset.
"""

from pathlib import Path
from typing import Iterable
import zipfile

import numpy as np
import pandas as pd

# check required columns
def require_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    table_name: str
) -> None:
    """
    Validate that required columns exist in a DataFrame.
    """

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: {missing_columns}"
        )

#loading zip file
def load_csv_from_zip(zip_path: Path, target_filename: str) -> pd.DataFrame:
    """
    Load one CSV file from inside the Fitbit ZIP dataset.
    """

    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        matched_files = [
            file_name
            for file_name in zip_file.namelist()
            if file_name.endswith(target_filename)
        ]

        if not matched_files:
            raise FileNotFoundError(
                f"{target_filename} was not found inside {zip_path}"
            )

        with zip_file.open(matched_files[0]) as file:
            df = pd.read_csv(file)

    return df


def clean_hourly_table(
    df: pd.DataFrame,
    value_columns: list[str],
    table_name: str
) -> pd.DataFrame:
    """
    Clean hourly Fitbit files.
    """

    require_columns(
        df,
        ["Id", "ActivityHour", *value_columns],
        table_name
    )

    clean_df = df.copy()

    clean_df["Id"] = pd.to_numeric(clean_df["Id"], errors="coerce")
    clean_df["ActivityHour"] = pd.to_datetime(
        clean_df["ActivityHour"],
        errors="coerce"
    )

    for column in value_columns:
        clean_df[column] = pd.to_numeric(
            clean_df[column],
            errors="coerce"
        ).fillna(0)

    clean_df = clean_df.dropna(subset=["Id", "ActivityHour"])
    clean_df["Id"] = clean_df["Id"].astype("int64")

    clean_df = clean_df.drop_duplicates(
        subset=["Id", "ActivityHour"]
    )

    for column in value_columns:
        clean_df = clean_df[clean_df[column] >= 0]

    return clean_df[["Id", "ActivityHour", *value_columns]]


def clean_daily_activity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean daily Fitbit activity data.
    """

    required_columns = [
        "Id",
        "ActivityDate",
        "TotalSteps",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "SedentaryMinutes",
        "Calories",
    ]

    require_columns(df, required_columns, "dailyActivity_merged.csv")

    clean_df = df.copy()

    clean_df["Id"] = pd.to_numeric(clean_df["Id"], errors="coerce")
    clean_df["ActivityDate"] = pd.to_datetime(
        clean_df["ActivityDate"],
        errors="coerce"
    )

    numeric_columns = [
        "TotalSteps",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "SedentaryMinutes",
        "Calories",
    ]

    for column in numeric_columns:
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

    clean_df = clean_df.dropna(subset=["Id", "ActivityDate"])
    clean_df["Id"] = clean_df["Id"].astype("int64")

    clean_df = clean_df.drop_duplicates(
        subset=["Id", "ActivityDate"]
    )

    for column in numeric_columns:
        clean_df[column] = clean_df[column].fillna(
            clean_df[column].median()
        )

    clean_df = clean_df[
        (clean_df["TotalSteps"] >= 0)
        & (clean_df["Calories"] > 0)
        & (clean_df["SedentaryMinutes"].between(0, 1440))
    ]

    clean_df["DailyActiveMinutes"] = (
        clean_df["VeryActiveMinutes"]
        + clean_df["FairlyActiveMinutes"]
        + clean_df["LightlyActiveMinutes"]
    )

    clean_df = clean_df.rename(
        columns={
            "TotalSteps": "DailyTotalSteps",
            "Calories": "DailyCalories",
            "SedentaryMinutes": "DailySedentaryMinutes",
        }
    )

    keep_columns = [
        "Id",
        "ActivityDate",
        "DailyTotalSteps",
        "DailyCalories",
        "DailySedentaryMinutes",
        "DailyActiveMinutes",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
    ]

    return clean_df[keep_columns]


def clean_minute_sleep_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert minute-level sleep records into daily sleep summaries.

    Assumption:
    - value == 1 means asleep
    - all sleep records count toward time in bed
    """

    require_columns(df, ["Id", "date", "value"], "minuteSleep_merged.csv")

    clean_df = df.copy()

    clean_df["Id"] = pd.to_numeric(clean_df["Id"], errors="coerce")
    clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
    clean_df["value"] = pd.to_numeric(clean_df["value"], errors="coerce")

    clean_df = clean_df.dropna(subset=["Id", "date", "value"])
    clean_df["Id"] = clean_df["Id"].astype("int64")

    clean_df["ActivityDate"] = clean_df["date"].dt.floor("D")

    time_in_bed = clean_df.groupby(
        ["Id", "ActivityDate"],
        as_index=False
    ).agg(
        TotalTimeInBed=("value", "count")
    )

    minutes_asleep = (
        clean_df[clean_df["value"] == 1]
        .groupby(["Id", "ActivityDate"], as_index=False)
        .agg(TotalMinutesAsleep=("value", "count"))
    )

    sleep_daily = time_in_bed.merge(
        minutes_asleep,
        on=["Id", "ActivityDate"],
        how="left"
    )

    sleep_daily["TotalMinutesAsleep"] = sleep_daily[
        "TotalMinutesAsleep"
    ].fillna(0)

    sleep_daily["SleepEfficiency"] = (
        sleep_daily["TotalMinutesAsleep"]
        / sleep_daily["TotalTimeInBed"]
    )

    sleep_daily["SleepEfficiency"] = sleep_daily[
        "SleepEfficiency"
    ].replace([np.inf, -np.inf], np.nan)

    sleep_daily["SleepEfficiency"] = sleep_daily[
        "SleepEfficiency"
    ].fillna(0)

    return sleep_daily


def merge_hourly_sources(
    steps_df: pd.DataFrame,
    calories_df: pd.DataFrame,
    intensity_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge hourly steps, calories, and intensity data.
    """

    hourly_df = steps_df.merge(
        calories_df,
        on=["Id", "ActivityHour"],
        how="outer"
    )

    hourly_df = hourly_df.merge(
        intensity_df,
        on=["Id", "ActivityHour"],
        how="outer"
    )

    hourly_df = hourly_df.sort_values(["Id", "ActivityHour"])

    numeric_columns = [
        "StepTotal",
        "Calories",
        "TotalIntensity",
        "AverageIntensity",
    ]

    for column in numeric_columns:
        hourly_df[column] = hourly_df[column].fillna(0)

    hourly_df = hourly_df.dropna(subset=["Id", "ActivityHour"])
    hourly_df["Id"] = hourly_df["Id"].astype("int64")

    return hourly_df


def add_hourly_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time features for SQL, Power BI, and time-series analysis.
    """

    feature_df = df.copy()

    feature_df["ActivityDate"] = feature_df["ActivityHour"].dt.floor("D")
    feature_df["hour"] = feature_df["ActivityHour"].dt.hour
    feature_df["day_of_week"] = feature_df["ActivityHour"].dt.day_name()

    feature_df["is_weekend"] = feature_df["day_of_week"].isin(
        ["Saturday", "Sunday"]
    ).astype(int)

    conditions = [
        feature_df["hour"].between(5, 11),
        feature_df["hour"].between(12, 16),
        feature_df["hour"].between(17, 21),
        feature_df["hour"].between(22, 23)
        | feature_df["hour"].between(0, 4),
    ]

    choices = ["Morning", "Afternoon", "Evening", "Night"]

    feature_df["time_period"] = np.select(
        conditions,
        choices,
        default="Unknown"
    )

    return feature_df


def add_hourly_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add hourly behavioral indicators.
    """

    feature_df = df.copy()

    feature_df["is_active_hour"] = (
        (feature_df["StepTotal"] > 0)
        | (feature_df["TotalIntensity"] > 0)
    ).astype(int)

    feature_df["is_sedentary_hour"] = (
        (feature_df["StepTotal"] == 0)
        & (feature_df["TotalIntensity"] == 0)
    ).astype(int)

    high_intensity_threshold = max(
        1.0,
        feature_df["TotalIntensity"].quantile(0.75)
    )

    feature_df["is_high_intensity_hour"] = (
        feature_df["TotalIntensity"] >= high_intensity_threshold
    ).astype(int)

    feature_df["calories_per_step"] = (
        feature_df["Calories"] / (feature_df["StepTotal"] + 1)
    )

    feature_df["hourly_behavior_risk"] = (
        (feature_df["is_sedentary_hour"] == 1)
        & (feature_df["time_period"].isin(
            ["Morning", "Afternoon", "Evening"]
        ))
    ).astype(int)

    return feature_df


def add_rolling_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling 6-hour behavior features.
    """

    feature_df = df.copy()
    feature_df = feature_df.sort_values(["Id", "ActivityHour"])

    feature_df["rolling_6hr_steps"] = (
        feature_df.groupby("Id")["StepTotal"]
        .rolling(window=6, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    feature_df["rolling_6hr_calories"] = (
        feature_df.groupby("Id")["Calories"]
        .rolling(window=6, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    feature_df["rolling_6hr_intensity"] = (
        feature_df.groupby("Id")["TotalIntensity"]
        .rolling(window=6, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    return feature_df

# =========================================================
# OUTPUTS AND INSIGHTS
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    zip_path = Path("dataset.zip")

    hourly_steps = clean_hourly_table(
        load_csv_from_zip(zip_path, "hourlySteps_merged.csv"),
        ["StepTotal"],
        "hourlySteps_merged.csv"
    )

    hourly_calories = clean_hourly_table(
        load_csv_from_zip(zip_path, "hourlyCalories_merged.csv"),
        ["Calories"],
        "hourlyCalories_merged.csv"
    )

    hourly_intensity = clean_hourly_table(
        load_csv_from_zip(zip_path, "hourlyIntensities_merged.csv"),
        ["TotalIntensity", "AverageIntensity"],
        "hourlyIntensities_merged.csv"
    )

    daily_activity = clean_daily_activity(
        load_csv_from_zip(zip_path, "dailyActivity_merged.csv")
    )

    sleep_daily = clean_minute_sleep_to_daily(
        load_csv_from_zip(zip_path, "minuteSleep_merged.csv")
    )

    # -----------------------------------------------------
    # MERGE + FEATURE ENGINEERING
    # -----------------------------------------------------

    hourly_data = merge_hourly_sources(
        hourly_steps,
        hourly_calories,
        hourly_intensity
    )

    hourly_data = add_hourly_time_features(hourly_data)

    hourly_data = add_hourly_behavior_features(hourly_data)

    hourly_data = add_rolling_hourly_features(hourly_data)

    # -----------------------------------------------------
    # BASIC OUTPUTS
    # -----------------------------------------------------

    print("\n================ SAMPLE DATA ================\n")
    print(hourly_data.head())

    print("\n================ DATASET INFO ================\n")
    print(hourly_data.info())

    print("\n================ MISSING VALUES ================\n")
    print(hourly_data.isnull().sum())

    print("\n================ SUMMARY STATISTICS ================\n")
    print(hourly_data.describe())

    # -----------------------------------------------------
    # INSIGHTS
    # -----------------------------------------------------

    print("\n================ KEY INSIGHTS ================\n")

    # Average daily steps
    avg_steps = daily_activity["DailyTotalSteps"].mean()
    print(f"Average Daily Steps: {avg_steps:.2f}")

    # Average calories burned
    avg_calories = daily_activity["DailyCalories"].mean()
    print(f"Average Daily Calories Burned: {avg_calories:.2f}")

    # Average sleep efficiency
    avg_sleep_efficiency = sleep_daily["SleepEfficiency"].mean()
    print(f"Average Sleep Efficiency: {avg_sleep_efficiency:.2%}")

    # Most active time period
    active_period = (
        hourly_data.groupby("time_period")["StepTotal"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\nAverage Steps by Time Period:")
    print(active_period)

    # Sedentary hour percentage
    sedentary_percent = (
        hourly_data["is_sedentary_hour"].mean() * 100
    )

    print(f"\nSedentary Hours Percentage: {sedentary_percent:.2f}%")

    # High intensity hour percentage
    high_intensity_percent = (
        hourly_data["is_high_intensity_hour"].mean() * 100
    )

    print(
        f"High Intensity Hours Percentage: "
        f"{high_intensity_percent:.2f}%"
    )

    # Most active weekday
    active_day = (
        hourly_data.groupby("day_of_week")["StepTotal"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\nAverage Steps by Day:")
    print(active_day)

    # Top 5 most active users
    top_users = (
        daily_activity.groupby("Id")["DailyTotalSteps"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )

    print("\nTop 5 Most Active Users:")
    print(top_users)

    print("\n================ PROCESS COMPLETED ================\n")