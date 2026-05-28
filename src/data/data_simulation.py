"""
Data Simulation Module

This module contains synthetic variable generation.

Synthetic variables:
- screen_time_hours
- caffeine_intake
- stress_level
- fatigue
- headache
- mild_illness
"""

import numpy as np
import pandas as pd


def fill_missing_by_user_then_global(
    df: pd.DataFrame,
    column: str,
    default_value: float
) -> pd.Series:
    """
    Fill missing values using:
    1. user-level median
    2. global median
    3. default value
    """

    filled = df[column].copy()

    user_median = df.groupby("Id")[column].transform("median")
    filled = filled.fillna(user_median)

    global_median = filled.median()

    if pd.isna(global_median):
        global_median = default_value

    filled = filled.fillna(global_median)

    return filled


def build_daily_context(
    hourly_df: pd.DataFrame,
    daily_activity_df: pd.DataFrame,
    sleep_daily_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build daily context for every user-date found in hourly data.

    This prepares the dataset before synthetic simulation.
    """

    daily_keys = hourly_df[["Id", "ActivityDate"]].drop_duplicates()

    hourly_daily_summary = hourly_df.groupby(
        ["Id", "ActivityDate"],
        as_index=False
    ).agg(
        HourlyStepsSum=("StepTotal", "sum"),
        HourlyCaloriesSum=("Calories", "sum"),
        ActiveHours=("is_active_hour", "sum"),
        SedentaryHours=("is_sedentary_hour", "sum"),
    )

    context_df = daily_keys.merge(
        daily_activity_df,
        on=["Id", "ActivityDate"],
        how="left"
    )

    context_df = context_df.merge(
        sleep_daily_df,
        on=["Id", "ActivityDate"],
        how="left"
    )

    context_df = context_df.merge(
        hourly_daily_summary,
        on=["Id", "ActivityDate"],
        how="left"
    )

    context_df["DailyTotalSteps"] = context_df[
        "DailyTotalSteps"
    ].fillna(context_df["HourlyStepsSum"])

    context_df["DailyCalories"] = context_df[
        "DailyCalories"
    ].fillna(context_df["HourlyCaloriesSum"])

    context_df["DailySedentaryMinutes"] = context_df[
        "DailySedentaryMinutes"
    ].fillna(context_df["SedentaryHours"] * 60)

    context_df["DailyActiveMinutes"] = context_df[
        "DailyActiveMinutes"
    ].fillna(context_df["ActiveHours"] * 60)

    default_values = {
        "DailyTotalSteps": 0,
        "DailyCalories": 1800,
        "DailySedentaryMinutes": 720,
        "DailyActiveMinutes": 120,
        "VeryActiveMinutes": 0,
        "FairlyActiveMinutes": 0,
        "LightlyActiveMinutes": 60,
        "TotalTimeInBed": 480,
        "TotalMinutesAsleep": 420,
        "SleepEfficiency": 0.85,
    }

    for column, default_value in default_values.items():
        if column not in context_df.columns:
            context_df[column] = np.nan

        context_df[column] = fill_missing_by_user_then_global(
            context_df,
            column,
            default_value
        )

    context_df["SleepEfficiency"] = context_df["SleepEfficiency"].clip(0, 1)

    context_df["sleep_hours"] = context_df["TotalMinutesAsleep"] / 60
    context_df["sedentary_hours"] = context_df["DailySedentaryMinutes"] / 60

    return context_df


def generate_synthetic_daily_lifestyle_features(
    daily_context_df: pd.DataFrame,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic lifestyle and symptom features using rule-based logic.
    """

    rng = np.random.default_rng(random_state)
    feature_df = daily_context_df.copy()
    row_count = len(feature_df)

    feature_df["screen_time_hours"] = np.clip(
        rng.normal(loc=6, scale=2, size=row_count),
        1,
        12
    ).round(2)

    feature_df["caffeine_intake"] = np.clip(
        rng.poisson(lam=2, size=row_count),
        0,
        8
    )

    feature_df["stress_level"] = (
        4
        + (feature_df["DailySedentaryMinutes"] > 600).astype(int) * 2
        + (feature_df["TotalMinutesAsleep"] < 360).astype(int) * 2
        + (feature_df["screen_time_hours"] > 8).astype(int) * 1
        - (feature_df["DailyTotalSteps"] > 8000).astype(int) * 1
        + rng.normal(loc=0, scale=1, size=row_count)
    )

    feature_df["stress_level"] = np.clip(
        feature_df["stress_level"],
        1,
        10
    ).round(1)

    feature_df["fatigue"] = (
        (feature_df["TotalMinutesAsleep"] < 360)
        | (feature_df["stress_level"] >= 7)
        | (feature_df["screen_time_hours"] > 8)
    ).astype(int)

    feature_df["headache"] = (
        (feature_df["screen_time_hours"] > 8)
        | (feature_df["caffeine_intake"] >= 5)
        | (feature_df["stress_level"] >= 8)
    ).astype(int)

    feature_df["mild_illness"] = (
        (feature_df["DailyTotalSteps"] < 3000)
        & (feature_df["TotalMinutesAsleep"] < 360)
        & (feature_df["stress_level"] >= 7)
    ).astype(int)

    return feature_df