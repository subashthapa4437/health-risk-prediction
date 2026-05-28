"""
Unit tests for hourly data pipeline.

This test file validates:
- required column checking
- hourly data cleaning
- hourly time feature engineering
- hourly behavior feature engineering
- rolling feature engineering
- synthetic lifestyle data simulation
- health risk score creation

Some assert lines include comments showing what to change when you want
to intentionally fail a test for report screenshots.
"""

import pandas as pd

from src.data.data_cleaning import (
    require_columns,
    clean_hourly_table,
    add_hourly_time_features,
    add_hourly_behavior_features,
    add_rolling_hourly_features,
)

from src.data.data_simulation import (
    generate_synthetic_daily_lifestyle_features,
)

from src.pipeline import (
    add_health_risk_features,
)


def test_require_columns_raises_error_when_column_missing():
    """
    Test that missing required columns produce a readable error.
    """

    sample_df = pd.DataFrame({
        "Id": [1],
        "ActivityHour": ["4/12/2016 1:00:00 AM"],
    })

    try:
        require_columns(
            sample_df,
            ["Id", "ActivityHour", "StepTotal"],
            "sample_table"
        )
        assert False  # Keep False; this only runs if ValueError is not raised
    except ValueError as error:
        assert "StepTotal" in str(error)  # change StepTotal to Calories to fail


def test_clean_hourly_table_removes_duplicates_and_negative_values():
    """
    Test that hourly cleaning removes:
    - duplicate records
    - negative values
    """

    sample_df = pd.DataFrame({
        "Id": [1, 1, 2],
        "ActivityHour": [
            "4/12/2016 1:00:00 AM",
            "4/12/2016 1:00:00 AM",
            "4/12/2016 2:00:00 AM",
        ],
        "StepTotal": [100, 100, -5],
    })

    result_df = clean_hourly_table(
        sample_df,
        value_columns=["StepTotal"],
        table_name="hourlySteps_merged.csv"
    )

    assert result_df.shape[0] == 1  # change 1 to 2 to fail
    assert result_df["StepTotal"].min() >= 0  # change >= to < to fail
    assert pd.api.types.is_datetime64_any_dtype(result_df["ActivityHour"])


def test_add_hourly_time_features_creates_correct_time_period():
    """
    Test that hourly time features are created correctly.
    """

    sample_df = pd.DataFrame({
        "Id": [1],
        "ActivityHour": pd.to_datetime(["2016-04-12 08:00:00"]),
        "StepTotal": [500],
        "Calories": [60],
        "TotalIntensity": [10],
        "AverageIntensity": [0.5],
    })

    result_df = add_hourly_time_features(sample_df)

    assert "ActivityDate" in result_df.columns
    assert "hour" in result_df.columns
    assert "day_of_week" in result_df.columns
    assert "is_weekend" in result_df.columns
    assert "time_period" in result_df.columns

    assert result_df.loc[0, "hour"] == 8  # change 8 to 9 to fail
    assert result_df.loc[0, "time_period"] == "Morning"  # change Morning to Night to fail


def test_add_hourly_behavior_features_creates_expected_flags():
    """
    Test that hourly behavior flags are created correctly.
    """

    sample_df = pd.DataFrame({
        "StepTotal": [0, 1000],
        "Calories": [50, 90],
        "TotalIntensity": [0, 20],
        "AverageIntensity": [0.0, 1.5],
        "time_period": ["Afternoon", "Morning"],
    })

    result_df = add_hourly_behavior_features(sample_df)

    assert "is_active_hour" in result_df.columns
    assert "is_sedentary_hour" in result_df.columns
    assert "is_high_intensity_hour" in result_df.columns
    assert "calories_per_step" in result_df.columns
    assert "hourly_behavior_risk" in result_df.columns

    assert result_df.loc[0, "is_sedentary_hour"] == 1  # change 1 to 0 to fail
    assert result_df.loc[1, "is_active_hour"] == 1  # change 1 to 0 to fail
    assert result_df.loc[0, "hourly_behavior_risk"] == 1  # change 1 to 0 to fail


def test_add_rolling_hourly_features_creates_correct_rolling_values():
    """
    Test that rolling 6-hour features are calculated correctly.
    """

    sample_df = pd.DataFrame({
        "Id": [1, 1, 1],
        "ActivityHour": pd.to_datetime([
            "2016-04-12 01:00:00",
            "2016-04-12 02:00:00",
            "2016-04-12 03:00:00",
        ]),
        "StepTotal": [100, 200, 300],
        "Calories": [50, 60, 70],
        "TotalIntensity": [1, 2, 3],
    })

    result_df = add_rolling_hourly_features(sample_df)

    assert "rolling_6hr_steps" in result_df.columns
    assert "rolling_6hr_calories" in result_df.columns
    assert "rolling_6hr_intensity" in result_df.columns

    assert result_df.loc[2, "rolling_6hr_steps"] == 600  # change 600 to 500 to fail
    assert result_df.loc[2, "rolling_6hr_calories"] == 180  # change 180 to 100 to fail


def test_generate_synthetic_daily_lifestyle_features_ranges_are_valid():
    """
    Test that synthetic lifestyle variables stay within valid ranges.
    """

    sample_df = pd.DataFrame({
        "Id": [1, 2],
        "ActivityDate": pd.to_datetime([
            "2016-04-12",
            "2016-04-13",
        ]),
        "DailySedentaryMinutes": [800, 300],
        "TotalMinutesAsleep": [300, 450],
        "DailyTotalSteps": [2000, 10000],
    })

    result_df = generate_synthetic_daily_lifestyle_features(
        sample_df,
        random_state=42
    )

    assert "screen_time_hours" in result_df.columns
    assert "caffeine_intake" in result_df.columns
    assert "stress_level" in result_df.columns
    assert "fatigue" in result_df.columns
    assert "headache" in result_df.columns
    assert "mild_illness" in result_df.columns

    assert result_df["screen_time_hours"].between(1, 12).all()  # change 12 to 5 to fail
    assert result_df["caffeine_intake"].between(0, 8).all()  # change 8 to 1 to fail
    assert result_df["stress_level"].between(1, 10).all()  # change 10 to 3 to fail


def test_add_health_risk_features_creates_valid_targets():
    """
    Test that health score and risk target variables are created correctly.
    """

    sample_df = pd.DataFrame({
        "StepTotal": [1000, 0],
        "Calories": [80, 40],
        "TotalIntensity": [20, 0],
        "AverageIntensity": [1.5, 0.0],
        "rolling_6hr_steps": [5000, 100],
        "DailyTotalSteps": [9000, 1500],
        "DailyCalories": [2500, 1700],
        "TotalMinutesAsleep": [420, 250],
        "SleepEfficiency": [0.9, 0.6],
        "DailyActiveMinutes": [180, 30],
        "stress_level": [3, 9],
        "screen_time_hours": [4, 10],
        "sedentary_hours": [6, 14],
        "is_sedentary_hour": [0, 1],
        "hourly_behavior_risk": [0, 1],
        "fatigue": [0, 1],
        "headache": [0, 1],
        "mild_illness": [0, 1],
    })

    result_df = add_health_risk_features(sample_df)

    assert "health_score" in result_df.columns
    assert "health_risk_level" in result_df.columns
    assert "health_risk_binary" in result_df.columns

    assert result_df["health_score"].between(0, 100).all()  # change 100 to 50 to fail
    assert set(result_df["health_risk_binary"].unique()).issubset({0, 1})  # change {0, 1} to {1} to fail