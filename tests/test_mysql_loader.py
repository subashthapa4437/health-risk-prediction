"""
Unit tests for the MySQL loader transformation logic.

These tests do not connect to MySQL.
They only test DataFrame transformation functions before database loading.

This supports Agile development by validating logic before writing to MySQL.
"""

import pandas as pd

from src.database.mysql_loader import (
    create_date_key,
    build_lookup_tables,
    build_daily_context_table,
    build_weather_context_table,
    build_hourly_behavior_table,
)


def create_sample_processed_dataset() -> pd.DataFrame:
    """
    Create a small sample dataset similar to health_risk_hourly_dataset.csv.
    """

    return pd.DataFrame({
        "Id": [1, 1],
        "ActivityHour": pd.to_datetime([
            "2016-04-12 08:00:00",
            "2016-04-12 09:00:00",
        ]),
        "ActivityDate": pd.to_datetime([
            "2016-04-12",
            "2016-04-12",
        ]),
        "hour": [8, 9],
        "day_of_week": ["Tuesday", "Tuesday"],
        "is_weekend": [0, 0],
        "time_period": ["Morning", "Morning"],

        "StepTotal": [500, 700],
        "Calories": [60, 75],
        "TotalIntensity": [10, 12],
        "AverageIntensity": [0.5, 0.6],

        "is_active_hour": [1, 1],
        "is_sedentary_hour": [0, 0],
        "is_high_intensity_hour": [0, 1],
        "calories_per_step": [0.12, 0.10],
        "hourly_behavior_risk": [0, 0],

        "rolling_6hr_steps": [500, 1200],
        "rolling_6hr_calories": [60, 135],
        "rolling_6hr_intensity": [10, 11],

        "DailyTotalSteps": [9000, 9000],
        "DailyCalories": [2300, 2300],
        "DailySedentaryMinutes": [500, 500],
        "DailyActiveMinutes": [180, 180],
        "VeryActiveMinutes": [40, 40],
        "FairlyActiveMinutes": [30, 30],
        "LightlyActiveMinutes": [110, 110],

        "TotalTimeInBed": [480, 480],
        "TotalMinutesAsleep": [420, 420],
        "SleepEfficiency": [0.875, 0.875],
        "sleep_hours": [7.0, 7.0],
        "sedentary_hours": [8.3, 8.3],

        "screen_time_hours": [5.5, 5.5],
        "caffeine_intake": [2, 2],
        "stress_level": [4, 4],
        "fatigue": [0, 0],
        "headache": [0, 0],
        "mild_illness": [0, 0],

        "temperature_c": [15.5, 15.5],
        "humidity_percent": [60, 60],
        "pressure_hpa": [1013, 1013],
        "wind_speed_mps": [4.2, 4.2],
        "weather_condition": ["Clear", "Clear"],
        "heat_risk_flag": [0, 0],
        "humidity_risk_flag": [0, 0],
        "wind_risk_flag": [0, 0],
        "rain_flag": [0, 0],
        "weather_risk_score": [0, 0],

        "health_score": [85, 87],
        "health_risk_level": ["Healthy", "Healthy"],
        "health_risk_binary": [0, 0],
    })


def test_create_date_key_generates_integer_key():
    dates = pd.Series(pd.to_datetime(["2016-04-12"]))

    result = create_date_key(dates)

    assert result.iloc[0] == 20160412  # change 20160412 to 20160413 to fail


def test_build_lookup_tables_creates_correct_tables():
    df = create_sample_processed_dataset()
    df["date_key"] = create_date_key(df["ActivityDate"])
    df["hour_key"] = df["hour"]

    users, dates, hours = build_lookup_tables(df)

    assert users.shape[0] == 1  # change 1 to 2 to fail
    assert dates.shape[0] == 1  # change 1 to 2 to fail
    assert hours.shape[0] == 2  # change 2 to 1 to fail

    assert "user_id" in users.columns
    assert "activity_date" in dates.columns
    assert "hour_of_day" in hours.columns


def test_build_daily_context_table_creates_one_row_per_user_date():
    df = create_sample_processed_dataset()
    df["date_key"] = create_date_key(df["ActivityDate"])

    daily_context = build_daily_context_table(df)

    assert daily_context.shape[0] == 1  # change 1 to 2 to fail
    assert "daily_total_steps" in daily_context.columns
    assert "stress_level" in daily_context.columns
    assert "fatigue" in daily_context.columns


def test_build_weather_context_table_creates_one_row_per_date():
    """
    Test that weather context table creates one row per date.
    """

    df = create_sample_processed_dataset()
    df["date_key"] = create_date_key(df["ActivityDate"])

    weather_context = build_weather_context_table(df)

    assert weather_context.shape[0] == 1  # change 1 to 2 to fail
    assert "temperature_c" in weather_context.columns
    assert "humidity_percent" in weather_context.columns
    assert "weather_condition" in weather_context.columns
    assert "weather_risk_score" in weather_context.columns


def test_build_hourly_behavior_table_creates_hourly_rows():
    df = create_sample_processed_dataset()
    df["date_key"] = create_date_key(df["ActivityDate"])
    df["hour_key"] = df["hour"]

    hourly_behavior = build_hourly_behavior_table(df)

    assert hourly_behavior.shape[0] == 2  # change 2 to 1 to fail
    assert "activity_hour" in hourly_behavior.columns
    assert "step_total" in hourly_behavior.columns
    assert "health_score" in hourly_behavior.columns