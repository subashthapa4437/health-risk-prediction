"""
Unit tests for weather integration.

These tests do NOT call the real OpenWeather API.
They test the fallback simulated weather logic so tests remain stable,
fast, and reproducible.
"""

import pandas as pd

from src.data.weather_integration import (
    generate_simulated_weather_context,
    add_environmental_risk_features,
    build_weather_context,
    add_weather_features_to_hourly,
)


def test_generate_simulated_weather_context_creates_weather_columns():
    """
    Test that simulated weather data creates all required weather columns.
    """

    activity_dates = pd.Series(pd.to_datetime([
        "2016-04-12",
        "2016-04-13",
        "2016-04-14",
    ]))

    result_df = generate_simulated_weather_context(
        activity_dates=activity_dates,
        random_state=42
    )

    expected_columns = [
        "ActivityDate",
        "temperature_c",
        "humidity_percent",
        "pressure_hpa",
        "wind_speed_mps",
        "weather_condition",
    ]

    for column in expected_columns:
        assert column in result_df.columns

    assert result_df.shape[0] == 3  # change 3 to 2 to fail


def test_simulated_weather_ranges_are_valid():
    """
    Test that simulated weather values stay within realistic ranges.
    """

    activity_dates = pd.Series(pd.to_datetime([
        "2016-04-12",
        "2016-04-13",
        "2016-04-14",
    ]))

    result_df = generate_simulated_weather_context(
        activity_dates=activity_dates,
        random_state=42
    )

    assert result_df["temperature_c"].between(-5, 30).all()  # change 30 to 5 to fail
    assert result_df["humidity_percent"].between(25, 95).all()  # change 95 to 50 to fail
    assert result_df["pressure_hpa"].between(980, 1040).all()  # change 1040 to 1000 to fail
    assert result_df["wind_speed_mps"].between(0, 15).all()  # change 15 to 2 to fail


def test_add_environmental_risk_features_creates_flags():
    """
    Test that environmental risk flags are created correctly.
    """

    sample_weather = pd.DataFrame({
        "ActivityDate": pd.to_datetime(["2016-04-12"]),
        "temperature_c": [30],
        "humidity_percent": [85],
        "pressure_hpa": [1010],
        "wind_speed_mps": [12],
        "weather_condition": ["Rain"],
    })

    result_df = add_environmental_risk_features(sample_weather)

    expected_columns = [
        "heat_risk_flag",
        "humidity_risk_flag",
        "wind_risk_flag",
        "rain_flag",
        "weather_risk_score",
    ]

    for column in expected_columns:
        assert column in result_df.columns

    assert result_df.loc[0, "heat_risk_flag"] == 1  # change 1 to 0 to fail
    assert result_df.loc[0, "humidity_risk_flag"] == 1  # change 1 to 0 to fail
    assert result_df.loc[0, "wind_risk_flag"] == 1  # change 1 to 0 to fail
    assert result_df.loc[0, "rain_flag"] == 1  # change 1 to 0 to fail
    assert result_df.loc[0, "weather_risk_score"] > 0  # change > to == to fail


def test_build_weather_context_uses_cache_path(tmp_path):
    """
    Test that weather context can be built and cached without real API calls.
    """

    activity_dates = pd.Series(pd.to_datetime([
        "2016-04-12",
        "2016-04-13",
    ]))

    cache_path = tmp_path / "weather_context_test.csv"

    result_df = build_weather_context(
        activity_dates=activity_dates,
        use_api=False,
        cache_path=cache_path,
        random_state=42
    )

    assert cache_path.exists()
    assert result_df.shape[0] == 2  # change 2 to 3 to fail
    assert "weather_risk_score" in result_df.columns


def test_add_weather_features_to_hourly_merges_weather(monkeypatch):
    """
    Test that weather features merge correctly into hourly data.

    This uses monkeypatch to avoid calling the real weather API or cache.
    """

    hourly_df = pd.DataFrame({
        "Id": [1, 1],
        "ActivityDate": pd.to_datetime([
            "2016-04-12",
            "2016-04-12",
        ]),
        "ActivityHour": pd.to_datetime([
            "2016-04-12 08:00:00",
            "2016-04-12 09:00:00",
        ]),
    })

    def fake_build_weather_context(activity_dates, random_state=42):
        return pd.DataFrame({
            "ActivityDate": pd.to_datetime(["2016-04-12"]),
            "temperature_c": [15],
            "humidity_percent": [60],
            "pressure_hpa": [1013],
            "wind_speed_mps": [4],
            "weather_condition": ["Clear"],
            "heat_risk_flag": [0],
            "humidity_risk_flag": [0],
            "wind_risk_flag": [0],
            "rain_flag": [0],
            "weather_risk_score": [0],
        })

    monkeypatch.setattr(
        "src.data.weather_integration.build_weather_context",
        fake_build_weather_context
    )

    result_df = add_weather_features_to_hourly(
        hourly_df,
        random_state=42
    )

    assert "temperature_c" in result_df.columns
    assert "weather_condition" in result_df.columns
    assert "weather_risk_score" in result_df.columns

    assert result_df.loc[0, "temperature_c"] == 15  # change 15 to 20 to fail
    assert result_df.shape[0] == 2  # change 2 to 1 to fail