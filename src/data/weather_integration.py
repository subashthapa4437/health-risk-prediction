"""
Weather Integration Module

Purpose:
This module adds environmental weather factors to the health risk dataset.

It supports two modes:

1. API mode:
   Uses OpenWeather API to retrieve weather data.

2. Fallback simulation mode:
   Generates realistic environmental variables when API access is unavailable.

Why fallback simulation is needed:
The Fitbit dataset is historical, while simple current weather APIs only provide
current conditions. Historical weather access may require OpenWeather One Call
API 3.0 subscription access.

Generated weather features:
- temperature_c
- humidity_percent
- pressure_hpa
- wind_speed_mps
- weather_condition
- heat_risk_flag
- humidity_risk_flag
- weather_risk_score
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from src.config import (
    OPENWEATHER_API_KEY,
    WEATHER_CITY,
    WEATHER_COUNTRY_CODE,
    WEATHER_UNITS,
    USE_OPENWEATHER_API,
    WEATHER_CACHE_PATH,
)


def get_coordinates_from_openweather(
    city: str,
    country_code: str,
    api_key: str,
) -> tuple[float, float]:
    """
    Convert city name into latitude and longitude using OpenWeather Geocoding API.

    Parameters
    ----------
    city : str
        City name.

    country_code : str
        Country code, such as CA for Canada.

    api_key : str
        OpenWeather API key.

    Returns
    -------
    tuple[float, float]
        Latitude and longitude.
    """

    url = "https://api.openweathermap.org/geo/1.0/direct"

    params = {
        "q": f"{city},{country_code}",
        "limit": 1,
        "appid": api_key,
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError(f"No coordinates found for {city}, {country_code}")

    latitude = float(data[0]["lat"])
    longitude = float(data[0]["lon"])

    return latitude, longitude


def fetch_historical_daily_weather(
    latitude: float,
    longitude: float,
    activity_date: pd.Timestamp,
    api_key: str,
    units: str = "metric",
) -> Optional[dict]:
    """
    Fetch historical daily weather using OpenWeather One Call API 3.0.

    This function is written defensively because API availability depends on
    the user's OpenWeather subscription.

    Parameters
    ----------
    latitude : float
        Location latitude.

    longitude : float
        Location longitude.

    activity_date : pd.Timestamp
        Date for weather retrieval.

    api_key : str
        OpenWeather API key.

    units : str
        Unit system. Use metric for Celsius.

    Returns
    -------
    Optional[dict]
        Parsed weather dictionary, or None if API call fails.
    """

    url = "https://api.openweathermap.org/data/3.0/onecall/day_summary"

    date_string = pd.to_datetime(activity_date).strftime("%Y-%m-%d")

    params = {
        "lat": latitude,
        "lon": longitude,
        "date": date_string,
        "appid": api_key,
        "units": units,
    }

    try:
        response = requests.get(url, params=params, timeout=20)

        if response.status_code != 200:
            return None

        data = response.json()

        temperature_data = data.get("temperature", {})
        humidity_data = data.get("humidity", {})
        pressure_data = data.get("pressure", {})
        wind_data = data.get("wind", {})

        temperature_c = (
            temperature_data.get("afternoon")
            or temperature_data.get("max")
            or temperature_data.get("min")
        )

        humidity_percent = (
            humidity_data.get("afternoon")
            if isinstance(humidity_data, dict)
            else humidity_data
        )

        pressure_hpa = (
            pressure_data.get("afternoon")
            if isinstance(pressure_data, dict)
            else pressure_data
        )

        wind_speed_mps = None

        if isinstance(wind_data, dict):
            max_wind = wind_data.get("max", {})
            if isinstance(max_wind, dict):
                wind_speed_mps = max_wind.get("speed")
            else:
                wind_speed_mps = wind_data.get("speed")

        weather_condition = data.get("weather_overview", "api_weather")

        return {
            "ActivityDate": pd.to_datetime(activity_date),
            "temperature_c": temperature_c,
            "humidity_percent": humidity_percent,
            "pressure_hpa": pressure_hpa,
            "wind_speed_mps": wind_speed_mps,
            "weather_condition": weather_condition,
        }

    except requests.RequestException:
        return None


def generate_simulated_weather_context(
    activity_dates: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic daily weather data when API data is unavailable.

    The Fitbit dataset dates are in spring 2016, so this simulation uses
    mild spring-like conditions suitable for a Canadian/North American context.

    Parameters
    ----------
    activity_dates : pd.Series
        Dates that require weather context.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Daily weather context.
    """

    rng = np.random.default_rng(random_state)

    unique_dates = (
        pd.to_datetime(activity_dates)
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    row_count = len(unique_dates)

    weather_df = pd.DataFrame({
        "ActivityDate": unique_dates,
    })

    # Spring-like temperature distribution in Celsius
    weather_df["temperature_c"] = np.clip(
        rng.normal(loc=12, scale=6, size=row_count),
        -5,
        30
    ).round(2)

    # Realistic humidity range
    weather_df["humidity_percent"] = np.clip(
        rng.normal(loc=62, scale=15, size=row_count),
        25,
        95
    ).round(2)

    # Typical atmospheric pressure range
    weather_df["pressure_hpa"] = np.clip(
        rng.normal(loc=1013, scale=8, size=row_count),
        980,
        1040
    ).round(2)

    # Typical daily wind speed
    weather_df["wind_speed_mps"] = np.clip(
        rng.normal(loc=4, scale=2, size=row_count),
        0,
        15
    ).round(2)

    weather_conditions = [
        "Clear",
        "Clouds",
        "Rain",
        "Mist",
        "Drizzle",
    ]

    probabilities = [0.35, 0.35, 0.15, 0.10, 0.05]

    weather_df["weather_condition"] = rng.choice(
        weather_conditions,
        size=row_count,
        p=probabilities
    )

    return weather_df


def add_environmental_risk_features(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add environmental risk indicators based on weather conditions.

    Risk logic:
    - High temperature can increase fatigue/dehydration risk.
    - High humidity can increase discomfort and fatigue.
    - Strong wind and rainy conditions may reduce outdoor activity.

    Parameters
    ----------
    weather_df : pd.DataFrame
        Daily weather data.

    Returns
    -------
    pd.DataFrame
        Weather data with risk indicators.
    """

    df = weather_df.copy()

    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce")
    df["humidity_percent"] = pd.to_numeric(df["humidity_percent"], errors="coerce")
    df["pressure_hpa"] = pd.to_numeric(df["pressure_hpa"], errors="coerce")
    df["wind_speed_mps"] = pd.to_numeric(df["wind_speed_mps"], errors="coerce")

    df["temperature_c"] = df["temperature_c"].fillna(12)
    df["humidity_percent"] = df["humidity_percent"].fillna(60)
    df["pressure_hpa"] = df["pressure_hpa"].fillna(1013)
    df["wind_speed_mps"] = df["wind_speed_mps"].fillna(4)
    df["weather_condition"] = df["weather_condition"].fillna("Unknown")

    df["heat_risk_flag"] = (df["temperature_c"] >= 28).astype(int)
    df["humidity_risk_flag"] = (df["humidity_percent"] >= 80).astype(int)
    df["wind_risk_flag"] = (df["wind_speed_mps"] >= 10).astype(int)

    df["rain_flag"] = df["weather_condition"].str.contains(
        "Rain|Drizzle|Thunderstorm",
        case=False,
        na=False
    ).astype(int)

    df["weather_risk_score"] = (
        df["heat_risk_flag"] * 2.0
        + df["humidity_risk_flag"] * 1.5
        + df["wind_risk_flag"] * 1.0
        + df["rain_flag"] * 1.0
    )

    return df


def build_weather_context(
    activity_dates: pd.Series,
    use_api: bool = USE_OPENWEATHER_API,
    api_key: str = OPENWEATHER_API_KEY,
    city: str = WEATHER_CITY,
    country_code: str = WEATHER_COUNTRY_CODE,
    units: str = WEATHER_UNITS,
    cache_path: Path = WEATHER_CACHE_PATH,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Build weather context for all unique activity dates.

    Uses OpenWeather API when enabled and available.
    Falls back to simulated environmental data when API access fails.

    Parameters
    ----------
    activity_dates : pd.Series
        Activity dates from the Fitbit dataset.

    use_api : bool
        Whether to attempt OpenWeather API retrieval.

    api_key : str
        OpenWeather API key.

    city : str
        Weather location city.

    country_code : str
        Weather location country code.

    units : str
        Weather units.

    cache_path : Path
        Local CSV cache path.

    random_state : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Weather context table.
    """

    if cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        cached_df["ActivityDate"] = pd.to_datetime(cached_df["ActivityDate"])
        return cached_df

    unique_dates = (
        pd.to_datetime(activity_dates)
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    weather_records = []

    if use_api and api_key:
        try:
            latitude, longitude = get_coordinates_from_openweather(
                city=city,
                country_code=country_code,
                api_key=api_key,
            )

            for activity_date in unique_dates:
                weather_record = fetch_historical_daily_weather(
                    latitude=latitude,
                    longitude=longitude,
                    activity_date=activity_date,
                    api_key=api_key,
                    units=units,
                )

                if weather_record is not None:
                    weather_records.append(weather_record)

        except Exception:
            weather_records = []

    if len(weather_records) == len(unique_dates):
        weather_df = pd.DataFrame(weather_records)
    else:
        weather_df = generate_simulated_weather_context(
            activity_dates=unique_dates,
            random_state=random_state,
        )

    weather_df = add_environmental_risk_features(weather_df)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_csv(cache_path, index=False)

    return weather_df


def add_weather_features_to_hourly(
    hourly_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Merge daily weather context into the hourly health risk dataset.

    Parameters
    ----------
    hourly_df : pd.DataFrame
        Hourly dataset with ActivityDate column.

    random_state : int
        Random seed for fallback simulation.

    Returns
    -------
    pd.DataFrame
        Hourly dataset enriched with environmental variables.
    """

    df = hourly_df.copy()

    df["ActivityDate"] = pd.to_datetime(df["ActivityDate"])

    weather_context = build_weather_context(
        activity_dates=df["ActivityDate"],
        random_state=random_state,
    )

    weather_context["ActivityDate"] = pd.to_datetime(
        weather_context["ActivityDate"]
    )

    final_df = df.merge(
        weather_context,
        on="ActivityDate",
        how="left"
    )

    return final_df