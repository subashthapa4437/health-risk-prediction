"""
MySQL Loader Module

Purpose:
This module loads the processed hourly dataset into a normalized MySQL database.

Input:
    data/processed/health_risk_hourly_dataset.csv

Output MySQL Tables:
    users
    dates
    hours
    daily_health_context
    hourly_behavior

Run:
    python -m src.database.mysql_loader
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mysql.connector import Error

from src.config import (
    HOURLY_DATASET_PATH,
    CREATE_TABLES_MYSQL_PATH,
)

from src.database.mysql_connection import (
    create_database_if_not_exists,
    get_database_connection,
)


# ============================================================
# REQUIRED PROCESSED DATASET COLUMNS
# ============================================================

REQUIRED_PROCESSED_COLUMNS = [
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


# ============================================================
# DATASET LOADING AND VALIDATION
# ============================================================

def create_date_key(date_series: pd.Series) -> pd.Series:
    """
    Create integer date keys for database joins.

    Example:
    2016-04-12 -> 20160412
    """

    return pd.to_datetime(date_series).dt.strftime("%Y%m%d").astype(int)


def validate_processed_dataset(df: pd.DataFrame) -> None:
    """
    Validate that the processed dataset contains all required columns.

    This prevents database loading with missing or incorrectly generated fields.
    """

    missing_columns = [
        column for column in REQUIRED_PROCESSED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Processed dataset is missing required columns: {missing_columns}"
        )


def load_processed_dataset(
    dataset_path: Path = HOURLY_DATASET_PATH
) -> pd.DataFrame:
    """
    Load the final processed hourly dataset from CSV.
    """

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {dataset_path}. "
            "Run `python -m src.main` first."
        )

    df = pd.read_csv(dataset_path)

    validate_processed_dataset(df)

    # Convert date/time fields into datetime format
    df["ActivityHour"] = pd.to_datetime(df["ActivityHour"])
    df["ActivityDate"] = pd.to_datetime(df["ActivityDate"])

    # Create database keys
    df["date_key"] = create_date_key(df["ActivityDate"])
    df["hour_key"] = df["hour"].astype(int)

    return df

# ============================================================
# TABLE BUILDING FUNCTIONS
# ============================================================

def build_lookup_tables(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build lookup tables:
    - users
    - dates
    - hours
    """

    users = (
        df[["Id"]]
        .drop_duplicates()
        .rename(columns={"Id": "user_id"})
        .sort_values("user_id")
        .reset_index(drop=True)
    )

    dates = (
        df[["date_key", "ActivityDate", "day_of_week", "is_weekend"]]
        .drop_duplicates()
        .rename(columns={"ActivityDate": "activity_date"})
        .sort_values("date_key")
        .reset_index(drop=True)
    )

    dates["activity_date"] = pd.to_datetime(
        dates["activity_date"]
    ).dt.strftime("%Y-%m-%d")

    hours = (
        df[["hour_key", "hour", "time_period"]]
        .drop_duplicates()
        .rename(columns={"hour": "hour_of_day"})
        .sort_values("hour_key")
        .reset_index(drop=True)
    )

    return users, dates, hours

def build_weather_context_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build weather context table.

    This table stores one row per date because weather is daily environmental context.
    """

    weather_context = df[
        [
            "date_key",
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
        ]
    ].drop_duplicates(subset=["date_key"])

    return weather_context.reset_index(drop=True)


def build_daily_context_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the daily health context table.

    This table stores one row per user per day.
    """

    daily_context = df[
        [
            "Id",
            "date_key",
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
    ].drop_duplicates(subset=["Id", "date_key"])

    daily_context = daily_context.rename(
        columns={
            "Id": "user_id",
            "DailyTotalSteps": "daily_total_steps",
            "DailyCalories": "daily_calories",
            "DailySedentaryMinutes": "daily_sedentary_minutes",
            "DailyActiveMinutes": "daily_active_minutes",
            "VeryActiveMinutes": "very_active_minutes",
            "FairlyActiveMinutes": "fairly_active_minutes",
            "LightlyActiveMinutes": "lightly_active_minutes",
            "TotalTimeInBed": "total_time_in_bed",
            "TotalMinutesAsleep": "total_minutes_asleep",
            "SleepEfficiency": "sleep_efficiency",
        }
    )

    return daily_context.reset_index(drop=True)


def build_hourly_behavior_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the hourly behavior table.

    This table stores one row per user per hour.
    """

    hourly_behavior = df[
        [
            "Id",
            "ActivityHour",
            "date_key",
            "hour_key",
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
            "health_score",
            "health_risk_level",
            "health_risk_binary",
        ]
    ].copy()

    hourly_behavior["ActivityHour"] = pd.to_datetime(
        hourly_behavior["ActivityHour"]
    ).dt.strftime("%Y-%m-%d %H:%M:%S")

    hourly_behavior = hourly_behavior.rename(
        columns={
            "Id": "user_id",
            "ActivityHour": "activity_hour",
            "StepTotal": "step_total",
            "Calories": "calories",
            "TotalIntensity": "total_intensity",
            "AverageIntensity": "average_intensity",
        }
    )

    return hourly_behavior.reset_index(drop=True)


# ============================================================
# MYSQL HELPER FUNCTIONS
# ============================================================

def convert_value_for_mysql(value: Any) -> Any:
    """
    Convert pandas/numpy values into MySQL-compatible Python values.

    MySQL connector can have issues with numpy scalar types,
    so this function converts them safely.
    """

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def prepare_dataframe_for_mysql(df: pd.DataFrame) -> list[tuple]:
    """
    Convert a DataFrame into a list of tuples ready for MySQL insertion.
    """

    clean_df = df.astype(object).where(pd.notnull(df), None)

    records = []

    for row in clean_df.itertuples(index=False, name=None):
        converted_row = tuple(
            convert_value_for_mysql(value)
            for value in row
        )
        records.append(converted_row)

    return records


def execute_schema_file(schema_path: Path = CREATE_TABLES_MYSQL_PATH) -> None:
    """
    Execute the MySQL schema file.

    This drops and recreates all project tables.
    """

    if not schema_path.exists():
        raise FileNotFoundError(f"MySQL schema file not found: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as file:
        schema_sql = file.read()

    sql_statements = [
        statement.strip()
        for statement in schema_sql.split(";")
        if statement.strip()
    ]

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        for statement in sql_statements:
            cursor.execute(statement)

        connection.commit()

        print("MySQL tables created successfully.")

    except Error as error:
        connection.rollback()
        print("Failed to execute MySQL schema.")
        print(f"Error: {error}")
        raise

    finally:
        cursor.close()
        connection.close()


def insert_dataframe(
    table_name: str,
    df: pd.DataFrame,
    batch_size: int = 1000
) -> None:
    """
    Insert a DataFrame into a MySQL table using batch inserts.

    Parameters
    ----------
    table_name : str
        Name of the MySQL table.

    df : pd.DataFrame
        DataFrame to insert.

    batch_size : int
        Number of rows inserted per batch.
    """

    if df.empty:
        print(f"No rows to insert into {table_name}.")
        return

    columns = list(df.columns)

    column_sql = ", ".join(
        f"`{column}`"
        for column in columns
    )

    placeholders = ", ".join(["%s"] * len(columns))

    insert_sql = f"""
        INSERT INTO `{table_name}` ({column_sql})
        VALUES ({placeholders})
    """

    records = prepare_dataframe_for_mysql(df)

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            cursor.executemany(insert_sql, batch)

        connection.commit()

        print(f"Inserted {len(records)} rows into {table_name}.")

    except Error as error:
        connection.rollback()
        print(f"Failed to insert rows into {table_name}.")
        print(f"Error: {error}")
        raise

    finally:
        cursor.close()
        connection.close()


def get_table_counts() -> dict[str, int]:
    """
    Return row counts for all project database tables.
    """

    table_names = [
        "users",
        "dates",
        "hours",
        "weather_context",
        "daily_health_context",
        "hourly_behavior",
    ]

    counts = {}

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        for table_name in table_names:
            cursor.execute(f"SELECT COUNT(*) FROM `{table_name}`;")
            counts[table_name] = cursor.fetchone()[0]

    finally:
        cursor.close()
        connection.close()

    return counts


# ============================================================
# MAIN DATABASE BUILD FUNCTION
# ============================================================

def build_mysql_database(
    dataset_path: Path = HOURLY_DATASET_PATH
) -> None:
    """
    Build the full normalized MySQL database.

    Steps:
    1. Create database/schema if needed
    2. Load processed CSV
    3. Build users, dates, hours, daily context, and hourly behavior tables
    4. Execute SQL schema
    5. Insert tables into MySQL
    6. Print table counts
    """

    create_database_if_not_exists()

    df = load_processed_dataset(dataset_path)

    users, dates, hours = build_lookup_tables(df)
    weather_context = build_weather_context_table(df)
    daily_context = build_daily_context_table(df)
    hourly_behavior = build_hourly_behavior_table(df)

    execute_schema_file()

    # Insert lookup tables first because other tables depend on them.
    insert_dataframe("users", users)
    insert_dataframe("dates", dates)
    insert_dataframe("hours", hours)

    # Insert analytical tables.
    insert_dataframe("weather_context", weather_context)
    insert_dataframe("daily_health_context", daily_context)
    insert_dataframe("hourly_behavior", hourly_behavior)

    counts = get_table_counts()

    print("\nMySQL database build completed successfully.")
    print("Table row counts:")

    for table_name, row_count in counts.items():
        print(f"- {table_name}: {row_count}")


def main() -> None:
    """
    Command-line entry point.
    """

    build_mysql_database()


if __name__ == "__main__":
    main()