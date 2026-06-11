"""
Model and Analysis Output Loader

Purpose:
This script loads final analysis and model output CSV files into MySQL so that
Power BI can use them directly from the database.

Why this file is needed:
- Analysis/model scripts save output files as CSV.
- Power BI will connect to MySQL.
- Therefore, all important outputs should be imported into MySQL tables.

This loader imports outputs from:
1. Health risk prediction model
2. Tuned health risk prediction model
3. Multi-output health outcome model
4. Time-series analysis
5. Lifestyle clustering
6. Behavioral anomaly detection

Run:
    python -m src.database.model_output_loader
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ROOT_DIR
from src.database.mysql_connection import get_database_connection


# ============================================================
# SETTINGS
# ============================================================

# During development, keep this True so table schemas are refreshed.
# Later, when Power BI dashboard is finalized, you can change this to False.
RECREATE_OUTPUT_TABLES = True


# ============================================================
# INPUT FILE PATHS
# ============================================================

REPORTS_DIR = ROOT_DIR / "reports"

MODEL_REPORT_DIR = REPORTS_DIR / "models"
TUNING_REPORT_DIR = REPORTS_DIR / "model_tuning"
TIME_SERIES_REPORT_DIR = REPORTS_DIR / "time_series"
CLUSTER_REPORT_DIR = REPORTS_DIR / "clustering"
ANOMALY_REPORT_DIR = REPORTS_DIR / "anomalies"


# Model outputs
HEALTH_RISK_PREDICTIONS_PATH = MODEL_REPORT_DIR / "health_risk_predictions.csv"
HEALTH_RISK_MODEL_COMPARISON_PATH = MODEL_REPORT_DIR / "health_risk_model_comparison.csv"

# Tuned model output
TUNED_MODEL_COMPARISON_PATH = TUNING_REPORT_DIR / "tuned_health_risk_model_comparison.csv"

MULTI_OUTPUT_PREDICTIONS_PATH = MODEL_REPORT_DIR / "multi_output_predictions.csv"
MULTI_OUTPUT_MODEL_COMPARISON_PATH = MODEL_REPORT_DIR / "multi_output_model_comparison.csv"
MULTI_OUTPUT_TARGET_METRICS_PATH = MODEL_REPORT_DIR / "multi_output_target_metrics.csv"


# Time-series outputs
DAILY_TIME_SERIES_PATH = TIME_SERIES_REPORT_DIR / "daily_time_series_summary.csv"
ROLLING_TIME_SERIES_PATH = TIME_SERIES_REPORT_DIR / "rolling_7day_time_series_summary.csv"
HOURLY_TIME_PERIOD_PATH = TIME_SERIES_REPORT_DIR / "hourly_time_period_summary.csv"


# Clustering outputs
CLUSTER_ASSIGNMENTS_PATH = CLUSTER_REPORT_DIR / "lifestyle_cluster_assignments.csv"
CLUSTER_PROFILE_PATH = CLUSTER_REPORT_DIR / "lifestyle_cluster_profile_summary.csv"


# Anomaly outputs
ANOMALY_RECORDS_PATH = ANOMALY_REPORT_DIR / "behavioral_anomaly_records.csv"
ANOMALY_SUMMARY_PATH = ANOMALY_REPORT_DIR / "anomaly_detection_summary.csv"
ANOMALY_FEATURE_PROFILE_PATH = ANOMALY_REPORT_DIR / "anomaly_feature_profile.csv"
ZSCORE_ANOMALY_SUMMARY_PATH = ANOMALY_REPORT_DIR / "zscore_anomaly_summary.csv"


# ============================================================
# TERMINAL HELPERS
# ============================================================

def print_section(title: str) -> None:
    """
    Print a clean section title in the terminal.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_skip(path: Path) -> None:
    """
    Print skipped file message.
    """

    print(f"Skipped because file was not found: {path}")


# ============================================================
# DATABASE TABLE CREATION
# ============================================================

def drop_output_tables(connection) -> None:
    """
    Drop output tables before recreating them.

    These tables are generated outputs, so it is safe to recreate them during
    development.
    """

    tables = [
        "health_risk_model_predictions",
        "multi_output_predictions",
        "model_comparison",
        "multi_output_target_metrics",

        "time_series_daily_summary",
        "time_series_rolling_summary",
        "time_series_hourly_summary",

        "lifestyle_cluster_assignments",
        "lifestyle_cluster_profile",

        "behavioral_anomaly_records",
        "anomaly_detection_summary",
        "anomaly_feature_profile",
        "zscore_anomaly_summary",
    ]

    cursor = connection.cursor()

    for table in tables:
        cursor.execute(f"DROP TABLE IF EXISTS {table};")

    connection.commit()
    cursor.close()


def create_output_tables(connection) -> None:
    """
    Create all MySQL output tables for Power BI.
    """

    if RECREATE_OUTPUT_TABLES:
        drop_output_tables(connection)

    cursor = connection.cursor()

    # ========================================================
    # MODEL OUTPUT TABLES
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS health_risk_model_predictions (
            prediction_id INT AUTO_INCREMENT PRIMARY KEY,
            user_id BIGINT,
            activity_hour DATETIME,
            actual_health_risk INT,
            predicted_health_risk INT,
            predicted_probability DOUBLE,
            model_name VARCHAR(100),
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS multi_output_predictions (
            prediction_id INT AUTO_INCREMENT PRIMARY KEY,
            user_id BIGINT,
            activity_hour DATETIME,
            model_name VARCHAR(100),

            actual_headache INT,
            predicted_headache INT,
            probability_headache DOUBLE,

            actual_fatigue INT,
            predicted_fatigue INT,
            probability_fatigue DOUBLE,

            actual_mild_illness INT,
            predicted_mild_illness INT,
            probability_mild_illness DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS model_comparison (
            comparison_id INT AUTO_INCREMENT PRIMARY KEY,
            model_task VARCHAR(150),
            model_name VARCHAR(150),

            train_f1 DOUBLE,
            test_accuracy DOUBLE,
            test_precision DOUBLE,
            test_recall DOUBLE,
            test_f1 DOUBLE,
            roc_auc DOUBLE,
            train_test_f1_gap DOUBLE,
            cv_f1_mean DOUBLE,
            cv_f1_std DOUBLE,

            subset_accuracy DOUBLE,
            hamming_loss DOUBLE,
            train_mean_f1 DOUBLE,
            test_mean_f1 DOUBLE,

            fit_status VARCHAR(150),
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS multi_output_target_metrics (
            metric_id INT AUTO_INCREMENT PRIMARY KEY,
            model_name VARCHAR(150),
            target_name VARCHAR(100),
            accuracy DOUBLE,
            precision_score DOUBLE,
            recall_score DOUBLE,
            f1_score DOUBLE,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # ========================================================
    # TIME-SERIES OUTPUT TABLES
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS time_series_daily_summary (
            summary_id INT AUTO_INCREMENT PRIMARY KEY,
            activity_date DATE,

            record_count INT,
            average_health_score DOUBLE,
            high_risk_rate DOUBLE,

            average_steps DOUBLE,
            average_calories DOUBLE,
            average_total_intensity DOUBLE,
            average_rolling_6hr_steps DOUBLE,
            average_rolling_6hr_intensity DOUBLE,

            average_daily_active_minutes DOUBLE,
            average_daily_sedentary_minutes DOUBLE,

            average_sleep_hours DOUBLE,
            average_sedentary_hours DOUBLE,
            average_screen_time_hours DOUBLE,
            average_stress_level DOUBLE,

            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,
            average_weather_risk_score DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS time_series_rolling_summary (
            summary_id INT AUTO_INCREMENT PRIMARY KEY,
            activity_date DATE,

            record_count INT,
            average_health_score DOUBLE,
            high_risk_rate DOUBLE,
            average_steps DOUBLE,
            average_calories DOUBLE,
            average_total_intensity DOUBLE,
            average_rolling_6hr_steps DOUBLE,
            average_rolling_6hr_intensity DOUBLE,
            average_daily_active_minutes DOUBLE,
            average_daily_sedentary_minutes DOUBLE,
            average_sleep_hours DOUBLE,
            average_sedentary_hours DOUBLE,
            average_screen_time_hours DOUBLE,
            average_stress_level DOUBLE,
            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,
            average_weather_risk_score DOUBLE,

            rolling_7day_average_health_score DOUBLE,
            rolling_7day_high_risk_rate DOUBLE,
            rolling_7day_average_steps DOUBLE,
            rolling_7day_average_daily_active_minutes DOUBLE,
            rolling_7day_average_daily_sedentary_minutes DOUBLE,
            rolling_7day_average_sleep_hours DOUBLE,
            rolling_7day_average_sedentary_hours DOUBLE,
            rolling_7day_average_screen_time_hours DOUBLE,
            rolling_7day_average_stress_level DOUBLE,
            rolling_7day_headache_rate DOUBLE,
            rolling_7day_fatigue_rate DOUBLE,
            rolling_7day_mild_illness_rate DOUBLE,
            rolling_7day_average_weather_risk_score DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS time_series_hourly_summary (
            summary_id INT AUTO_INCREMENT PRIMARY KEY,
            hour INT,
            time_period VARCHAR(50),

            record_count INT,
            average_health_score DOUBLE,
            high_risk_rate DOUBLE,
            average_steps DOUBLE,
            average_intensity DOUBLE,
            average_stress_level DOUBLE,
            average_sleep_hours DOUBLE,
            average_screen_time_hours DOUBLE,
            fatigue_rate DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # ========================================================
    # CLUSTERING OUTPUT TABLES
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS lifestyle_cluster_assignments (
            assignment_id INT AUTO_INCREMENT PRIMARY KEY,
            user_id BIGINT,
            activity_date DATE,

            cluster_id INT,
            cluster_name VARCHAR(150),

            average_health_score DOUBLE,
            high_risk_rate DOUBLE,
            daily_total_steps DOUBLE,
            daily_active_minutes DOUBLE,
            sleep_hours DOUBLE,
            sedentary_hours DOUBLE,
            screen_time_hours DOUBLE,
            stress_level DOUBLE,
            average_weather_risk DOUBLE,
            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS lifestyle_cluster_profile (
            profile_id INT AUTO_INCREMENT PRIMARY KEY,
            cluster_id INT,
            cluster_name VARCHAR(150),
            record_count INT,

            average_hourly_steps DOUBLE,
            daily_total_steps DOUBLE,
            daily_active_minutes DOUBLE,
            daily_sedentary_minutes DOUBLE,
            sleep_hours DOUBLE,
            sedentary_hours DOUBLE,
            screen_time_hours DOUBLE,
            caffeine_intake DOUBLE,
            stress_level DOUBLE,
            average_weather_risk DOUBLE,
            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,
            average_health_score DOUBLE,
            high_risk_rate DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # ========================================================
    # ANOMALY OUTPUT TABLES
    # ========================================================

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS behavioral_anomaly_records (
            anomaly_id INT AUTO_INCREMENT PRIMARY KEY,
            user_id BIGINT,
            activity_date DATE,

            is_anomaly INT,
            anomaly_score DOUBLE,
            anomaly_rank INT,

            is_zscore_anomaly INT,
            zscore_anomaly_count INT,
            max_absolute_zscore DOUBLE,
            strongest_zscore_feature VARCHAR(150),

            average_health_score DOUBLE,
            high_risk_rate DOUBLE,
            daily_total_steps DOUBLE,
            daily_active_minutes DOUBLE,
            daily_sedentary_minutes DOUBLE,
            sleep_hours DOUBLE,
            sedentary_hours DOUBLE,
            screen_time_hours DOUBLE,
            stress_level DOUBLE,
            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,
            average_weather_risk DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS anomaly_detection_summary (
            summary_id INT AUTO_INCREMENT PRIMARY KEY,

            total_user_day_records INT,
            isolation_forest_anomaly_count INT,
            isolation_forest_anomaly_rate DOUBLE,
            zscore_anomaly_count INT,
            zscore_anomaly_rate DOUBLE,

            average_health_score_normal DOUBLE,
            average_health_score_anomaly DOUBLE,
            high_risk_rate_normal DOUBLE,
            high_risk_rate_anomaly DOUBLE,
            average_stress_normal DOUBLE,
            average_stress_anomaly DOUBLE,
            average_sleep_normal DOUBLE,
            average_sleep_anomaly DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS anomaly_feature_profile (
            profile_id INT AUTO_INCREMENT PRIMARY KEY,
            is_anomaly INT,
            record_type VARCHAR(50),

            average_health_score DOUBLE,
            high_risk_rate DOUBLE,
            daily_total_steps DOUBLE,
            daily_active_minutes DOUBLE,
            daily_sedentary_minutes DOUBLE,
            sleep_hours DOUBLE,
            sedentary_hours DOUBLE,
            screen_time_hours DOUBLE,
            caffeine_intake DOUBLE,
            stress_level DOUBLE,
            headache_rate DOUBLE,
            fatigue_rate DOUBLE,
            mild_illness_rate DOUBLE,
            average_weather_risk DOUBLE,

            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS zscore_anomaly_summary (
            zscore_id INT AUTO_INCREMENT PRIMARY KEY,
            feature_name VARCHAR(150),
            zscore_threshold DOUBLE,
            anomaly_count INT,
            anomaly_rate DOUBLE,
            max_absolute_zscore DOUBLE,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    connection.commit()
    cursor.close()


# ============================================================
# DATA CLEANING HELPERS
# ============================================================

def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    """
    Read CSV file if it exists. Otherwise return None.
    """

    if not path.exists():
        print_skip(path)
        return None

    return pd.read_csv(path)


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Ensure all expected columns exist.

    Missing columns are added with None values.
    Extra columns are removed.
    """

    df = df.copy()

    for column in columns:
        if column not in df.columns:
            df[column] = None

    return df[columns]


def rename_columns_if_present(
    df: pd.DataFrame,
    rename_map: dict[str, str],
) -> pd.DataFrame:
    """
    Rename columns only if they exist.
    """

    valid_map = {
        old: new
        for old, new in rename_map.items()
        if old in df.columns
    }

    return df.rename(columns=valid_map)


def format_datetime_column(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """
    Convert a datetime column into MySQL DATETIME string format.
    """

    df = df.copy()

    if column_name in df.columns:
        df[column_name] = pd.to_datetime(df[column_name], errors="coerce")
        df[column_name] = df[column_name].dt.strftime("%Y-%m-%d %H:%M:%S")
        df[column_name] = df[column_name].replace({"NaT": None})

    return df


def format_date_column(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """
    Convert a date column into MySQL DATE string format.
    """

    df = df.copy()

    if column_name in df.columns:
        df[column_name] = pd.to_datetime(df[column_name], errors="coerce")
        df[column_name] = df[column_name].dt.strftime("%Y-%m-%d")
        df[column_name] = df[column_name].replace({"NaT": None})

    return df


def clean_dataframe_for_mysql(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pandas/numpy missing values into None for MySQL insertion.
    """

    df = df.copy()
    df = df.astype(object)
    df = df.where(pd.notnull(df), None)

    return df


def normalize_mysql_value(value: Any) -> Any:
    """
    Convert numpy/pandas scalar values into Python-native values.
    """

    if value is None:
        return None

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def insert_dataframe(
    connection,
    df: pd.DataFrame,
    table_name: str,
    truncate_before_load: bool = True,
) -> None:
    """
    Insert a DataFrame into MySQL.

    Parameters
    ----------
    connection:
        MySQL connection.

    df:
        DataFrame to insert.

    table_name:
        Target MySQL table.

    truncate_before_load:
        If True, old rows are removed before inserting new output rows.
    """

    if df is None or df.empty:
        print(f"No rows to insert into {table_name}.")
        return

    df = clean_dataframe_for_mysql(df)

    cursor = connection.cursor()

    if truncate_before_load:
        cursor.execute(f"TRUNCATE TABLE `{table_name}`;")

    columns = list(df.columns)

    column_sql = ", ".join([f"`{column}`" for column in columns])
    placeholder_sql = ", ".join(["%s"] * len(columns))

    insert_sql = f"""
        INSERT INTO `{table_name}` ({column_sql})
        VALUES ({placeholder_sql});
    """

    records = []

    for row in df.itertuples(index=False, name=None):
        records.append(
            tuple(normalize_mysql_value(value) for value in row)
        )

    cursor.executemany(insert_sql, records)

    connection.commit()
    cursor.close()

    print(f"Loaded {len(df)} rows into {table_name}.")


# ============================================================
# MODEL OUTPUT LOADERS
# ============================================================

def load_health_risk_predictions(connection) -> None:
    """
    Load health risk model prediction records.
    """

    df = read_csv_if_exists(HEALTH_RISK_PREDICTIONS_PATH)

    if df is None:
        return

    expected_columns = [
        "user_id",
        "activity_hour",
        "actual_health_risk",
        "predicted_health_risk",
        "predicted_probability",
        "model_name",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_datetime_column(df, "activity_hour")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="health_risk_model_predictions",
    )


def load_multi_output_predictions(connection) -> None:
    """
    Load multi-output prediction records.
    """

    df = read_csv_if_exists(MULTI_OUTPUT_PREDICTIONS_PATH)

    if df is None:
        return

    expected_columns = [
        "user_id",
        "activity_hour",
        "model_name",

        "actual_headache",
        "predicted_headache",
        "probability_headache",

        "actual_fatigue",
        "predicted_fatigue",
        "probability_fatigue",

        "actual_mild_illness",
        "predicted_mild_illness",
        "probability_mild_illness",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_datetime_column(df, "activity_hour")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="multi_output_predictions",
    )


def prepare_model_comparison_dataframe(
    df: pd.DataFrame,
    model_task: str,
) -> pd.DataFrame:
    """
    Standardize model comparison files into one schema.

    Fix:
    Some CSV files save columns as:
        accuracy, precision, recall, f1_score

    But MySQL table expects:
        test_accuracy, test_precision, test_recall, test_f1

    This function maps them correctly before loading.
    """

    df = df.copy()

    df = rename_columns_if_present(
        df,
        {
            # Main health risk model output
            "accuracy": "test_accuracy",
            "precision": "test_precision",
            "recall": "test_recall",
            "f1_score": "test_f1",

            # Tuned model output
            "test_f1_score": "test_f1",
            "test_roc_auc": "roc_auc",

            # Training / diagnostics if available
            "train_f1_score": "train_f1",
            "train_test_gap": "train_test_f1_gap",
            "f1_gap": "train_test_f1_gap",

            # Cross-validation if available
            "cv_mean": "cv_f1_mean",
            "cv_std": "cv_f1_std",

            # Multi-output possible naming
            "mean_train_f1": "train_mean_f1",
            "mean_test_f1": "test_mean_f1",
        },
    )

    if "model_task" not in df.columns:
        df.insert(0, "model_task", model_task)
    else:
        df["model_task"] = model_task

    standard_columns = [
        "model_task",
        "model_name",

        "train_f1",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "roc_auc",
        "train_test_f1_gap",
        "cv_f1_mean",
        "cv_f1_std",

        "subset_accuracy",
        "hamming_loss",
        "train_mean_f1",
        "test_mean_f1",

        "fit_status",
    ]

    df = ensure_columns(df, standard_columns)

    return df


def load_model_comparison(connection) -> None:
    """
    Load health risk, tuned health risk, and multi-output model comparison results.
    """

    comparison_frames = []

    # Main health risk classification results
    health_df = read_csv_if_exists(HEALTH_RISK_MODEL_COMPARISON_PATH)

    if health_df is not None:
        health_df = prepare_model_comparison_dataframe(
            df=health_df,
            model_task="Health Risk Classification",
        )
        comparison_frames.append(health_df)

    # Tuned health risk classification results
    tuned_df = read_csv_if_exists(TUNED_MODEL_COMPARISON_PATH)

    if tuned_df is not None:
        tuned_df = prepare_model_comparison_dataframe(
            df=tuned_df,
            model_task="Tuned Health Risk Classification",
        )
        comparison_frames.append(tuned_df)

    # Multi-output symptom prediction results
    multi_df = read_csv_if_exists(MULTI_OUTPUT_MODEL_COMPARISON_PATH)

    if multi_df is not None:
        multi_df = prepare_model_comparison_dataframe(
            df=multi_df,
            model_task="Multi-Output Symptom Prediction",
        )
        comparison_frames.append(multi_df)

    if not comparison_frames:
        print("No model comparison files found.")
        return

    final_df = pd.concat(comparison_frames, ignore_index=True)

    insert_dataframe(
        connection=connection,
        df=final_df,
        table_name="model_comparison",
    )


def load_multi_output_target_metrics(connection) -> None:
    """
    Load per-target metrics for multi-output prediction.
    """

    df = read_csv_if_exists(MULTI_OUTPUT_TARGET_METRICS_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "target": "target_name",
            "precision": "precision_score",
            "recall": "recall_score",
        },
    )

    expected_columns = [
        "model_name",
        "target_name",
        "accuracy",
        "precision_score",
        "recall_score",
        "f1_score",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="multi_output_target_metrics",
    )


# ============================================================
# TIME-SERIES OUTPUT LOADERS
# ============================================================

def load_time_series_daily_summary(connection) -> None:
    """
    Load daily time-series summary into MySQL.
    """

    df = read_csv_if_exists(DAILY_TIME_SERIES_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "ActivityDate": "activity_date",
        },
    )

    expected_columns = [
        "activity_date",
        "record_count",
        "average_health_score",
        "high_risk_rate",
        "average_steps",
        "average_calories",
        "average_total_intensity",
        "average_rolling_6hr_steps",
        "average_rolling_6hr_intensity",
        "average_daily_active_minutes",
        "average_daily_sedentary_minutes",
        "average_sleep_hours",
        "average_sedentary_hours",
        "average_screen_time_hours",
        "average_stress_level",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
        "average_weather_risk_score",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_date_column(df, "activity_date")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="time_series_daily_summary",
    )


def load_time_series_rolling_summary(connection) -> None:
    """
    Load rolling 7-day time-series summary into MySQL.
    """

    df = read_csv_if_exists(ROLLING_TIME_SERIES_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "ActivityDate": "activity_date",
        },
    )

    expected_columns = [
        "activity_date",
        "record_count",
        "average_health_score",
        "high_risk_rate",
        "average_steps",
        "average_calories",
        "average_total_intensity",
        "average_rolling_6hr_steps",
        "average_rolling_6hr_intensity",
        "average_daily_active_minutes",
        "average_daily_sedentary_minutes",
        "average_sleep_hours",
        "average_sedentary_hours",
        "average_screen_time_hours",
        "average_stress_level",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
        "average_weather_risk_score",

        "rolling_7day_average_health_score",
        "rolling_7day_high_risk_rate",
        "rolling_7day_average_steps",
        "rolling_7day_average_daily_active_minutes",
        "rolling_7day_average_daily_sedentary_minutes",
        "rolling_7day_average_sleep_hours",
        "rolling_7day_average_sedentary_hours",
        "rolling_7day_average_screen_time_hours",
        "rolling_7day_average_stress_level",
        "rolling_7day_headache_rate",
        "rolling_7day_fatigue_rate",
        "rolling_7day_mild_illness_rate",
        "rolling_7day_average_weather_risk_score",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_date_column(df, "activity_date")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="time_series_rolling_summary",
    )


def load_time_series_hourly_summary(connection) -> None:
    """
    Load hourly/time-period summary into MySQL.
    """

    df = read_csv_if_exists(HOURLY_TIME_PERIOD_PATH)

    if df is None:
        return

    expected_columns = [
        "hour",
        "time_period",
        "record_count",
        "average_health_score",
        "high_risk_rate",
        "average_steps",
        "average_intensity",
        "average_stress_level",
        "average_sleep_hours",
        "average_screen_time_hours",
        "fatigue_rate",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="time_series_hourly_summary",
    )


# ============================================================
# CLUSTERING OUTPUT LOADERS
# ============================================================

def load_lifestyle_cluster_assignments(connection) -> None:
    """
    Load lifestyle cluster assignments.
    """

    df = read_csv_if_exists(CLUSTER_ASSIGNMENTS_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "Id": "user_id",
            "ActivityDate": "activity_date",
        },
    )

    expected_columns = [
        "user_id",
        "activity_date",
        "cluster_id",
        "cluster_name",
        "average_health_score",
        "high_risk_rate",
        "daily_total_steps",
        "daily_active_minutes",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "stress_level",
        "average_weather_risk",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_date_column(df, "activity_date")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="lifestyle_cluster_assignments",
    )


def load_lifestyle_cluster_profile(connection) -> None:
    """
    Load lifestyle cluster profile summary.
    """

    df = read_csv_if_exists(CLUSTER_PROFILE_PATH)

    if df is None:
        return

    expected_columns = [
        "cluster_id",
        "cluster_name",
        "record_count",
        "average_hourly_steps",
        "daily_total_steps",
        "daily_active_minutes",
        "daily_sedentary_minutes",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "caffeine_intake",
        "stress_level",
        "average_weather_risk",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
        "average_health_score",
        "high_risk_rate",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="lifestyle_cluster_profile",
    )


# ============================================================
# ANOMALY OUTPUT LOADERS
# ============================================================

def load_behavioral_anomaly_records(connection) -> None:
    """
    Load user-day behavioral anomaly records.
    """

    df = read_csv_if_exists(ANOMALY_RECORDS_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "Id": "user_id",
            "ActivityDate": "activity_date",
        },
    )

    expected_columns = [
        "user_id",
        "activity_date",
        "is_anomaly",
        "anomaly_score",
        "anomaly_rank",
        "is_zscore_anomaly",
        "zscore_anomaly_count",
        "max_absolute_zscore",
        "strongest_zscore_feature",
        "average_health_score",
        "high_risk_rate",
        "daily_total_steps",
        "daily_active_minutes",
        "daily_sedentary_minutes",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "stress_level",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
        "average_weather_risk",
    ]

    df = ensure_columns(df, expected_columns)
    df = format_date_column(df, "activity_date")

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="behavioral_anomaly_records",
    )


def load_anomaly_detection_summary(connection) -> None:
    """
    Load anomaly detection summary.
    """

    df = read_csv_if_exists(ANOMALY_SUMMARY_PATH)

    if df is None:
        return

    expected_columns = [
        "total_user_day_records",
        "isolation_forest_anomaly_count",
        "isolation_forest_anomaly_rate",
        "zscore_anomaly_count",
        "zscore_anomaly_rate",
        "average_health_score_normal",
        "average_health_score_anomaly",
        "high_risk_rate_normal",
        "high_risk_rate_anomaly",
        "average_stress_normal",
        "average_stress_anomaly",
        "average_sleep_normal",
        "average_sleep_anomaly",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="anomaly_detection_summary",
    )


def load_anomaly_feature_profile(connection) -> None:
    """
    Load anomaly feature profile summary.
    """

    df = read_csv_if_exists(ANOMALY_FEATURE_PROFILE_PATH)

    if df is None:
        return

    expected_columns = [
        "is_anomaly",
        "record_type",
        "average_health_score",
        "high_risk_rate",
        "daily_total_steps",
        "daily_active_minutes",
        "daily_sedentary_minutes",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "caffeine_intake",
        "stress_level",
        "headache_rate",
        "fatigue_rate",
        "mild_illness_rate",
        "average_weather_risk",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="anomaly_feature_profile",
    )


def load_zscore_anomaly_summary(connection) -> None:
    """
    Load Z-score anomaly summary.
    """

    df = read_csv_if_exists(ZSCORE_ANOMALY_SUMMARY_PATH)

    if df is None:
        return

    df = rename_columns_if_present(
        df,
        {
            "feature": "feature_name",
        },
    )

    expected_columns = [
        "feature_name",
        "zscore_threshold",
        "anomaly_count",
        "anomaly_rate",
        "max_absolute_zscore",
    ]

    df = ensure_columns(df, expected_columns)

    insert_dataframe(
        connection=connection,
        df=df,
        table_name="zscore_anomaly_summary",
    )


# ============================================================
# MAIN LOADER
# ============================================================

def load_all_outputs_to_mysql() -> None:
    """
    Create output tables and load all available CSV outputs into MySQL.
    """

    print_section("Loading Analysis and Model Outputs into MySQL")

    connection = get_database_connection()

    try:
        create_output_tables(connection)

        print_section("Loading Model Outputs")
        load_health_risk_predictions(connection)
        load_multi_output_predictions(connection)
        load_model_comparison(connection)
        load_multi_output_target_metrics(connection)

        print_section("Loading Time-Series Outputs")
        load_time_series_daily_summary(connection)
        load_time_series_rolling_summary(connection)
        load_time_series_hourly_summary(connection)

        print_section("Loading Clustering Outputs")
        load_lifestyle_cluster_assignments(connection)
        load_lifestyle_cluster_profile(connection)

        print_section("Loading Anomaly Detection Outputs")
        load_behavioral_anomaly_records(connection)
        load_anomaly_detection_summary(connection)
        load_anomaly_feature_profile(connection)
        load_zscore_anomaly_summary(connection)

    finally:
        if connection.is_connected():
            connection.close()

    print_section("All Output Tables Loaded Successfully")


def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.database.model_output_loader
    """

    load_all_outputs_to_mysql()


if __name__ == "__main__":
    main()