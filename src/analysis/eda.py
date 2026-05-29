"""
Initial Exploratory Data Analysis Module

Story 6: Create Initial EDA

Project:
Predicting Health Risk from Digital Lifestyle Behavior using Machine Learning
and Behavioral Analytics

Purpose:
This script performs initial exploratory data analysis on the final processed
hourly dataset.

Input:
    data/processed/health_risk_hourly_dataset.csv

Outputs:
    reports/eda/
        CSV summary files

    reports/figures/eda/
        EDA chart images

Run:
    python -m src.analysis.eda
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import HOURLY_DATASET_PATH, ROOT_DIR


# ============================================================
# OUTPUT FOLDERS
# ============================================================

EDA_REPORT_DIR = ROOT_DIR / "reports" / "eda"
EDA_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "eda"

EDA_REPORT_DIR.mkdir(parents=True, exist_ok=True)
EDA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATA LOADING
# ============================================================

def load_hourly_dataset(dataset_path: Path = HOURLY_DATASET_PATH) -> pd.DataFrame:
    """
    Load the final processed hourly dataset.

    Parameters
    ----------
    dataset_path : Path
        Path to the processed hourly dataset.

    Returns
    -------
    pd.DataFrame
        Loaded and formatted dataset.
    """

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. "
            "Run `python -m src.main` first to generate the processed dataset."
        )

    df = pd.read_csv(dataset_path)

    # Convert date columns into datetime format for trend analysis.
    if "ActivityHour" in df.columns:
        df["ActivityHour"] = pd.to_datetime(df["ActivityHour"], errors="coerce")

    if "ActivityDate" in df.columns:
        df["ActivityDate"] = pd.to_datetime(df["ActivityDate"], errors="coerce")

    return df


# ============================================================
# DATA QUALITY ANALYSIS
# ============================================================

def create_dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a column-level overview of the dataset.

    This helps identify:
    - column names
    - data types
    - missing values
    - unique values
    """

    overview = pd.DataFrame({
        "column_name": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "non_null_count": df.notnull().sum().values,
        "missing_count": df.isnull().sum().values,
        "missing_percent": (df.isnull().mean().values * 100).round(2),
        "unique_values": df.nunique().values,
    })

    overview.to_csv(
        EDA_REPORT_DIR / "dataset_overview.csv",
        index=False
    )

    return overview


def create_data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a data quality summary.

    This checks:
    - missing values
    - missing percentage
    - duplicate rows
    """

    missing_summary = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percent": (df.isnull().mean() * 100).round(2),
    }).sort_values("missing_count", ascending=False)

    duplicate_count = df.duplicated().sum()

    missing_summary.loc["__duplicate_rows__", "missing_count"] = duplicate_count
    missing_summary.loc["__duplicate_rows__", "missing_percent"] = np.nan

    missing_summary.to_csv(
        EDA_REPORT_DIR / "data_quality_summary.csv"
    )

    return missing_summary


def create_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create descriptive statistics for numeric columns.
    """

    numeric_summary = df.describe().T

    numeric_summary.to_csv(
        EDA_REPORT_DIR / "numeric_summary_statistics.csv"
    )

    return numeric_summary


# ============================================================
# HEALTH RISK ANALYSIS
# ============================================================

def create_health_risk_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create frequency and percentage distribution of health risk levels.
    """

    risk_distribution = (
        df["health_risk_level"]
        .value_counts()
        .reset_index()
    )

    risk_distribution.columns = ["health_risk_level", "record_count"]

    risk_distribution["percentage"] = (
        risk_distribution["record_count"]
        / risk_distribution["record_count"].sum()
        * 100
    ).round(2)

    risk_distribution.to_csv(
        EDA_REPORT_DIR / "health_risk_distribution.csv",
        index=False
    )

    return risk_distribution


def plot_health_risk_distribution(risk_distribution: pd.DataFrame) -> None:
    """
    Plot health risk level distribution.
    """

    plt.figure(figsize=(8, 5))
    plt.bar(
        risk_distribution["health_risk_level"],
        risk_distribution["record_count"]
    )
    plt.title("Health Risk Level Distribution")
    plt.xlabel("Health Risk Level")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "health_risk_distribution.png",
        dpi=300
    )

    plt.close()


def plot_health_score_distribution(df: pd.DataFrame) -> None:
    """
    Plot distribution of health scores.
    """

    plt.figure(figsize=(8, 5))
    plt.hist(df["health_score"], bins=30)
    plt.title("Health Score Distribution")
    plt.xlabel("Health Score")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "health_score_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# ACTIVITY AND TIME ANALYSIS
# ============================================================

def create_activity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create summary statistics for key activity-related variables.
    """

    activity_columns = [
        "StepTotal",
        "Calories",
        "TotalIntensity",
        "AverageIntensity",
        "is_active_hour",
        "is_sedentary_hour",
        "is_high_intensity_hour",
        "hourly_behavior_risk",
    ]

    available_columns = [
        column for column in activity_columns
        if column in df.columns
    ]

    activity_summary = df[available_columns].describe().T

    activity_summary.to_csv(
        EDA_REPORT_DIR / "activity_summary.csv"
    )

    return activity_summary


def create_health_by_time_period(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze health score and activity patterns by time period.
    """

    health_by_time = (
        df.groupby("time_period", as_index=False)
        .agg(
            average_health_score=("health_score", "mean"),
            average_steps=("StepTotal", "mean"),
            average_calories=("Calories", "mean"),
            average_intensity=("TotalIntensity", "mean"),
            record_count=("Id", "count"),
        )
    )

    numeric_columns = health_by_time.select_dtypes(include="number").columns
    health_by_time[numeric_columns] = health_by_time[numeric_columns].round(2)

    health_by_time.to_csv(
        EDA_REPORT_DIR / "health_by_time_period.csv",
        index=False
    )

    return health_by_time


def plot_health_by_time_period(health_by_time: pd.DataFrame) -> None:
    """
    Plot average health score by time period.
    """

    plt.figure(figsize=(8, 5))
    plt.bar(
        health_by_time["time_period"],
        health_by_time["average_health_score"]
    )
    plt.title("Average Health Score by Time Period")
    plt.xlabel("Time Period")
    plt.ylabel("Average Health Score")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "avg_health_score_by_time_period.png",
        dpi=300
    )

    plt.close()


# ============================================================
# DAILY TREND ANALYSIS
# ============================================================

def create_daily_health_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create daily trend summary for health score, activity, stress, sleep,
    and weather risk.
    """

    aggregation_dict = {
        "average_health_score": ("health_score", "mean"),
        "average_steps": ("StepTotal", "mean"),
        "average_calories": ("Calories", "mean"),
        "average_stress": ("stress_level", "mean"),
        "average_sleep_hours": ("sleep_hours", "mean"),
    }

    # Weather risk is included only if the column exists.
    if "weather_risk_score" in df.columns:
        aggregation_dict["average_weather_risk"] = ("weather_risk_score", "mean")

    daily_trend = (
        df.groupby("ActivityDate", as_index=False)
        .agg(**aggregation_dict)
    )

    numeric_columns = daily_trend.select_dtypes(include="number").columns
    daily_trend[numeric_columns] = daily_trend[numeric_columns].round(2)

    daily_trend.to_csv(
        EDA_REPORT_DIR / "daily_health_trend.csv",
        index=False
    )

    return daily_trend


def plot_daily_health_trend(daily_trend: pd.DataFrame) -> None:
    """
    Plot daily average health score trend.
    """

    plt.figure(figsize=(10, 5))
    plt.plot(
        daily_trend["ActivityDate"],
        daily_trend["average_health_score"],
        marker="o"
    )
    plt.title("Daily Average Health Score Trend")
    plt.xlabel("Activity Date")
    plt.ylabel("Average Health Score")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "daily_avg_health_score_trend.png",
        dpi=300
    )

    plt.close()


# ============================================================
# SLEEP, STRESS, AND LIFESTYLE ANALYSIS
# ============================================================

def create_sleep_stress_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize sleep, stress, screen time, and health score by risk level.
    """

    sleep_stress_summary = (
        df.groupby("health_risk_level", as_index=False)
        .agg(
            average_sleep_hours=("sleep_hours", "mean"),
            average_stress_level=("stress_level", "mean"),
            average_screen_time=("screen_time_hours", "mean"),
            average_health_score=("health_score", "mean"),
            record_count=("Id", "count"),
        )
    )

    numeric_columns = sleep_stress_summary.select_dtypes(include="number").columns
    sleep_stress_summary[numeric_columns] = sleep_stress_summary[numeric_columns].round(2)

    sleep_stress_summary.to_csv(
        EDA_REPORT_DIR / "sleep_stress_summary.csv",
        index=False
    )

    return sleep_stress_summary


def plot_stress_vs_health_score(df: pd.DataFrame) -> None:
    """
    Create scatter plot of stress level against health score.
    """

    sample_df = df.sample(
        n=min(3000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(8, 5))
    plt.scatter(
        sample_df["stress_level"],
        sample_df["health_score"],
        alpha=0.4
    )
    plt.title("Stress Level vs Health Score")
    plt.xlabel("Stress Level")
    plt.ylabel("Health Score")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "stress_vs_health_score.png",
        dpi=300
    )

    plt.close()


# ============================================================
# WEATHER ANALYSIS
# ============================================================

def create_weather_health_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize health score and environmental conditions by weather condition.
    """

    required_columns = [
        "weather_condition",
        "temperature_c",
        "humidity_percent",
        "weather_risk_score",
        "health_score",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print(
            "Weather columns missing. Skipping weather health summary. "
            f"Missing columns: {missing_columns}"
        )
        return pd.DataFrame()

    weather_summary = (
        df.groupby("weather_condition", as_index=False)
        .agg(
            average_temperature=("temperature_c", "mean"),
            average_humidity=("humidity_percent", "mean"),
            average_weather_risk=("weather_risk_score", "mean"),
            average_health_score=("health_score", "mean"),
            record_count=("Id", "count"),
        )
        .sort_values("average_health_score")
    )

    numeric_columns = weather_summary.select_dtypes(include="number").columns
    weather_summary[numeric_columns] = weather_summary[numeric_columns].round(2)

    weather_summary.to_csv(
        EDA_REPORT_DIR / "weather_health_summary.csv",
        index=False
    )

    return weather_summary


def plot_weather_risk_vs_health_score(df: pd.DataFrame) -> None:
    """
    Create scatter plot of weather risk score against health score.
    """

    if "weather_risk_score" not in df.columns:
        print("weather_risk_score column not found. Skipping weather plot.")
        return

    sample_df = df.sample(
        n=min(3000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(8, 5))
    plt.scatter(
        sample_df["weather_risk_score"],
        sample_df["health_score"],
        alpha=0.4
    )
    plt.title("Weather Risk Score vs Health Score")
    plt.xlabel("Weather Risk Score")
    plt.ylabel("Health Score")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "weather_risk_vs_health_score.png",
        dpi=300
    )

    plt.close()


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def create_correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create correlation matrix for key numeric features.
    """

    selected_columns = [
        "StepTotal",
        "Calories",
        "TotalIntensity",
        "AverageIntensity",
        "rolling_6hr_steps",
        "rolling_6hr_calories",
        "rolling_6hr_intensity",
        "DailyTotalSteps",
        "DailyCalories",
        "DailySedentaryMinutes",
        "DailyActiveMinutes",
        "sleep_hours",
        "sedentary_hours",
        "screen_time_hours",
        "caffeine_intake",
        "stress_level",
        "temperature_c",
        "humidity_percent",
        "wind_speed_mps",
        "weather_risk_score",
        "health_score",
    ]

    available_columns = [
        column for column in selected_columns
        if column in df.columns
    ]

    correlation_matrix = df[available_columns].corr()

    correlation_matrix.to_csv(
        EDA_REPORT_DIR / "correlation_matrix.csv"
    )

    return correlation_matrix


def plot_correlation_matrix(correlation_matrix: pd.DataFrame) -> None:
    """
    Plot correlation matrix for key numeric variables.
    """

    if correlation_matrix.empty:
        print("Correlation matrix is empty. Skipping correlation plot.")
        return

    columns = list(correlation_matrix.columns)

    plt.figure(figsize=(12, 10))
    plt.imshow(correlation_matrix, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(
        ticks=np.arange(len(columns)),
        labels=columns,
        rotation=90
    )
    plt.yticks(
        ticks=np.arange(len(columns)),
        labels=columns
    )
    plt.title("Correlation Matrix of Key Numeric Features")
    plt.tight_layout()

    plt.savefig(
        EDA_FIGURE_DIR / "correlation_matrix.png",
        dpi=300
    )

    plt.close()


# ============================================================
# HIGH-RISK PROFILE
# ============================================================

def create_health_risk_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a summary profile for each health risk level.
    """

    aggregation_dict = {
        "average_steps": ("StepTotal", "mean"),
        "average_calories": ("Calories", "mean"),
        "average_intensity": ("TotalIntensity", "mean"),
        "average_sleep_hours": ("sleep_hours", "mean"),
        "average_sedentary_hours": ("sedentary_hours", "mean"),
        "average_screen_time": ("screen_time_hours", "mean"),
        "average_stress": ("stress_level", "mean"),
        "average_health_score": ("health_score", "mean"),
        "record_count": ("Id", "count"),
    }

    if "weather_risk_score" in df.columns:
        aggregation_dict["average_weather_risk"] = ("weather_risk_score", "mean")

    health_risk_profile = (
        df.groupby("health_risk_level", as_index=False)
        .agg(**aggregation_dict)
    )

    numeric_columns = health_risk_profile.select_dtypes(include="number").columns
    health_risk_profile[numeric_columns] = health_risk_profile[numeric_columns].round(2)

    health_risk_profile.to_csv(
        EDA_REPORT_DIR / "health_risk_profile.csv",
        index=False
    )

    return health_risk_profile


# ============================================================
# FINAL SUMMARY
# ============================================================

def save_eda_completion_summary(
    df: pd.DataFrame,
    duplicate_count: int,
) -> pd.DataFrame:
    """
    Save final EDA completion summary.
    """

    summary = pd.DataFrame([{
        "dataset_path": str(HOURLY_DATASET_PATH),
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": duplicate_count,
        "total_missing_values": int(df.isnull().sum().sum()),
        "eda_report_folder": str(EDA_REPORT_DIR),
        "eda_figure_folder": str(EDA_FIGURE_DIR),
    }])

    summary.to_csv(
        EDA_REPORT_DIR / "eda_completion_summary.csv",
        index=False
    )

    return summary


# ============================================================
# MAIN EDA RUNNER
# ============================================================

def run_initial_eda() -> None:
    """
    Run the complete initial EDA workflow.

    This function:
    - loads the processed dataset
    - creates data quality summaries
    - creates descriptive statistics
    - creates health risk summaries
    - creates activity, time, sleep, stress, and weather summaries
    - saves charts and CSV outputs
    """

    print("Starting initial EDA...")

    df = load_hourly_dataset()

    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

    duplicate_count = int(df.duplicated().sum())

    # Data quality outputs
    dataset_overview = create_dataset_overview(df)
    data_quality_summary = create_data_quality_summary(df)
    numeric_summary = create_numeric_summary(df)

    # Health risk outputs
    risk_distribution = create_health_risk_distribution(df)
    plot_health_risk_distribution(risk_distribution)
    plot_health_score_distribution(df)

    # Activity and time outputs
    activity_summary = create_activity_summary(df)
    health_by_time = create_health_by_time_period(df)
    plot_health_by_time_period(health_by_time)

    # Daily trend outputs
    daily_trend = create_daily_health_trend(df)
    plot_daily_health_trend(daily_trend)

    # Sleep, stress, lifestyle outputs
    sleep_stress_summary = create_sleep_stress_summary(df)
    plot_stress_vs_health_score(df)

    # Weather outputs
    weather_summary = create_weather_health_summary(df)
    plot_weather_risk_vs_health_score(df)

    # Correlation outputs
    correlation_matrix = create_correlation_analysis(df)
    plot_correlation_matrix(correlation_matrix)

    # Risk profile outputs
    health_risk_profile = create_health_risk_profile(df)

    # Completion summary
    completion_summary = save_eda_completion_summary(
        df=df,
        duplicate_count=duplicate_count
    )

    print("\nInitial EDA completed successfully.")
    print(f"EDA CSV reports saved to: {EDA_REPORT_DIR}")
    print(f"EDA figures saved to: {EDA_FIGURE_DIR}")
    print("\nGenerated summary files:")
    print("- dataset_overview.csv")
    print("- data_quality_summary.csv")
    print("- numeric_summary_statistics.csv")
    print("- health_risk_distribution.csv")
    print("- activity_summary.csv")
    print("- health_by_time_period.csv")
    print("- daily_health_trend.csv")
    print("- sleep_stress_summary.csv")
    print("- weather_health_summary.csv")
    print("- correlation_matrix.csv")
    print("- health_risk_profile.csv")
    print("- eda_completion_summary.csv")


def main() -> None:
    """
    Command-line entry point.
    """

    run_initial_eda()


if __name__ == "__main__":
    main()