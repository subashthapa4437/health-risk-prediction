"""
Story 6: Initial Exploratory Data Analysis

Project:
Predicting Health Risk from Digital Lifestyle Behavior using Machine Learning
and Behavioral Analytics

Purpose:
This script performs initial EDA on the final processed hourly dataset.

Input:
    data/processed/health_risk_hourly_dataset.csv

Outputs:
    reports/eda/
        CSV summary files

    reports/figures/eda/
        PNG chart files

Run:
    python -m src.analysis.eda
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import HOURLY_DATASET_PATH, ROOT_DIR


# ============================================================
# OUTPUT PATHS
# ============================================================

EDA_REPORT_DIR = ROOT_DIR / "reports" / "eda"
EDA_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "eda"

EDA_REPORT_DIR.mkdir(parents=True, exist_ok=True)
EDA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TERMINAL PRINT HELPERS
# ============================================================

def print_section(title: str) -> None:
    """
    Print a formatted section title in the terminal.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_table(title: str, table: pd.DataFrame, max_rows: int = 10) -> None:
    """
    Print a DataFrame neatly in the terminal.

    Parameters
    ----------
    title : str
        Section title.

    table : pd.DataFrame
        Table to print.

    max_rows : int
        Maximum number of rows to display.
    """

    print_section(title)

    if table.empty:
        print("No data available.")
        return

    print(table.head(max_rows).to_string(index=False))


def save_plot(file_name: str, show_plot: bool = True) -> None:
    """
    Save the active matplotlib plot and optionally display it.

    Parameters
    ----------
    file_name : str
        Output PNG file name.

    show_plot : bool
        If True, display chart after saving.
    """

    output_path = EDA_FIGURE_DIR / file_name

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)

    if show_plot:
        plt.show()

    plt.close()


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset() -> pd.DataFrame:
    """
    Load the final processed hourly dataset.

    Returns
    -------
    pd.DataFrame
        Processed hourly health risk dataset.
    """

    if not HOURLY_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {HOURLY_DATASET_PATH}. "
            "Run `python -m src.main --step data` or `python -m src.main` first."
        )

    df = pd.read_csv(HOURLY_DATASET_PATH)

    # Convert date columns for time-based analysis.
    df["ActivityHour"] = pd.to_datetime(df["ActivityHour"], errors="coerce")
    df["ActivityDate"] = pd.to_datetime(df["ActivityDate"], errors="coerce")

    return df


# ============================================================
# DATA QUALITY ANALYSIS
# ============================================================

def run_data_quality_analysis(df: pd.DataFrame) -> None:
    """
    Perform basic data quality checks and save outputs.

    Checks:
    - dataset shape
    - data types
    - missing values
    - duplicate rows
    - unique values
    """

    print_section("1. Dataset Overview")

    print(f"Dataset path: {HOURLY_DATASET_PATH}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Total missing values: {df.isnull().sum().sum()}")

    overview = pd.DataFrame({
        "column_name": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "non_null_count": df.notnull().sum().values,
        "missing_count": df.isnull().sum().values,
        "missing_percent": (df.isnull().mean().values * 100).round(2),
        "unique_values": df.nunique().values,
    })

    overview.to_csv(EDA_REPORT_DIR / "dataset_overview.csv", index=False)

    print_table(
        "Dataset Column Overview",
        overview,
        max_rows=15
    )

    missing_summary = (
        overview[["column_name", "missing_count", "missing_percent"]]
        .sort_values("missing_count", ascending=False)
    )

    missing_summary.to_csv(
        EDA_REPORT_DIR / "missing_value_summary.csv",
        index=False
    )

    print_table(
        "Top Missing Value Summary",
        missing_summary,
        max_rows=10
    )


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def run_descriptive_statistics(df: pd.DataFrame) -> None:
    """
    Generate descriptive statistics for numeric columns.
    """

    print_section("2. Descriptive Statistics")

    numeric_summary = df.describe().T.round(2)

    numeric_summary.to_csv(
        EDA_REPORT_DIR / "numeric_summary_statistics.csv"
    )

    print_table(
        "Numeric Summary Statistics",
        numeric_summary.reset_index().rename(columns={"index": "feature"}),
        max_rows=15
    )


# ============================================================
# HEALTH RISK ANALYSIS
# ============================================================

def run_health_risk_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Analyze health risk target variables.

    Outputs:
    - health risk distribution table
    - health risk bar chart
    - health score histogram
    """

    print_section("3. Health Risk Analysis")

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

    print_table(
        "Health Risk Level Distribution",
        risk_distribution
    )

    print("\nHealth Score Summary:")
    print(df["health_score"].describe().round(2).to_string())

    # Bar chart: health risk level distribution
    plt.figure(figsize=(8, 5))
    plt.bar(
        risk_distribution["health_risk_level"],
        risk_distribution["record_count"]
    )
    plt.title("Health Risk Level Distribution")
    plt.xlabel("Health Risk Level")
    plt.ylabel("Number of Records")
    save_plot("health_risk_distribution.png", show_plot=show_plots)

    # Histogram: health score distribution
    plt.figure(figsize=(8, 5))
    plt.hist(df["health_score"], bins=30)
    plt.title("Health Score Distribution")
    plt.xlabel("Health Score")
    plt.ylabel("Frequency")
    save_plot("health_score_distribution.png", show_plot=show_plots)


# ============================================================
# ACTIVITY BEHAVIOR ANALYSIS
# ============================================================

def run_activity_analysis(df: pd.DataFrame) -> None:
    """
    Analyze hourly activity and behavior-related variables.
    """

    print_section("4. Activity Behavior Analysis")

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

    activity_summary = df[available_columns].describe().T.round(2)

    activity_summary.to_csv(
        EDA_REPORT_DIR / "activity_behavior_summary.csv"
    )

    print_table(
        "Activity Behavior Summary",
        activity_summary.reset_index().rename(columns={"index": "feature"}),
        max_rows=20
    )


# ============================================================
# TIME-BASED ANALYSIS
# ============================================================

def run_time_period_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Analyze average activity and health score by time period.
    """

    print_section("5. Time Period Analysis")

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

    print_table(
        "Average Health Score and Activity by Time Period",
        health_by_time
    )

    plt.figure(figsize=(8, 5))
    plt.bar(
        health_by_time["time_period"],
        health_by_time["average_health_score"]
    )
    plt.title("Average Health Score by Time Period")
    plt.xlabel("Time Period")
    plt.ylabel("Average Health Score")
    save_plot("average_health_score_by_time_period.png", show_plot=show_plots)


# ============================================================
# DAILY TREND ANALYSIS
# ============================================================

def run_daily_trend_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Analyze daily average trends in health score, activity, sleep, stress,
    and weather risk.
    """

    print_section("6. Daily Trend Analysis")

    aggregation = {
        "average_health_score": ("health_score", "mean"),
        "average_steps": ("StepTotal", "mean"),
        "average_calories": ("Calories", "mean"),
        "average_stress": ("stress_level", "mean"),
        "average_sleep_hours": ("sleep_hours", "mean"),
    }

    if "weather_risk_score" in df.columns:
        aggregation["average_weather_risk"] = ("weather_risk_score", "mean")

    daily_trend = (
        df.groupby("ActivityDate", as_index=False)
        .agg(**aggregation)
    )

    numeric_columns = daily_trend.select_dtypes(include="number").columns
    daily_trend[numeric_columns] = daily_trend[numeric_columns].round(2)

    daily_trend.to_csv(
        EDA_REPORT_DIR / "daily_health_trend.csv",
        index=False
    )

    print_table(
        "Daily Health Trend Preview",
        daily_trend,
        max_rows=10
    )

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
    save_plot("daily_average_health_score_trend.png", show_plot=show_plots)


# ============================================================
# SLEEP, STRESS, AND LIFESTYLE ANALYSIS
# ============================================================

def run_sleep_stress_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Analyze relationships between sleep, stress, screen time, and health risk.
    """

    print_section("7. Sleep, Stress, and Lifestyle Analysis")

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
        EDA_REPORT_DIR / "sleep_stress_lifestyle_summary.csv",
        index=False
    )

    print_table(
        "Sleep, Stress, Screen Time, and Health Risk Summary",
        sleep_stress_summary
    )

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
    save_plot("stress_vs_health_score.png", show_plot=show_plots)


# ============================================================
# WEATHER ANALYSIS
# ============================================================

def run_weather_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Analyze weather and environmental risk features.
    """

    print_section("8. Weather and Environmental Analysis")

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
        print(f"Weather columns missing. Skipping weather analysis: {missing_columns}")
        return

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

    print_table(
        "Weather and Health Risk Summary",
        weather_summary
    )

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
    save_plot("weather_risk_vs_health_score.png", show_plot=show_plots)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def run_correlation_analysis(df: pd.DataFrame, show_plots: bool = True) -> None:
    """
    Create correlation matrix for important numeric variables.
    """

    print_section("9. Correlation Analysis")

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

    if "health_score" in correlation_matrix.columns:
        health_score_correlations = (
            correlation_matrix["health_score"]
            .drop("health_score", errors="ignore")
            .sort_values(ascending=False)
            .round(3)
        )

        print("\nTop correlations with health_score:")
        print(health_score_correlations.head(10).to_string())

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
    save_plot("correlation_matrix.png", show_plot=show_plots)


# ============================================================
# HEALTH RISK PROFILE
# ============================================================

def run_health_risk_profile(df: pd.DataFrame) -> None:
    """
    Create a summary profile for each health risk level.
    """

    print_section("10. Health Risk Profile")

    aggregation = {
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
        aggregation["average_weather_risk"] = ("weather_risk_score", "mean")

    profile = (
        df.groupby("health_risk_level", as_index=False)
        .agg(**aggregation)
    )

    numeric_columns = profile.select_dtypes(include="number").columns
    profile[numeric_columns] = profile[numeric_columns].round(2)

    profile.to_csv(
        EDA_REPORT_DIR / "health_risk_profile.csv",
        index=False
    )

    print_table(
        "Health Risk Profile Summary",
        profile
    )


# ============================================================
# COMPLETION SUMMARY
# ============================================================

def save_completion_summary(df: pd.DataFrame) -> None:
    """
    Save final EDA completion summary.
    """

    print_section("11. EDA Completion Summary")

    summary = pd.DataFrame([{
        "dataset_path": str(HOURLY_DATASET_PATH),
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isnull().sum().sum()),
        "eda_report_folder": str(EDA_REPORT_DIR),
        "eda_figure_folder": str(EDA_FIGURE_DIR),
    }])

    summary.to_csv(
        EDA_REPORT_DIR / "eda_completion_summary.csv",
        index=False
    )

    print(summary.to_string(index=False))


# ============================================================
# MAIN EDA RUNNER
# ============================================================

def run_initial_eda(show_plots: bool = True) -> None:
    """
    Run all EDA steps in order.

    This function is intentionally kept in one file for now.
    Later, it can be refactored into separate reusable classes/modules.
    """

    print_section("Starting Story 6: Initial EDA")

    df = load_dataset()

    run_data_quality_analysis(df)
    run_descriptive_statistics(df)
    run_health_risk_analysis(df, show_plots=show_plots)
    run_activity_analysis(df)
    run_time_period_analysis(df, show_plots=show_plots)
    run_daily_trend_analysis(df, show_plots=show_plots)
    run_sleep_stress_analysis(df, show_plots=show_plots)
    run_weather_analysis(df, show_plots=show_plots)
    run_correlation_analysis(df, show_plots=show_plots)
    run_health_risk_profile(df)
    save_completion_summary(df)

    print_section("Initial EDA Completed")
    print(f"CSV reports saved to: {EDA_REPORT_DIR}")
    print(f"Charts saved to: {EDA_FIGURE_DIR}")


def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.analysis.eda
    """

    run_initial_eda(show_plots=True)

if __name__ == "__main__":
    main()