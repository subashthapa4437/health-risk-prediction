"""
Time-Series Health and Behavior Analysis

Purpose:
This script analyzes how health score, activity, sleep, stress, screen time,
sedentary behavior, and weather risk change over time.

This supports the requirement:
"Use time-series analysis to monitor changes in health and behavior across time."

Data Source:
    MySQL database using joined analytical tables.

Main Analysis:
    1. Daily health score trend
    2. Daily activity trend
    3. Daily sleep and stress trend
    4. Daily screen time and sedentary behavior trend
    5. 7-day rolling average trend
    6. High-risk trend over time
    7. Time-series output for Power BI

Outputs:
    reports/time_series/
        daily_time_series_summary.csv
        rolling_7day_time_series_summary.csv
        hourly_time_period_summary.csv
        time_series_interpretation_summary.md

    reports/figures/time_series/
        daily_health_score_trend.png
        rolling_health_score_trend.png
        activity_sleep_stress_trend.png
        high_risk_rate_trend.png

Run:
    python -m src.analysis.time_series_analysis
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Use non-GUI backend to avoid Tkinter errors on Windows.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT_DIR
from src.database.mysql_connection import get_database_connection


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

TIME_SERIES_REPORT_DIR = ROOT_DIR / "reports" / "time_series"
TIME_SERIES_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "time_series"

TIME_SERIES_REPORT_DIR.mkdir(parents=True, exist_ok=True)
TIME_SERIES_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TERMINAL HELPERS
# ============================================================

def print_section(title: str) -> None:
    """
    Print a clean section title in terminal.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_table(title: str, table: pd.DataFrame, max_rows: int = 10) -> None:
    """
    Print a DataFrame neatly in terminal.
    """

    print_section(title)

    if table.empty:
        print("No data available.")
        return

    print(table.head(max_rows).to_string(index=False))


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Convert DataFrame to Markdown table without requiring tabulate.
    """

    if df.empty:
        return "No data available.\n"

    columns = list(df.columns)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows = []

    for _, row in df.iterrows():
        values = [str(row[column]) for column in columns]
        rows.append("| " + " | ".join(values) + " |")

    return "\n".join([header, separator] + rows) + "\n"


# ============================================================
# TIME-SERIES ANALYZER
# ============================================================

@dataclass
class TimeSeriesAnalyzer:
    """
    OOP-style time-series analysis runner.

    This class loads data from MySQL, creates daily and rolling trend summaries,
    saves CSV outputs, saves figures, and creates a report-ready summary.
    """

    rolling_window_days: int = 7

    # --------------------------------------------------------
    # DATA LOADING FROM MYSQL
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load time-series dataset from MySQL using SQL joins.

        Tables used:
        - hourly_behavior
        - dates
        - hours
        - daily_health_context
        - weather_context
        """

        query = """
            SELECT
                hb.user_id AS Id,
                hb.activity_hour AS ActivityHour,

                d.activity_date AS ActivityDate,
                d.day_of_week AS day_of_week,
                d.is_weekend AS is_weekend,

                h.hour_of_day AS hour,
                h.time_period AS time_period,

                hb.step_total AS StepTotal,
                hb.calories AS Calories,
                hb.total_intensity AS TotalIntensity,
                hb.average_intensity AS AverageIntensity,

                hb.is_active_hour,
                hb.is_sedentary_hour,
                hb.is_high_intensity_hour,
                hb.rolling_6hr_steps,
                hb.rolling_6hr_calories,
                hb.rolling_6hr_intensity,

                dhc.daily_total_steps AS DailyTotalSteps,
                dhc.daily_calories AS DailyCalories,
                dhc.daily_sedentary_minutes AS DailySedentaryMinutes,
                dhc.daily_active_minutes AS DailyActiveMinutes,

                dhc.sleep_hours,
                dhc.sedentary_hours,
                dhc.screen_time_hours,
                dhc.caffeine_intake,
                dhc.stress_level,
                dhc.fatigue,
                dhc.headache,
                dhc.mild_illness,

                wc.temperature_c,
                wc.humidity_percent,
                wc.weather_condition,
                wc.weather_risk_score,

                hb.health_score,
                hb.health_risk_level,
                hb.health_risk_binary

            FROM hourly_behavior hb

            JOIN dates d
                ON hb.date_key = d.date_key

            JOIN hours h
                ON hb.hour_key = h.hour_key

            JOIN daily_health_context dhc
                ON hb.user_id = dhc.user_id
               AND hb.date_key = dhc.date_key

            LEFT JOIN weather_context wc
                ON hb.date_key = wc.date_key;
        """

        connection = get_database_connection()

        try:
            df = pd.read_sql_query(query, connection)

        finally:
            if connection.is_connected():
                connection.close()

        if df.empty:
            raise ValueError(
                "No records were loaded from MySQL. "
                "Run `python -m src.database.mysql_loader` first."
            )

        df["ActivityDate"] = pd.to_datetime(df["ActivityDate"], errors="coerce")
        df["ActivityHour"] = pd.to_datetime(df["ActivityHour"], errors="coerce")

        df = df.dropna(subset=["ActivityDate"])

        return df

    # --------------------------------------------------------
    # DAILY SUMMARY
    # --------------------------------------------------------

    def create_daily_time_series_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create daily trend summary.

        This summarizes health score, behavior, activity, symptoms, and weather
        at the daily level.
        """

        print_section("Creating Daily Time-Series Summary")

        aggregation = {
            "record_count": ("Id", "count"),
            "average_health_score": ("health_score", "mean"),
            "high_risk_rate": ("health_risk_binary", "mean"),

            "average_steps": ("StepTotal", "mean"),
            "average_calories": ("Calories", "mean"),
            "average_total_intensity": ("TotalIntensity", "mean"),
            "average_rolling_6hr_steps": ("rolling_6hr_steps", "mean"),
            "average_rolling_6hr_intensity": ("rolling_6hr_intensity", "mean"),

            "average_daily_active_minutes": ("DailyActiveMinutes", "mean"),
            "average_daily_sedentary_minutes": ("DailySedentaryMinutes", "mean"),

            "average_sleep_hours": ("sleep_hours", "mean"),
            "average_sedentary_hours": ("sedentary_hours", "mean"),
            "average_screen_time_hours": ("screen_time_hours", "mean"),
            "average_stress_level": ("stress_level", "mean"),

            "headache_rate": ("headache", "mean"),
            "fatigue_rate": ("fatigue", "mean"),
            "mild_illness_rate": ("mild_illness", "mean"),
        }

        if "weather_risk_score" in df.columns:
            aggregation["average_weather_risk_score"] = ("weather_risk_score", "mean")

        daily_summary = (
            df.groupby("ActivityDate", as_index=False)
            .agg(**aggregation)
            .sort_values("ActivityDate")
        )

        numeric_columns = daily_summary.select_dtypes(include="number").columns
        daily_summary[numeric_columns] = daily_summary[numeric_columns].round(4)

        daily_summary.to_csv(
            TIME_SERIES_REPORT_DIR / "daily_time_series_summary.csv",
            index=False,
        )

        print_table(
            "Daily Time-Series Summary Preview",
            daily_summary,
            max_rows=10,
        )

        return daily_summary

    # --------------------------------------------------------
    # ROLLING SUMMARY
    # --------------------------------------------------------

    def create_rolling_time_series_summary(
        self,
        daily_summary: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create rolling 7-day trend summary.

        Rolling averages smooth daily fluctuations and help reveal broader
        changes in behavior and health risk.
        """

        print_section("Creating Rolling Time-Series Summary")

        rolling_df = daily_summary.copy()
        rolling_df = rolling_df.sort_values("ActivityDate")

        rolling_columns = [
            "average_health_score",
            "high_risk_rate",
            "average_steps",
            "average_daily_active_minutes",
            "average_daily_sedentary_minutes",
            "average_sleep_hours",
            "average_sedentary_hours",
            "average_screen_time_hours",
            "average_stress_level",
            "headache_rate",
            "fatigue_rate",
            "mild_illness_rate",
        ]

        if "average_weather_risk_score" in rolling_df.columns:
            rolling_columns.append("average_weather_risk_score")

        for column in rolling_columns:
            if column in rolling_df.columns:
                rolling_df[f"rolling_{self.rolling_window_days}day_{column}"] = (
                    rolling_df[column]
                    .rolling(window=self.rolling_window_days, min_periods=1)
                    .mean()
                    .round(4)
                )

        rolling_df.to_csv(
            TIME_SERIES_REPORT_DIR / "rolling_7day_time_series_summary.csv",
            index=False,
        )

        print_table(
            "Rolling 7-Day Time-Series Summary Preview",
            rolling_df,
            max_rows=10,
        )

        return rolling_df

    # --------------------------------------------------------
    # TIME PERIOD SUMMARY
    # --------------------------------------------------------

    def create_hourly_time_period_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create summary by hour and time period.

        This helps identify whether certain times of day show higher risk.
        """

        print_section("Creating Hourly and Time Period Summary")

        time_period_summary = (
            df.groupby(["hour", "time_period"], as_index=False)
            .agg(
                record_count=("Id", "count"),
                average_health_score=("health_score", "mean"),
                high_risk_rate=("health_risk_binary", "mean"),
                average_steps=("StepTotal", "mean"),
                average_intensity=("TotalIntensity", "mean"),
                average_stress_level=("stress_level", "mean"),
                average_sleep_hours=("sleep_hours", "mean"),
                average_screen_time_hours=("screen_time_hours", "mean"),
                fatigue_rate=("fatigue", "mean"),
            )
            .sort_values("hour")
        )

        numeric_columns = time_period_summary.select_dtypes(include="number").columns
        time_period_summary[numeric_columns] = time_period_summary[numeric_columns].round(4)

        time_period_summary.to_csv(
            TIME_SERIES_REPORT_DIR / "hourly_time_period_summary.csv",
            index=False,
        )

        print_table(
            "Hourly Time Period Summary Preview",
            time_period_summary,
            max_rows=24,
        )

        return time_period_summary

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_daily_health_score_trend(self, daily_summary: pd.DataFrame) -> None:
        """
        Plot daily average health score trend.
        """

        plt.figure(figsize=(10, 5))
        plt.plot(
            daily_summary["ActivityDate"],
            daily_summary["average_health_score"],
            marker="o",
        )
        plt.title("Daily Average Health Score Trend")
        plt.xlabel("Date")
        plt.ylabel("Average Health Score")
        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.savefig(
            TIME_SERIES_FIGURE_DIR / "daily_health_score_trend.png",
            dpi=300,
        )

        plt.close()

    def plot_rolling_health_score_trend(self, rolling_summary: pd.DataFrame) -> None:
        """
        Plot daily health score and rolling 7-day health score.
        """

        rolling_column = f"rolling_{self.rolling_window_days}day_average_health_score"

        if rolling_column not in rolling_summary.columns:
            print("Rolling health score column not found. Skipping plot.")
            return

        plt.figure(figsize=(10, 5))

        plt.plot(
            rolling_summary["ActivityDate"],
            rolling_summary["average_health_score"],
            marker="o",
            label="Daily Health Score",
        )

        plt.plot(
            rolling_summary["ActivityDate"],
            rolling_summary[rolling_column],
            marker="o",
            label=f"{self.rolling_window_days}-Day Rolling Average",
        )

        plt.title("Daily and Rolling Health Score Trend")
        plt.xlabel("Date")
        plt.ylabel("Health Score")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            TIME_SERIES_FIGURE_DIR / "rolling_health_score_trend.png",
            dpi=300,
        )

        plt.close()

    def plot_activity_sleep_stress_trend(self, daily_summary: pd.DataFrame) -> None:
        """
        Plot activity, sleep, and stress trends on separate saved figure.

        These variables are normalized so they can be visually compared.
        """

        plot_columns = [
            "average_daily_active_minutes",
            "average_sleep_hours",
            "average_stress_level",
            "average_screen_time_hours",
        ]

        available_columns = [
            column for column in plot_columns
            if column in daily_summary.columns
        ]

        if not available_columns:
            print("No activity/sleep/stress columns available for plotting.")
            return

        normalized_df = daily_summary[["ActivityDate"] + available_columns].copy()

        for column in available_columns:
            min_value = normalized_df[column].min()
            max_value = normalized_df[column].max()

            if max_value != min_value:
                normalized_df[column] = (
                    (normalized_df[column] - min_value)
                    / (max_value - min_value)
                )
            else:
                normalized_df[column] = 0

        plt.figure(figsize=(10, 5))

        for column in available_columns:
            plt.plot(
                normalized_df["ActivityDate"],
                normalized_df[column],
                marker="o",
                label=column,
            )

        plt.title("Normalized Activity, Sleep, Stress, and Screen Time Trend")
        plt.xlabel("Date")
        plt.ylabel("Normalized Value")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            TIME_SERIES_FIGURE_DIR / "activity_sleep_stress_trend.png",
            dpi=300,
        )

        plt.close()

    def plot_high_risk_rate_trend(self, daily_summary: pd.DataFrame) -> None:
        """
        Plot high-risk rate trend over time.
        """

        plt.figure(figsize=(10, 5))
        plt.plot(
            daily_summary["ActivityDate"],
            daily_summary["high_risk_rate"],
            marker="o",
        )
        plt.title("Daily High-Risk Rate Trend")
        plt.xlabel("Date")
        plt.ylabel("High-Risk Rate")
        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.savefig(
            TIME_SERIES_FIGURE_DIR / "high_risk_rate_trend.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # INTERPRETATION SUMMARY
    # --------------------------------------------------------

    def save_interpretation_summary(
        self,
        daily_summary: pd.DataFrame,
        rolling_summary: pd.DataFrame,
        time_period_summary: pd.DataFrame,
    ) -> None:
        """
        Save report-ready time-series interpretation summary.
        """

        summary_path = TIME_SERIES_REPORT_DIR / "time_series_interpretation_summary.md"

        first_date = daily_summary["ActivityDate"].min()
        last_date = daily_summary["ActivityDate"].max()

        best_health_day = daily_summary.loc[
            daily_summary["average_health_score"].idxmax()
        ]

        worst_health_day = daily_summary.loc[
            daily_summary["average_health_score"].idxmin()
        ]

        highest_risk_day = daily_summary.loc[
            daily_summary["high_risk_rate"].idxmax()
        ]

        best_time_period = time_period_summary.loc[
            time_period_summary["average_health_score"].idxmax()
        ]

        highest_risk_period = time_period_summary.loc[
            time_period_summary["high_risk_rate"].idxmax()
        ]

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Time-Series Health and Behavior Analysis Summary\n\n")

            file.write("## Purpose\n\n")
            file.write(
                "This analysis examined how health score, high-risk rate, activity, "
                "sleep, stress, screen time, symptoms, and weather risk changed over time. "
                "The purpose was to monitor behavioral health trends and support the "
                "project requirement for time-series analysis.\n\n"
            )

            file.write("## Data Source\n\n")
            file.write(
                "The time-series dataset was loaded from the MySQL relational database "
                "using SQL joins across hourly behavior, date, hour, daily health context, "
                "and weather context tables.\n\n"
            )

            file.write("## Date Range\n\n")
            file.write(f"- Start date: {first_date.date()}\n")
            file.write(f"- End date: {last_date.date()}\n")
            file.write(f"- Number of daily records: {daily_summary.shape[0]}\n\n")

            file.write("## Key Time-Series Findings\n\n")
            file.write(
                f"- Highest average health score occurred on {best_health_day['ActivityDate'].date()} "
                f"with an average score of {best_health_day['average_health_score']}.\n"
            )
            file.write(
                f"- Lowest average health score occurred on {worst_health_day['ActivityDate'].date()} "
                f"with an average score of {worst_health_day['average_health_score']}.\n"
            )
            file.write(
                f"- Highest high-risk rate occurred on {highest_risk_day['ActivityDate'].date()} "
                f"with a rate of {highest_risk_day['high_risk_rate']}.\n"
            )
            file.write(
                f"- Best health score time period was hour {best_time_period['hour']} "
                f"({best_time_period['time_period']}) with an average score of "
                f"{best_time_period['average_health_score']}.\n"
            )
            file.write(
                f"- Highest risk time period was hour {highest_risk_period['hour']} "
                f"({highest_risk_period['time_period']}) with a high-risk rate of "
                f"{highest_risk_period['high_risk_rate']}.\n\n"
            )

            file.write("## Interpretation\n\n")
            file.write(
                "The time-series results show that health behavior and health risk change "
                "over time. Daily and rolling averages help identify broader patterns that "
                "may not be visible from individual hourly records. These outputs can support "
                "Power BI trend dashboards and later anomaly detection.\n\n"
            )

            file.write("## Recommendation\n\n")
            file.write(
                "The project should use daily trend metrics, rolling average health score, "
                "high-risk rate, stress trend, sleep trend, and activity trend in the final "
                "dashboard. These indicators can help stakeholders monitor changes in lifestyle "
                "behavior and identify days or time periods with higher health risk.\n"
            )

        print(f"Time-series interpretation summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN RUNNER
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the full time-series analysis workflow.
        """

        print_section("Starting Time-Series Health and Behavior Analysis")

        df = self.load_dataset_from_mysql()

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        daily_summary = self.create_daily_time_series_summary(df)

        rolling_summary = self.create_rolling_time_series_summary(daily_summary)

        time_period_summary = self.create_hourly_time_period_summary(df)

        self.plot_daily_health_score_trend(daily_summary)
        self.plot_rolling_health_score_trend(rolling_summary)
        self.plot_activity_sleep_stress_trend(daily_summary)
        self.plot_high_risk_rate_trend(daily_summary)

        self.save_interpretation_summary(
            daily_summary=daily_summary,
            rolling_summary=rolling_summary,
            time_period_summary=time_period_summary,
        )

        print_section("Time-Series Analysis Completed Successfully")
        print(f"Reports saved to: {TIME_SERIES_REPORT_DIR}")
        print(f"Figures saved to: {TIME_SERIES_FIGURE_DIR}")


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.analysis.time_series_analysis
    """

    analyzer = TimeSeriesAnalyzer()
    analyzer.run()


if __name__ == "__main__":
    main()