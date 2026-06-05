"""
Statistical Analysis

Purpose:
This script performs statistical analysis using data loaded from the MySQL
relational database.

Hypotheses:
1. Sleep and Health Risk
   H0: Sleep length does not significantly affect headache or fatigue.
   H1: Shorter sleep increases the chances of headache and fatigue.

2. Stress and Health Risk
   H0: Stress level does not correlate with heightened health risk.
   H1: Higher stress levels are significantly correlated with elevated health risk.

3. Screen Time and Tiredness
   H0: Screen time has no correlation with fatigue or mild illness.
   H1: More screen time is linked to more fatigue and mild illness.

Main statistical methods:
- Pearson correlation
- Spearman correlation
- Chi-square test of association
- Odds ratio
- Group-level comparison summaries

Input:
    MySQL database:
        health_risk_db

Outputs:
    reports/statistics/
        correlation_with_health_score.csv
        proposal_hypothesis_results.csv
        group_summary_results.csv
        statistical_interpretation_summary.md

    reports/figures/statistics/
        top_correlations_health_score.png
        proposal_outcome_rate_comparison.png
        stress_health_relationship.png

Run:
    python -m src.analysis.statistical_analysis
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    pearsonr,
    spearmanr,
    chi2_contingency,
)

from src.config import ROOT_DIR
from src.database.mysql_connection import get_database_connection


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

STAT_REPORT_DIR = ROOT_DIR / "reports" / "statistics"
STAT_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "statistics"

STAT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
STAT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TERMINAL PRINT HELPERS
# ============================================================

def print_section(title: str) -> None:
    """
    Print a clean section title in the terminal.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_table(title: str, table: pd.DataFrame, max_rows: int = 10) -> None:
    """
    Print a DataFrame neatly in the terminal.
    """

    print_section(title)

    if table.empty:
        print("No data available.")
        return

    print(table.head(max_rows).to_string(index=False))


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame into a Markdown table without requiring tabulate.

    This is useful because the interpretation summary can be reused directly
    in the final capstone report.
    """

    if df.empty:
        return "No data available.\n"

    columns = list(df.columns)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows = []

    for _, row in df.iterrows():
        row_values = [str(row[column]) for column in columns]
        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header, separator] + rows) + "\n"


# ============================================================
# STATISTICAL HELPER FUNCTIONS
# ============================================================

def safe_binary_series(series: pd.Series) -> pd.Series:
    """
    Convert a column into a clean binary 0/1 numeric series.

    This supports values stored as:
    - integers
    - floats
    - booleans
    - numeric strings
    """

    clean_series = series.copy()

    if clean_series.dtype == bool:
        clean_series = clean_series.astype(int)

    clean_series = pd.to_numeric(clean_series, errors="coerce")

    return clean_series


def calculate_odds_ratio(
    exposed_positive: int,
    exposed_negative: int,
    reference_positive: int,
    reference_negative: int,
) -> float:
    """
    Calculate odds ratio for a binary outcome comparison.

    Example:
    Exposed group = Low Sleep or High Screen Time
    Reference group = Normal Sleep or Low Screen Time

    Odds ratio interpretation:
    - odds ratio > 1: exposed group has higher odds of the outcome
    - odds ratio < 1: exposed group has lower odds of the outcome
    - odds ratio = 1: no odds difference

    A 0.5 smoothing value is added to avoid division by zero.
    """

    exposed_positive = exposed_positive + 0.5
    exposed_negative = exposed_negative + 0.5
    reference_positive = reference_positive + 0.5
    reference_negative = reference_negative + 0.5

    exposed_odds = exposed_positive / exposed_negative
    reference_odds = reference_positive / reference_negative

    odds_ratio = exposed_odds / reference_odds

    return round(float(odds_ratio), 4)


def interpret_p_value(p_value: float) -> str:
    """
    Interpret statistical significance using alpha = 0.05.
    """

    if pd.isna(p_value):
        return "Not available"

    if p_value < 0.05:
        return "Statistically significant"

    return "Not statistically significant"


def interpret_odds_ratio(odds_ratio: float) -> str:
    """
    Interpret the direction of the odds ratio.
    """

    if pd.isna(odds_ratio):
        return "Not available"

    if odds_ratio > 1:
        return "Higher odds in exposed group"

    if odds_ratio < 1:
        return "Lower odds in exposed group"

    return "No odds difference"


def run_binary_association_test(
    df: pd.DataFrame,
    hypothesis_name: str,
    null_hypothesis: str,
    alternative_hypothesis: str,
    group_column: str,
    exposed_group: str,
    reference_group: str,
    outcome_column: str,
) -> dict[str, Any]:
    """
    Run a chi-square test for association between a lifestyle group
    and a binary health outcome.

    Used for:
    - Sleep group vs headache
    - Sleep group vs fatigue
    - Screen time group vs fatigue
    - Screen time group vs mild illness
    """

    required_columns = [group_column, outcome_column]

    for column in required_columns:
        if column not in df.columns:
            return {
                "hypothesis": hypothesis_name,
                "null_hypothesis": null_hypothesis,
                "alternative_hypothesis": alternative_hypothesis,
                "test_type": "Chi-square test",
                "group_column": group_column,
                "exposed_group": exposed_group,
                "reference_group": reference_group,
                "outcome": outcome_column,
                "exposed_group_size": np.nan,
                "reference_group_size": np.nan,
                "exposed_outcome_rate": np.nan,
                "reference_outcome_rate": np.nan,
                "chi_square_statistic": np.nan,
                "p_value": np.nan,
                "odds_ratio": np.nan,
                "significant_at_0_05": False,
                "decision": "Skipped",
                "interpretation": f"Skipped because required column is missing: {column}",
            }

    test_df = df[
        df[group_column].isin([exposed_group, reference_group])
    ][[group_column, outcome_column]].copy()

    test_df[outcome_column] = safe_binary_series(test_df[outcome_column])
    test_df = test_df.dropna()

    # Keep only valid binary outcomes.
    test_df = test_df[test_df[outcome_column].isin([0, 1])]
    test_df[outcome_column] = test_df[outcome_column].astype(int)

    if test_df.empty:
        return {
            "hypothesis": hypothesis_name,
            "null_hypothesis": null_hypothesis,
            "alternative_hypothesis": alternative_hypothesis,
            "test_type": "Chi-square test",
            "group_column": group_column,
            "exposed_group": exposed_group,
            "reference_group": reference_group,
            "outcome": outcome_column,
            "exposed_group_size": 0,
            "reference_group_size": 0,
            "exposed_outcome_rate": np.nan,
            "reference_outcome_rate": np.nan,
            "chi_square_statistic": np.nan,
            "p_value": np.nan,
            "odds_ratio": np.nan,
            "significant_at_0_05": False,
            "decision": "Skipped",
            "interpretation": "Skipped because no valid binary records were available.",
        }

    # Create contingency table.
    contingency_table = pd.crosstab(
        test_df[group_column],
        test_df[outcome_column],
    )

    # Make sure both binary outcome columns exist.
    for outcome_value in [0, 1]:
        if outcome_value not in contingency_table.columns:
            contingency_table[outcome_value] = 0

    contingency_table = contingency_table[[0, 1]]

    # Make sure both comparison groups exist.
    if exposed_group not in contingency_table.index:
        contingency_table.loc[exposed_group] = [0, 0]

    if reference_group not in contingency_table.index:
        contingency_table.loc[reference_group] = [0, 0]

    exposed_negative = int(contingency_table.loc[exposed_group, 0])
    exposed_positive = int(contingency_table.loc[exposed_group, 1])

    reference_negative = int(contingency_table.loc[reference_group, 0])
    reference_positive = int(contingency_table.loc[reference_group, 1])

    exposed_total = exposed_positive + exposed_negative
    reference_total = reference_positive + reference_negative

    if exposed_total == 0 or reference_total == 0:
        return {
            "hypothesis": hypothesis_name,
            "null_hypothesis": null_hypothesis,
            "alternative_hypothesis": alternative_hypothesis,
            "test_type": "Chi-square test",
            "group_column": group_column,
            "exposed_group": exposed_group,
            "reference_group": reference_group,
            "outcome": outcome_column,
            "exposed_group_size": exposed_total,
            "reference_group_size": reference_total,
            "exposed_outcome_rate": np.nan,
            "reference_outcome_rate": np.nan,
            "chi_square_statistic": np.nan,
            "p_value": np.nan,
            "odds_ratio": np.nan,
            "significant_at_0_05": False,
            "decision": "Skipped",
            "interpretation": "Skipped because one comparison group has zero records.",
        }

    chi_square_statistic, p_value, _, _ = chi2_contingency(contingency_table)

    exposed_rate = exposed_positive / exposed_total
    reference_rate = reference_positive / reference_total

    odds_ratio = calculate_odds_ratio(
        exposed_positive=exposed_positive,
        exposed_negative=exposed_negative,
        reference_positive=reference_positive,
        reference_negative=reference_negative,
    )

    significant = bool(p_value < 0.05)

    if significant:
        decision = "Reject H0"
        interpretation = (
            f"{interpret_p_value(p_value)} association found. "
            f"{exposed_group} has an outcome rate of {exposed_rate:.2%} for "
            f"{outcome_column}, compared with {reference_rate:.2%} for "
            f"{reference_group}. Odds ratio = {odds_ratio}, which indicates "
            f"{interpret_odds_ratio(odds_ratio).lower()}."
        )
    else:
        decision = "Fail to reject H0"
        interpretation = (
            f"No statistically significant association found between "
            f"{group_column} and {outcome_column} at the 0.05 significance level."
        )

    return {
        "hypothesis": hypothesis_name,
        "null_hypothesis": null_hypothesis,
        "alternative_hypothesis": alternative_hypothesis,
        "test_type": "Chi-square test",
        "group_column": group_column,
        "exposed_group": exposed_group,
        "reference_group": reference_group,
        "outcome": outcome_column,
        "exposed_group_size": exposed_total,
        "reference_group_size": reference_total,
        "exposed_outcome_rate": round(exposed_rate, 4),
        "reference_outcome_rate": round(reference_rate, 4),
        "chi_square_statistic": round(float(chi_square_statistic), 4),
        "p_value": round(float(p_value), 6),
        "odds_ratio": odds_ratio,
        "significant_at_0_05": significant,
        "decision": decision,
        "interpretation": interpretation,
    }


def run_stress_health_risk_test(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Run proposal Hypothesis 2.

    H0:
        Stress level does not correlate with heightened health risk.

    H1:
        Higher stress levels are significantly correlated with elevated health risk.

    This test evaluates:
    - stress_level vs health_score
    - stress_level vs health_risk_binary
    """

    hypothesis_name = "Hypothesis 2: Stress and Health Risk"

    null_hypothesis = (
        "Stress level does not correlate with heightened health risk."
    )

    alternative_hypothesis = (
        "Higher stress levels are significantly correlated with elevated health risk."
    )

    required_columns = [
        "stress_level",
        "health_score",
        "health_risk_binary",
    ]

    for column in required_columns:
        if column not in df.columns:
            return {
                "hypothesis": hypothesis_name,
                "null_hypothesis": null_hypothesis,
                "alternative_hypothesis": alternative_hypothesis,
                "test_type": "Pearson and Spearman correlation",
                "feature": "stress_level",
                "outcome": "health_score / health_risk_binary",
                "sample_size": np.nan,
                "pearson_corr_stress_health_score": np.nan,
                "pearson_p_value_health_score": np.nan,
                "spearman_corr_stress_health_score": np.nan,
                "spearman_p_value_health_score": np.nan,
                "spearman_corr_stress_binary_risk": np.nan,
                "spearman_p_value_binary_risk": np.nan,
                "significant_at_0_05": False,
                "decision": "Skipped",
                "interpretation": f"Skipped because required column is missing: {column}",
            }

    test_df = df[required_columns].copy()

    test_df["stress_level"] = pd.to_numeric(
        test_df["stress_level"],
        errors="coerce",
    )

    test_df["health_score"] = pd.to_numeric(
        test_df["health_score"],
        errors="coerce",
    )

    test_df["health_risk_binary"] = safe_binary_series(
        test_df["health_risk_binary"],
    )

    test_df = test_df.dropna()

    if test_df.shape[0] < 20:
        return {
            "hypothesis": hypothesis_name,
            "null_hypothesis": null_hypothesis,
            "alternative_hypothesis": alternative_hypothesis,
            "test_type": "Pearson and Spearman correlation",
            "feature": "stress_level",
            "outcome": "health_score / health_risk_binary",
            "sample_size": test_df.shape[0],
            "pearson_corr_stress_health_score": np.nan,
            "pearson_p_value_health_score": np.nan,
            "spearman_corr_stress_health_score": np.nan,
            "spearman_p_value_health_score": np.nan,
            "spearman_corr_stress_binary_risk": np.nan,
            "spearman_p_value_binary_risk": np.nan,
            "significant_at_0_05": False,
            "decision": "Skipped",
            "interpretation": "Skipped because there are fewer than 20 valid records.",
        }

    pearson_corr_score, pearson_p_score = pearsonr(
        test_df["stress_level"],
        test_df["health_score"],
    )

    spearman_corr_score, spearman_p_score = spearmanr(
        test_df["stress_level"],
        test_df["health_score"],
    )

    spearman_corr_binary, spearman_p_binary = spearmanr(
        test_df["stress_level"],
        test_df["health_risk_binary"],
    )

    significant = bool(
        pearson_p_score < 0.05
        or spearman_p_score < 0.05
        or spearman_p_binary < 0.05
    )

    if significant:
        decision = "Reject H0"
        interpretation = (
            "Statistically significant relationship found between stress level "
            "and health risk indicators. This supports the alternative hypothesis "
            "that stress is associated with elevated health risk."
        )
    else:
        decision = "Fail to reject H0"
        interpretation = (
            "No statistically significant relationship found between stress level "
            "and health risk indicators at the 0.05 significance level."
        )

    return {
        "hypothesis": hypothesis_name,
        "null_hypothesis": null_hypothesis,
        "alternative_hypothesis": alternative_hypothesis,
        "test_type": "Pearson and Spearman correlation",
        "feature": "stress_level",
        "outcome": "health_score / health_risk_binary",
        "sample_size": test_df.shape[0],
        "pearson_corr_stress_health_score": round(float(pearson_corr_score), 4),
        "pearson_p_value_health_score": round(float(pearson_p_score), 6),
        "spearman_corr_stress_health_score": round(float(spearman_corr_score), 4),
        "spearman_p_value_health_score": round(float(spearman_p_score), 6),
        "spearman_corr_stress_binary_risk": round(float(spearman_corr_binary), 4),
        "spearman_p_value_binary_risk": round(float(spearman_p_binary), 6),
        "significant_at_0_05": significant,
        "decision": decision,
        "interpretation": interpretation,
    }


# ============================================================
# STATISTICAL ANALYZER CLASS
# ============================================================

@dataclass
class StatisticalAnalyzer:
    """
    OOP-style statistical analysis runner.

    This class loads the analysis dataset from MySQL, performs correlation
    analysis, tests the formal proposal hypotheses, creates summary outputs,
    and saves report-ready results.
    """

    target_column: str = "health_score"

    # --------------------------------------------------------
    # MYSQL DATA LOADING
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load analysis dataset from MySQL using SQL joins.

        This combines:
        - hourly_behavior
        - dates
        - hours
        - daily_health_context
        - weather_context

        Returns
        -------
        pd.DataFrame
            Joined analysis dataset.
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
                hb.calories_per_step,
                hb.hourly_behavior_risk,

                hb.rolling_6hr_steps,
                hb.rolling_6hr_calories,
                hb.rolling_6hr_intensity,

                dhc.daily_total_steps AS DailyTotalSteps,
                dhc.daily_calories AS DailyCalories,
                dhc.daily_sedentary_minutes AS DailySedentaryMinutes,
                dhc.daily_active_minutes AS DailyActiveMinutes,

                dhc.very_active_minutes AS VeryActiveMinutes,
                dhc.fairly_active_minutes AS FairlyActiveMinutes,
                dhc.lightly_active_minutes AS LightlyActiveMinutes,

                dhc.total_time_in_bed AS TotalTimeInBed,
                dhc.total_minutes_asleep AS TotalMinutesAsleep,
                dhc.sleep_efficiency AS SleepEfficiency,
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
                wc.pressure_hpa,
                wc.wind_speed_mps,
                wc.weather_condition,
                wc.heat_risk_flag,
                wc.humidity_risk_flag,
                wc.wind_risk_flag,
                wc.rain_flag,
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

        # Convert date/time columns after loading from MySQL.
        if "ActivityHour" in df.columns:
            df["ActivityHour"] = pd.to_datetime(
                df["ActivityHour"],
                errors="coerce",
            )

        if "ActivityDate" in df.columns:
            df["ActivityDate"] = pd.to_datetime(
                df["ActivityDate"],
                errors="coerce",
            )

        if self.target_column not in df.columns:
            raise ValueError(
                f"Required target column not found: {self.target_column}"
            )

        return df

    # --------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------

    def validate_required_columns(self, df: pd.DataFrame) -> None:
        """
        Validate required columns for proposal-based hypothesis testing.
        """

        required_columns = [
            "sleep_hours",
            "headache",
            "fatigue",
            "stress_level",
            "health_score",
            "health_risk_binary",
            "screen_time_hours",
            "mild_illness",
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "The MySQL query output is missing required columns: "
                f"{missing_columns}"
            )

    # --------------------------------------------------------
    # GROUP CREATION
    # --------------------------------------------------------

    def create_group_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create group variables for proposal-based hypothesis testing.

        Groups:
        - Low Sleep / Moderate Sleep / Normal Sleep
        - High Stress / Medium Stress / Low Stress
        - High Screen Time / Moderate Screen Time / Low Screen Time
        - Active Hour / Sedentary Hour / Neutral Hour
        - Weather Risk Present / No Weather Risk
        """

        grouped_df = df.copy()

        # Convert numeric columns safely before grouping.
        grouped_df["sleep_hours"] = pd.to_numeric(
            grouped_df["sleep_hours"],
            errors="coerce",
        )

        grouped_df["stress_level"] = pd.to_numeric(
            grouped_df["stress_level"],
            errors="coerce",
        )

        grouped_df["screen_time_hours"] = pd.to_numeric(
            grouped_df["screen_time_hours"],
            errors="coerce",
        )

        # Sleep group:
        # Low Sleep = less than 6 hours
        # Normal Sleep = 7 or more hours
        grouped_df["sleep_group"] = np.where(
            grouped_df["sleep_hours"] < 6,
            "Low Sleep",
            np.where(
                grouped_df["sleep_hours"] >= 7,
                "Normal Sleep",
                "Moderate Sleep",
            ),
        )

        # Stress group:
        # High Stress = stress level >= 7
        # Low Stress = stress level <= 4
        grouped_df["stress_group"] = np.where(
            grouped_df["stress_level"] >= 7,
            "High Stress",
            np.where(
                grouped_df["stress_level"] <= 4,
                "Low Stress",
                "Medium Stress",
            ),
        )

        # Screen time group:
        # High Screen Time = 7 or more hours
        # Low Screen Time = 4 or fewer hours
        grouped_df["screen_time_group"] = np.where(
            grouped_df["screen_time_hours"] >= 7,
            "High Screen Time",
            np.where(
                grouped_df["screen_time_hours"] <= 4,
                "Low Screen Time",
                "Moderate Screen Time",
            ),
        )

        # Activity group for additional interpretation.
        if "is_active_hour" in grouped_df.columns and "is_sedentary_hour" in grouped_df.columns:
            grouped_df["activity_group"] = np.where(
                grouped_df["is_active_hour"] == 1,
                "Active Hour",
                np.where(
                    grouped_df["is_sedentary_hour"] == 1,
                    "Sedentary Hour",
                    "Neutral Hour",
                ),
            )
        else:
            grouped_df["activity_group"] = "Activity Not Available"

        # Weather group for additional interpretation.
        if "weather_risk_score" in grouped_df.columns:
            grouped_df["weather_risk_score"] = pd.to_numeric(
                grouped_df["weather_risk_score"],
                errors="coerce",
            )

            grouped_df["weather_risk_group"] = np.where(
                grouped_df["weather_risk_score"] > 0,
                "Weather Risk Present",
                "No Weather Risk",
            )
        else:
            grouped_df["weather_risk_group"] = "Weather Not Available"

        return grouped_df

    # --------------------------------------------------------
    # CORRELATION ANALYSIS
    # --------------------------------------------------------

    def get_numeric_analysis_columns(self, df: pd.DataFrame) -> list[str]:
        """
        Select numeric columns for correlation analysis with health_score.

        This provides broader statistical context beyond the three formal
        proposal hypotheses.
        """

        candidate_columns = [
            # Hourly behavior
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "is_active_hour",
            "is_sedentary_hour",
            "is_high_intensity_hour",
            "calories_per_step",
            "hourly_behavior_risk",

            # Rolling behavior
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",

            # Daily activity and sleep
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "VeryActiveMinutes",
            "FairlyActiveMinutes",
            "LightlyActiveMinutes",
            "TotalMinutesAsleep",
            "SleepEfficiency",
            "sleep_hours",
            "sedentary_hours",

            # Synthetic lifestyle and symptoms
            "screen_time_hours",
            "caffeine_intake",
            "stress_level",
            "fatigue",
            "headache",
            "mild_illness",

            # Weather features
            "temperature_c",
            "humidity_percent",
            "pressure_hpa",
            "wind_speed_mps",
            "weather_risk_score",
        ]

        return [
            column for column in candidate_columns
            if column in df.columns
        ]

    def run_correlation_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run Pearson and Spearman correlation analysis against health_score.

        Pearson correlation:
            Measures linear relationship.

        Spearman correlation:
            Measures rank-based monotonic relationship.
        """

        print_section("1. Correlation Analysis with Health Score")

        numeric_columns = self.get_numeric_analysis_columns(df)

        results = []

        for column in numeric_columns:
            temp_df = df[[column, self.target_column]].copy()

            temp_df[column] = pd.to_numeric(
                temp_df[column],
                errors="coerce",
            )

            temp_df[self.target_column] = pd.to_numeric(
                temp_df[self.target_column],
                errors="coerce",
            )

            temp_df = temp_df.dropna()

            # Skip small or constant columns.
            if temp_df.shape[0] < 20:
                continue

            if temp_df[column].nunique() <= 1:
                continue

            pearson_corr, pearson_p = pearsonr(
                temp_df[column],
                temp_df[self.target_column],
            )

            spearman_corr, spearman_p = spearmanr(
                temp_df[column],
                temp_df[self.target_column],
            )

            results.append({
                "feature": column,
                "pearson_correlation": round(float(pearson_corr), 4),
                "pearson_p_value": round(float(pearson_p), 6),
                "spearman_correlation": round(float(spearman_corr), 4),
                "spearman_p_value": round(float(spearman_p), 6),
                "sample_size": temp_df.shape[0],
            })

        correlation_results = pd.DataFrame(results)

        if not correlation_results.empty:
            correlation_results["absolute_pearson"] = (
                correlation_results["pearson_correlation"].abs()
            )

            correlation_results = (
                correlation_results
                .sort_values("absolute_pearson", ascending=False)
                .drop(columns=["absolute_pearson"])
                .reset_index(drop=True)
            )

        correlation_results.to_csv(
            STAT_REPORT_DIR / "correlation_with_health_score.csv",
            index=False,
        )

        print_table(
            "Top Correlations with Health Score",
            correlation_results,
            max_rows=15,
        )

        return correlation_results

    # --------------------------------------------------------
    # PROPOSAL HYPOTHESIS TESTING
    # --------------------------------------------------------

    def run_proposal_hypothesis_tests(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run the three hypotheses stated in the project proposal.
        """

        print_section("2. Proposal-Based Hypothesis Testing")

        grouped_df = self.create_group_variables(df)

        results: list[dict[str, Any]] = []

        # ----------------------------------------------------
        # Hypothesis 1: Sleep and Health Risk
        # ----------------------------------------------------

        results.append(
            run_binary_association_test(
                df=grouped_df,
                hypothesis_name="Hypothesis 1A: Sleep and Headache",
                null_hypothesis=(
                    "Sleep length does not significantly affect the chances of headaches."
                ),
                alternative_hypothesis=(
                    "Shorter sleep significantly increases the chances of headaches."
                ),
                group_column="sleep_group",
                exposed_group="Low Sleep",
                reference_group="Normal Sleep",
                outcome_column="headache",
            )
        )

        results.append(
            run_binary_association_test(
                df=grouped_df,
                hypothesis_name="Hypothesis 1B: Sleep and Fatigue",
                null_hypothesis=(
                    "Sleep length does not significantly affect the chances of fatigue."
                ),
                alternative_hypothesis=(
                    "Shorter sleep significantly increases the chances of fatigue."
                ),
                group_column="sleep_group",
                exposed_group="Low Sleep",
                reference_group="Normal Sleep",
                outcome_column="fatigue",
            )
        )

        # ----------------------------------------------------
        # Hypothesis 2: Stress and Health Risk
        # ----------------------------------------------------

        results.append(
            run_stress_health_risk_test(grouped_df)
        )

        # ----------------------------------------------------
        # Hypothesis 3: Screen Time and Tiredness
        # ----------------------------------------------------

        results.append(
            run_binary_association_test(
                df=grouped_df,
                hypothesis_name="Hypothesis 3A: Screen Time and Fatigue",
                null_hypothesis=(
                    "There is no association between screen time and fatigue."
                ),
                alternative_hypothesis=(
                    "Higher screen time is associated with greater fatigue."
                ),
                group_column="screen_time_group",
                exposed_group="High Screen Time",
                reference_group="Low Screen Time",
                outcome_column="fatigue",
            )
        )

        results.append(
            run_binary_association_test(
                df=grouped_df,
                hypothesis_name="Hypothesis 3B: Screen Time and Mild Illness",
                null_hypothesis=(
                    "There is no association between screen time and mild illness."
                ),
                alternative_hypothesis=(
                    "Higher screen time is associated with greater mild illness."
                ),
                group_column="screen_time_group",
                exposed_group="High Screen Time",
                reference_group="Low Screen Time",
                outcome_column="mild_illness",
            )
        )

        hypothesis_results = pd.DataFrame(results)

        hypothesis_results.to_csv(
            STAT_REPORT_DIR / "proposal_hypothesis_results.csv",
            index=False,
        )

        print_table(
            "Proposal Hypothesis Results",
            hypothesis_results,
            max_rows=10,
        )

        return hypothesis_results

    # --------------------------------------------------------
    # GROUP SUMMARY
    # --------------------------------------------------------

    def create_group_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create group-level summary tables.

        These summaries make statistical findings easier to explain in the
        final report.
        """

        print_section("3. Group Summary Analysis")

        grouped_df = self.create_group_variables(df)

        summary_outputs = []

        group_columns = [
            "sleep_group",
            "stress_group",
            "screen_time_group",
            "activity_group",
            "weather_risk_group",
        ]

        for group_column in group_columns:
            summary = (
                grouped_df
                .groupby(group_column, as_index=False)
                .agg(
                    record_count=("Id", "count"),
                    average_health_score=("health_score", "mean"),
                    headache_rate=("headache", "mean"),
                    fatigue_rate=("fatigue", "mean"),
                    mild_illness_rate=("mild_illness", "mean"),
                    average_sleep_hours=("sleep_hours", "mean"),
                    average_stress=("stress_level", "mean"),
                    average_screen_time=("screen_time_hours", "mean"),
                )
            )

            summary.insert(0, "group_type", group_column)
            summary_outputs.append(summary)

        group_summary = pd.concat(summary_outputs, ignore_index=True)

        numeric_columns = group_summary.select_dtypes(include="number").columns
        group_summary[numeric_columns] = group_summary[numeric_columns].round(4)

        group_summary.to_csv(
            STAT_REPORT_DIR / "group_summary_results.csv",
            index=False,
        )

        print_table(
            "Group Summary Results",
            group_summary,
            max_rows=20,
        )

        return group_summary

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_top_correlations(
        self,
        correlation_results: pd.DataFrame,
    ) -> None:
        """
        Save a bar chart of the strongest correlations with health score.
        """

        if correlation_results.empty:
            print("No correlation results available for plotting.")
            return

        plot_df = correlation_results.copy()

        plot_df["absolute_pearson"] = (
            plot_df["pearson_correlation"].abs()
        )

        plot_df = (
            plot_df
            .sort_values("absolute_pearson", ascending=False)
            .head(10)
            .sort_values("pearson_correlation")
        )

        plt.figure(figsize=(10, 6))
        plt.barh(
            plot_df["feature"],
            plot_df["pearson_correlation"],
        )
        plt.title("Top Pearson Correlations with Health Score")
        plt.xlabel("Pearson Correlation")
        plt.ylabel("Feature")
        plt.tight_layout()

        plt.savefig(
            STAT_FIGURE_DIR / "top_correlations_health_score.png",
            dpi=300,
        )

        plt.close()

    def plot_proposal_outcome_rates(
        self,
        hypothesis_results: pd.DataFrame,
    ) -> None:
        """
        Save a grouped bar chart comparing exposed and reference outcome rates.

        This plot applies only to chi-square binary outcome tests.
        """

        plot_df = hypothesis_results[
            hypothesis_results["test_type"] == "Chi-square test"
        ].copy()

        plot_df = plot_df[
            plot_df["exposed_outcome_rate"].notna()
            & plot_df["reference_outcome_rate"].notna()
        ]

        if plot_df.empty:
            print("No proposal outcome-rate results available for plotting.")
            return

        x_positions = np.arange(len(plot_df))
        bar_width = 0.35

        plt.figure(figsize=(12, 6))

        plt.bar(
            x_positions - bar_width / 2,
            plot_df["exposed_outcome_rate"],
            width=bar_width,
            label="Exposed Group",
        )

        plt.bar(
            x_positions + bar_width / 2,
            plot_df["reference_outcome_rate"],
            width=bar_width,
            label="Reference Group",
        )

        plt.xticks(
            x_positions,
            plot_df["hypothesis"],
            rotation=30,
            ha="right",
        )

        plt.title("Proposal Hypothesis Outcome Rate Comparison")
        plt.xlabel("Hypothesis Test")
        plt.ylabel("Outcome Rate")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            STAT_FIGURE_DIR / "proposal_outcome_rate_comparison.png",
            dpi=300,
        )

        plt.close()

    def plot_stress_health_relationship(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Save a scatter plot showing stress level vs health score.

        This supports Hypothesis 2.
        """

        if "stress_level" not in df.columns or "health_score" not in df.columns:
            print("Stress plot skipped because required columns are missing.")
            return

        sample_df = df[["stress_level", "health_score"]].dropna()

        if sample_df.empty:
            print("Stress plot skipped because no valid records are available.")
            return

        sample_df = sample_df.sample(
            n=min(3000, len(sample_df)),
            random_state=42,
        )

        plt.figure(figsize=(8, 5))
        plt.scatter(
            sample_df["stress_level"],
            sample_df["health_score"],
            alpha=0.4,
        )
        plt.title("Stress Level vs Health Score")
        plt.xlabel("Stress Level")
        plt.ylabel("Health Score")
        plt.tight_layout()

        plt.savefig(
            STAT_FIGURE_DIR / "stress_health_relationship.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # INTERPRETATION SUMMARY
    # --------------------------------------------------------

    def save_interpretation_summary(
        self,
        correlation_results: pd.DataFrame,
        hypothesis_results: pd.DataFrame,
        group_summary: pd.DataFrame,
    ) -> None:
        """
        Save a Markdown interpretation summary for report writing.
        """

        summary_path = STAT_REPORT_DIR / "statistical_interpretation_summary.md"

        strongest_positive = pd.DataFrame()
        strongest_negative = pd.DataFrame()

        if not correlation_results.empty:
            strongest_positive = (
                correlation_results
                .sort_values("pearson_correlation", ascending=False)
                .head(5)
            )

            strongest_negative = (
                correlation_results
                .sort_values("pearson_correlation", ascending=True)
                .head(5)
            )

        significant_tests = hypothesis_results[
            hypothesis_results["significant_at_0_05"] == True
        ].copy()

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Statistical Analysis Summary\n\n")

            file.write("## Data Source\n\n")
            file.write(
                "The statistical analysis was performed using data loaded from "
                "the MySQL relational database. The analysis dataset was created "
                "using SQL joins across hourly behavior, dates, hours, daily health "
                "context, and weather context tables.\n\n"
            )

            file.write("## Purpose\n\n")
            file.write(
                "This statistical analysis tested the three formal hypotheses "
                "defined in the project proposal. The analysis examined whether "
                "sleep, stress, and screen time are associated with health risk "
                "and symptom outcomes such as headache, fatigue, and mild illness.\n\n"
            )

            file.write("## Proposal Hypotheses\n\n")

            file.write("### Hypothesis 1: Sleep and Health Risk\n\n")
            file.write(
                "- H0: Sleep length does not significantly affect headache or fatigue.\n"
                "- H1: Shorter sleep increases the chances of headache and fatigue.\n\n"
            )

            file.write("### Hypothesis 2: Stress and Health Risk\n\n")
            file.write(
                "- H0: Stress level does not correlate with heightened health risk.\n"
                "- H1: Higher stress levels are significantly correlated with elevated health risk.\n\n"
            )

            file.write("### Hypothesis 3: Screen Time and Tiredness\n\n")
            file.write(
                "- H0: Screen time has no correlation with fatigue or mild illness.\n"
                "- H1: More screen time is linked to more fatigue and mild illness.\n\n"
            )

            file.write("## Methods Used\n\n")
            file.write(
                "- Chi-square tests were used for binary symptom outcomes.\n"
                "- Odds ratios were used to compare likelihood of symptoms between groups.\n"
                "- Pearson and Spearman correlations were used for stress and health-risk relationships.\n"
                "- Group summaries were used to support practical interpretation.\n\n"
            )

            file.write("## Strongest Positive Correlations with Health Score\n\n")
            file.write(dataframe_to_markdown(strongest_positive))

            file.write("\n## Strongest Negative Correlations with Health Score\n\n")
            file.write(dataframe_to_markdown(strongest_negative))

            file.write("\n## Proposal Hypothesis Test Results\n\n")

            selected_hypothesis_columns = [
                column for column in [
                    "hypothesis",
                    "test_type",
                    "outcome",
                    "p_value",
                    "odds_ratio",
                    "significant_at_0_05",
                    "decision",
                    "interpretation",
                ]
                if column in hypothesis_results.columns
            ]

            file.write(
                dataframe_to_markdown(
                    hypothesis_results[selected_hypothesis_columns]
                )
            )

            file.write("\n## Significant Findings\n\n")

            if significant_tests.empty:
                file.write(
                    "No proposal hypothesis tests were statistically significant "
                    "at the 0.05 level.\n\n"
                )
            else:
                file.write(dataframe_to_markdown(significant_tests))

            file.write("\n## Interpretation\n\n")
            file.write(
                "The statistical findings help determine whether key lifestyle "
                "variables are meaningfully associated with health risk and symptom "
                "outcomes. These results support the next modeling phase by helping "
                "justify the inclusion of sleep, stress, screen time, activity, and "
                "weather-related variables as candidate predictors.\n\n"
            )

            file.write("## Recommendation\n\n")
            file.write(
                "The machine learning phase should include sleep hours, stress level, "
                "screen time, sedentary behavior, activity intensity, rolling activity "
                "features, and weather-risk features. These variables align with the "
                "proposal hypotheses and support the goal of predicting health risk "
                "from digital lifestyle behavior.\n\n"
            )

            file.write("## Limitations\n\n")
            file.write(
                "Some lifestyle and symptom variables were synthetically generated "
                "because the original Fitbit dataset does not include screen time, "
                "stress, fatigue, headache, or mild illness. Therefore, statistical "
                "results should be interpreted as analytical simulation findings, "
                "not clinical conclusions.\n"
            )

        print(f"\nInterpretation summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN WORKFLOW
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the complete Story 7 statistical analysis workflow.
        """

        print_section("Starting Story 7: Proposal-Based Statistical Analysis")

        df = self.load_dataset_from_mysql()
        self.validate_required_columns(df)

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        correlation_results = self.run_correlation_analysis(df)

        hypothesis_results = self.run_proposal_hypothesis_tests(df)

        group_summary = self.create_group_summary(df)

        self.plot_top_correlations(correlation_results)
        self.plot_proposal_outcome_rates(hypothesis_results)
        self.plot_stress_health_relationship(df)

        self.save_interpretation_summary(
            correlation_results=correlation_results,
            hypothesis_results=hypothesis_results,
            group_summary=group_summary,
        )

        print_section("Statistical Analysis Completed Successfully")
        print(f"Reports saved to: {STAT_REPORT_DIR}")
        print(f"Figures saved to: {STAT_FIGURE_DIR}")


# ============================================================
# MAIN RUNNER
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.analysis.statistical_analysis
    """

    analyzer = StatisticalAnalyzer()
    analyzer.run()


if __name__ == "__main__":
    main()