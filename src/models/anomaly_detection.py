"""
Behavioral Anomaly Detection

Purpose:
This script detects unusual lifestyle and health-behavior patterns from the
MySQL analytical dataset.

Requirement:
"To spot significant behavioral shifts, employ anomaly detection techniques."

Methods Used:
1. Isolation Forest
   - Detects unusual multivariate lifestyle patterns.

2. Z-score anomaly detection
   - Detects feature-level unusual values such as very high stress,
     very low sleep, unusually high sedentary time, or very low activity.

Data Source:
    MySQL relational database

Analysis Level:
    User-day level

Why user-day level?
    Daily records are easier to interpret than hourly records because anomaly
    detection is meant to identify unusual lifestyle days or behavioral shifts.

Outputs:
    reports/anomalies/
        anomaly_detection_summary.csv
        behavioral_anomaly_records.csv
        zscore_anomaly_summary.csv
        anomaly_feature_profile.csv
        anomaly_interpretation_summary.md

    reports/figures/anomalies/
        anomaly_score_distribution.png
        anomaly_pca_scatter.png
        anomaly_rate_by_date.png
        anomaly_feature_profile.png

    models/outputs/
        behavioral_isolation_forest_model.joblib

Run:
    python -m src.models.anomaly_detection
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

# Use non-GUI backend to avoid Tkinter errors on Windows.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import ROOT_DIR, DEFAULT_RANDOM_STATE
from src.database.mysql_connection import get_database_connection


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

ANOMALY_REPORT_DIR = ROOT_DIR / "reports" / "anomalies"
ANOMALY_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "anomalies"
MODEL_OUTPUT_DIR = ROOT_DIR / "models" / "outputs"

ANOMALY_REPORT_DIR.mkdir(parents=True, exist_ok=True)
ANOMALY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TERMINAL HELPERS
# ============================================================

def print_section(title: str) -> None:
    """
    Print a clean terminal section title.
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
# ANOMALY DETECTION CLASS
# ============================================================

@dataclass
class BehavioralAnomalyDetector:
    """
    OOP-style anomaly detection runner.

    This class:
    - loads data from MySQL
    - aggregates hourly records into user-day records
    - detects unusual behavior using Isolation Forest
    - detects feature-level anomalies using Z-score
    - saves report-ready outputs and charts
    """

    random_state: int = DEFAULT_RANDOM_STATE
    contamination: float = 0.05
    zscore_threshold: float = 3.0

    # --------------------------------------------------------
    # DATA LOADING
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load anomaly detection dataset from MySQL using SQL joins.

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
    # USER-DAY AGGREGATION
    # --------------------------------------------------------

    def create_user_day_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate hourly records into user-day records.

        Anomaly detection is performed at user-day level because unusual daily
        lifestyle patterns are easier to explain and visualize.
        """

        print_section("Creating User-Day Dataset for Anomaly Detection")

        user_day_df = (
            df.groupby(["Id", "ActivityDate"], as_index=False)
            .agg(
                record_count=("ActivityHour", "count"),

                # Activity behavior
                average_hourly_steps=("StepTotal", "mean"),
                total_daily_steps_from_hourly=("StepTotal", "sum"),
                average_hourly_calories=("Calories", "mean"),
                average_total_intensity=("TotalIntensity", "mean"),
                active_hour_rate=("is_active_hour", "mean"),
                sedentary_hour_rate=("is_sedentary_hour", "mean"),
                high_intensity_hour_rate=("is_high_intensity_hour", "mean"),
                average_rolling_6hr_steps=("rolling_6hr_steps", "mean"),
                average_rolling_6hr_intensity=("rolling_6hr_intensity", "mean"),

                # Daily context
                daily_total_steps=("DailyTotalSteps", "mean"),
                daily_calories=("DailyCalories", "mean"),
                daily_sedentary_minutes=("DailySedentaryMinutes", "mean"),
                daily_active_minutes=("DailyActiveMinutes", "mean"),

                # Lifestyle features
                sleep_hours=("sleep_hours", "mean"),
                sedentary_hours=("sedentary_hours", "mean"),
                screen_time_hours=("screen_time_hours", "mean"),
                caffeine_intake=("caffeine_intake", "mean"),
                stress_level=("stress_level", "mean"),

                # Symptom and health outcome fields for profiling
                headache_rate=("headache", "mean"),
                fatigue_rate=("fatigue", "mean"),
                mild_illness_rate=("mild_illness", "mean"),
                average_health_score=("health_score", "mean"),
                high_risk_rate=("health_risk_binary", "mean"),

                # Weather context
                average_temperature=("temperature_c", "mean"),
                average_humidity=("humidity_percent", "mean"),
                average_weather_risk=("weather_risk_score", "mean"),
            )
            .sort_values(["Id", "ActivityDate"])
        )

        numeric_columns = user_day_df.select_dtypes(include="number").columns
        user_day_df[numeric_columns] = user_day_df[numeric_columns].round(4)

        print(f"User-day dataset shape: {user_day_df.shape}")

        return user_day_df

    # --------------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------------

    def get_anomaly_features(self, user_day_df: pd.DataFrame) -> list[str]:
        """
        Select behavioral features used for anomaly detection.

        Health outcomes are not used to define anomalies directly.
        They are used later to profile whether anomalous days are also risky.
        """

        candidate_features = [
            # Activity behavior
            "average_hourly_steps",
            "total_daily_steps_from_hourly",
            "average_hourly_calories",
            "average_total_intensity",
            "active_hour_rate",
            "sedentary_hour_rate",
            "high_intensity_hour_rate",
            "average_rolling_6hr_steps",
            "average_rolling_6hr_intensity",

            # Daily activity context
            "daily_total_steps",
            "daily_calories",
            "daily_sedentary_minutes",
            "daily_active_minutes",

            # Lifestyle behavior
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "caffeine_intake",
            "stress_level",

            # Weather context
            "average_temperature",
            "average_humidity",
            "average_weather_risk",
        ]

        selected_features = [
            feature for feature in candidate_features
            if feature in user_day_df.columns
        ]

        return selected_features

    def prepare_anomaly_matrix(
        self,
        user_day_df: pd.DataFrame,
    ) -> tuple[np.ndarray, list[str], StandardScaler, pd.DataFrame]:
        """
        Prepare scaled feature matrix for anomaly detection.

        Isolation Forest does not require scaling strictly, but scaling helps
        keep feature contributions easier to compare with Z-score analysis.
        """

        feature_columns = self.get_anomaly_features(user_day_df)

        if not feature_columns:
            raise ValueError("No anomaly detection features were selected.")

        feature_df = user_day_df[feature_columns].copy()

        for column in feature_columns:
            feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")
            feature_df[column] = feature_df[column].fillna(feature_df[column].median())

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(feature_df)

        scaled_feature_df = pd.DataFrame(
            scaled_features,
            columns=feature_columns,
            index=user_day_df.index,
        )

        return scaled_features, feature_columns, scaler, scaled_feature_df

    # --------------------------------------------------------
    # ISOLATION FOREST
    # --------------------------------------------------------

    def run_isolation_forest(
        self,
        scaled_features: np.ndarray,
    ) -> IsolationForest:
        """
        Fit Isolation Forest anomaly detection model.

        Isolation Forest returns:
        - 1 for normal records
        - -1 for anomaly records
        """

        model = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=self.random_state,
        )

        model.fit(scaled_features)

        return model

    def create_isolation_forest_output(
        self,
        user_day_df: pd.DataFrame,
        model: IsolationForest,
        scaled_features: np.ndarray,
    ) -> pd.DataFrame:
        """
        Create anomaly labels and scores from Isolation Forest.
        """

        output_df = user_day_df.copy()

        raw_labels = model.predict(scaled_features)

        # Convert Isolation Forest output:
        # -1 = anomaly
        # 1 = normal
        output_df["isolation_forest_label"] = raw_labels
        output_df["is_anomaly"] = np.where(raw_labels == -1, 1, 0)

        # Lower decision_function score means more abnormal.
        output_df["anomaly_score"] = model.decision_function(scaled_features)

        # Rank most anomalous records first.
        output_df["anomaly_rank"] = (
            output_df["anomaly_score"]
            .rank(method="first", ascending=True)
            .astype(int)
        )

        return output_df

    # --------------------------------------------------------
    # Z-SCORE ANOMALY DETECTION
    # --------------------------------------------------------

    def run_zscore_detection(
        self,
        scaled_feature_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Detect feature-level anomalies using absolute Z-score threshold.

        A record is considered a Z-score anomaly if at least one selected
        feature has an absolute Z-score above the threshold.
        """

        zscore_df = scaled_feature_df.copy()

        zscore_flags = zscore_df.abs() >= self.zscore_threshold

        summary_rows = []

        for feature in zscore_df.columns:
            summary_rows.append({
                "feature": feature,
                "zscore_threshold": self.zscore_threshold,
                "anomaly_count": int(zscore_flags[feature].sum()),
                "anomaly_rate": round(float(zscore_flags[feature].mean()), 4),
                "max_absolute_zscore": round(float(zscore_df[feature].abs().max()), 4),
            })

        zscore_summary = pd.DataFrame(summary_rows)

        zscore_summary = (
            zscore_summary
            .sort_values("anomaly_count", ascending=False)
            .reset_index(drop=True)
        )

        zscore_summary.to_csv(
            ANOMALY_REPORT_DIR / "zscore_anomaly_summary.csv",
            index=False,
        )

        return zscore_summary

    def add_zscore_flags_to_output(
        self,
        output_df: pd.DataFrame,
        scaled_feature_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add Z-score anomaly count and strongest anomaly feature to output.
        """

        result_df = output_df.copy()

        absolute_zscores = scaled_feature_df.abs()

        result_df["zscore_anomaly_count"] = (
            absolute_zscores >= self.zscore_threshold
        ).sum(axis=1)

        result_df["max_absolute_zscore"] = absolute_zscores.max(axis=1).round(4)

        result_df["strongest_zscore_feature"] = absolute_zscores.idxmax(axis=1)

        result_df["is_zscore_anomaly"] = np.where(
            result_df["zscore_anomaly_count"] > 0,
            1,
            0,
        )

        return result_df

    # --------------------------------------------------------
    # SUMMARY OUTPUTS
    # --------------------------------------------------------

    def create_anomaly_summary(
        self,
        anomaly_output_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create overall anomaly summary.
        """

        total_records = anomaly_output_df.shape[0]
        anomaly_count = int(anomaly_output_df["is_anomaly"].sum())
        zscore_count = int(anomaly_output_df["is_zscore_anomaly"].sum())

        normal_records = anomaly_output_df[anomaly_output_df["is_anomaly"] == 0]
        anomaly_records = anomaly_output_df[anomaly_output_df["is_anomaly"] == 1]

        summary = pd.DataFrame([{
            "total_user_day_records": total_records,
            "isolation_forest_anomaly_count": anomaly_count,
            "isolation_forest_anomaly_rate": round(anomaly_count / total_records, 4),
            "zscore_anomaly_count": zscore_count,
            "zscore_anomaly_rate": round(zscore_count / total_records, 4),
            "average_health_score_normal": round(
                normal_records["average_health_score"].mean(), 4
            ),
            "average_health_score_anomaly": round(
                anomaly_records["average_health_score"].mean(), 4
            ),
            "high_risk_rate_normal": round(
                normal_records["high_risk_rate"].mean(), 4
            ),
            "high_risk_rate_anomaly": round(
                anomaly_records["high_risk_rate"].mean(), 4
            ),
            "average_stress_normal": round(
                normal_records["stress_level"].mean(), 4
            ),
            "average_stress_anomaly": round(
                anomaly_records["stress_level"].mean(), 4
            ),
            "average_sleep_normal": round(
                normal_records["sleep_hours"].mean(), 4
            ),
            "average_sleep_anomaly": round(
                anomaly_records["sleep_hours"].mean(), 4
            ),
        }])

        summary.to_csv(
            ANOMALY_REPORT_DIR / "anomaly_detection_summary.csv",
            index=False,
        )

        print_table("Anomaly Detection Summary", summary)

        return summary

    def create_anomaly_feature_profile(
        self,
        anomaly_output_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compare normal vs anomalous records by key behavioral features.
        """

        profile_features = [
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

        available_features = [
            feature for feature in profile_features
            if feature in anomaly_output_df.columns
        ]

        profile = (
            anomaly_output_df
            .groupby("is_anomaly", as_index=False)[available_features]
            .mean()
        )

        profile["record_type"] = np.where(
            profile["is_anomaly"] == 1,
            "Anomaly",
            "Normal",
        )

        numeric_columns = profile.select_dtypes(include="number").columns
        profile[numeric_columns] = profile[numeric_columns].round(4)

        profile.to_csv(
            ANOMALY_REPORT_DIR / "anomaly_feature_profile.csv",
            index=False,
        )

        print_table("Anomaly Feature Profile", profile)

        return profile

    def save_anomaly_records(
        self,
        anomaly_output_df: pd.DataFrame,
    ) -> None:
        """
        Save Power BI-ready anomaly records.
        """

        output_columns = [
            "Id",
            "ActivityDate",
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

        output_columns = [
            column for column in output_columns
            if column in anomaly_output_df.columns
        ]

        records_df = anomaly_output_df[output_columns].copy()

        records_df.to_csv(
            ANOMALY_REPORT_DIR / "behavioral_anomaly_records.csv",
            index=False,
        )

        print(f"Anomaly records saved: {ANOMALY_REPORT_DIR / 'behavioral_anomaly_records.csv'}")

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_anomaly_score_distribution(
        self,
        anomaly_output_df: pd.DataFrame,
    ) -> None:
        """
        Plot distribution of Isolation Forest anomaly scores.
        """

        plt.figure(figsize=(8, 5))
        plt.hist(
            anomaly_output_df["anomaly_score"],
            bins=30,
        )
        plt.title("Distribution of Isolation Forest Anomaly Scores")
        plt.xlabel("Anomaly Score")
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(
            ANOMALY_FIGURE_DIR / "anomaly_score_distribution.png",
            dpi=300,
        )

        plt.close()

    def plot_anomaly_pca_scatter(
        self,
        scaled_features: np.ndarray,
        anomaly_output_df: pd.DataFrame,
    ) -> None:
        """
        Visualize normal and anomalous records using PCA.

        PCA is only used for visualization.
        """

        pca = PCA(n_components=2, random_state=self.random_state)

        pca_features = pca.fit_transform(scaled_features)

        plt.figure(figsize=(8, 6))
        plt.scatter(
            pca_features[:, 0],
            pca_features[:, 1],
            c=anomaly_output_df["is_anomaly"],
            alpha=0.6,
        )
        plt.title("Behavioral Anomalies Visualized with PCA")
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.tight_layout()

        plt.savefig(
            ANOMALY_FIGURE_DIR / "anomaly_pca_scatter.png",
            dpi=300,
        )

        plt.close()

    def plot_anomaly_rate_by_date(
        self,
        anomaly_output_df: pd.DataFrame,
    ) -> None:
        """
        Plot anomaly rate over time.
        """

        daily_anomaly_rate = (
            anomaly_output_df
            .groupby("ActivityDate", as_index=False)
            .agg(anomaly_rate=("is_anomaly", "mean"))
            .sort_values("ActivityDate")
        )

        plt.figure(figsize=(10, 5))
        plt.plot(
            daily_anomaly_rate["ActivityDate"],
            daily_anomaly_rate["anomaly_rate"],
            marker="o",
        )
        plt.title("Daily Behavioral Anomaly Rate")
        plt.xlabel("Date")
        plt.ylabel("Anomaly Rate")
        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.savefig(
            ANOMALY_FIGURE_DIR / "anomaly_rate_by_date.png",
            dpi=300,
        )

        plt.close()

    def plot_anomaly_feature_profile(
        self,
        profile: pd.DataFrame,
    ) -> None:
        """
        Plot selected profile features for normal vs anomaly records.
        """

        selected_features = [
            "average_health_score",
            "high_risk_rate",
            "daily_active_minutes",
            "daily_sedentary_minutes",
            "sleep_hours",
            "screen_time_hours",
            "stress_level",
        ]

        selected_features = [
            feature for feature in selected_features
            if feature in profile.columns
        ]

        if not selected_features:
            print("No profile features available for anomaly profile plot.")
            return

        plot_df = profile.set_index("record_type")[selected_features].T

        plt.figure(figsize=(10, 6))

        for record_type in plot_df.columns:
            plt.plot(
                plot_df.index,
                plot_df[record_type],
                marker="o",
                label=record_type,
            )

        plt.title("Normal vs Anomaly Feature Profile")
        plt.xlabel("Feature")
        plt.ylabel("Average Value")
        plt.xticks(rotation=35, ha="right")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            ANOMALY_FIGURE_DIR / "anomaly_feature_profile.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # SAVE MODEL AND INTERPRETATION
    # --------------------------------------------------------

    def save_model(
        self,
        model: IsolationForest,
        scaler: StandardScaler,
        feature_columns: list[str],
    ) -> None:
        """
        Save Isolation Forest model and scaler.
        """

        output_path = MODEL_OUTPUT_DIR / "behavioral_isolation_forest_model.joblib"

        joblib.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_columns": feature_columns,
                "contamination": self.contamination,
                "zscore_threshold": self.zscore_threshold,
            },
            output_path,
        )

        print(f"Anomaly detection model saved to: {output_path}")

    def save_interpretation_summary(
        self,
        summary: pd.DataFrame,
        profile: pd.DataFrame,
        zscore_summary: pd.DataFrame,
    ) -> None:
        """
        Save report-ready anomaly interpretation summary.
        """

        summary_path = ANOMALY_REPORT_DIR / "anomaly_interpretation_summary.md"

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Behavioral Anomaly Detection Summary\n\n")

            file.write("## Purpose\n\n")
            file.write(
                "This analysis detected unusual lifestyle and health-behavior patterns "
                "using Isolation Forest and Z-score anomaly detection. The purpose was "
                "to identify significant behavioral shifts that may indicate higher "
                "health risk.\n\n"
            )

            file.write("## Data Source\n\n")
            file.write(
                "The anomaly detection dataset was loaded from the MySQL relational "
                "database using SQL joins across hourly behavior, date, hour, daily "
                "health context, and weather context tables.\n\n"
            )

            file.write("## Methods Used\n\n")
            file.write(
                "- Isolation Forest was used to detect multivariate behavioral anomalies.\n"
                "- Z-score analysis was used to detect feature-level unusual values.\n"
                "- Analysis was performed at user-day level for clear interpretation.\n\n"
            )

            file.write("## Overall Anomaly Summary\n\n")
            file.write(dataframe_to_markdown(summary))

            file.write("\n## Normal vs Anomaly Feature Profile\n\n")
            file.write(dataframe_to_markdown(profile))

            file.write("\n## Z-Score Anomaly Summary\n\n")
            file.write(dataframe_to_markdown(zscore_summary.head(10)))

            file.write("\n## Interpretation\n\n")
            file.write(
                "Anomaly records represent unusual daily lifestyle patterns compared "
                "with the rest of the dataset. These may include abnormal combinations "
                "of low activity, high sedentary time, poor sleep, high screen time, "
                "or high stress. The anomaly output can support dashboard alerts and "
                "future decision-support monitoring.\n\n"
            )

            file.write("## Recommendation\n\n")
            file.write(
                "Anomaly labels should be loaded into MySQL and connected to Power BI. "
                "The dashboard can then show anomaly rate over time, high-risk anomaly "
                "records, and lifestyle factors most associated with unusual behavior.\n"
            )

        print(f"Anomaly interpretation summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN WORKFLOW
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the complete anomaly detection workflow.
        """

        print_section("Starting Behavioral Anomaly Detection")

        df = self.load_dataset_from_mysql()

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        user_day_df = self.create_user_day_dataset(df)

        scaled_features, feature_columns, scaler, scaled_feature_df = (
            self.prepare_anomaly_matrix(user_day_df)
        )

        print_section("Anomaly Detection Feature Summary")
        print(f"Number of records: {scaled_features.shape[0]}")
        print(f"Number of features: {len(feature_columns)}")
        print("Features used:")
        for feature in feature_columns:
            print(f"- {feature}")

        isolation_forest = self.run_isolation_forest(scaled_features)

        anomaly_output_df = self.create_isolation_forest_output(
            user_day_df=user_day_df,
            model=isolation_forest,
            scaled_features=scaled_features,
        )

        zscore_summary = self.run_zscore_detection(scaled_feature_df)

        anomaly_output_df = self.add_zscore_flags_to_output(
            output_df=anomaly_output_df,
            scaled_feature_df=scaled_feature_df,
        )

        summary = self.create_anomaly_summary(anomaly_output_df)

        profile = self.create_anomaly_feature_profile(anomaly_output_df)

        self.save_anomaly_records(anomaly_output_df)

        self.plot_anomaly_score_distribution(anomaly_output_df)
        self.plot_anomaly_pca_scatter(scaled_features, anomaly_output_df)
        self.plot_anomaly_rate_by_date(anomaly_output_df)
        self.plot_anomaly_feature_profile(profile)

        self.save_model(
            model=isolation_forest,
            scaler=scaler,
            feature_columns=feature_columns,
        )

        self.save_interpretation_summary(
            summary=summary,
            profile=profile,
            zscore_summary=zscore_summary,
        )

        print_section("Behavioral Anomaly Detection Completed Successfully")
        print(f"Reports saved to: {ANOMALY_REPORT_DIR}")
        print(f"Figures saved to: {ANOMALY_FIGURE_DIR}")
        print(f"Model saved to: {MODEL_OUTPUT_DIR}")


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.models.anomaly_detection
    """

    detector = BehavioralAnomalyDetector()
    detector.run()


if __name__ == "__main__":
    main()