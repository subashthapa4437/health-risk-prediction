"""
Health Risk Classification Model
--------------------------------

This module trains classification models to predict high-risk health behavior
using activity, sleep, lifestyle, weather, time, user-history, lag, and trend features.

Run from project root:
    python -m src.models.health_risk_model
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import joblib


warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "models"
MODEL_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "models"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "outputs"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class HealthRiskModelBuilder:
    """
    Builds, trains, evaluates, and saves health-risk classification models.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

        self.data = None
        self.target_column = "health_risk_binary"

        self.feature_columns = []
        self.results = []
        self.trained_models = {}
        self.model_thresholds = {}

        self.best_model_name = None
        self.best_model = None
        self.best_threshold = 0.50

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.group_column_used = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_data_from_mysql(self) -> pd.DataFrame:
        """
        Load modeling data from MySQL.
        """

        try:
            import mysql.connector
            from src import config

            host = getattr(config, "MYSQL_HOST", getattr(config, "DB_HOST", "localhost"))
            user = getattr(config, "MYSQL_USER", getattr(config, "DB_USER", "root"))
            database = getattr(
                config,
                "MYSQL_DATABASE",
                getattr(config, "DB_NAME", "health_risk_db"),
            )
            port = getattr(config, "MYSQL_PORT", getattr(config, "DB_PORT", 3306))
            password = getattr(config, "MYSQL_PASSWORD", getattr(config, "DB_PASSWORD", ""))

            try:
                from src import config_private
                password = getattr(config_private, "MYSQL_PASSWORD", password)
            except Exception:
                pass

            connection = mysql.connector.connect(
                host=host,
                user=user,
                password=password,
                database=database,
                port=port,
            )

            joined_query = """
                SELECT *
                FROM hourly_behavior hb
                LEFT JOIN dates d
                    ON hb.date_id = d.date_id
                LEFT JOIN hours h
                    ON hb.hour_id = h.hour_id
                LEFT JOIN daily_health_context dh
                    ON hb.user_id = dh.user_id
                    AND hb.date_id = dh.date_id
                LEFT JOIN weather_context wc
                    ON hb.date_id = wc.date_id
                    AND hb.hour_id = wc.hour_id;
            """

            try:
                df = pd.read_sql(joined_query, connection)
                print("Loaded joined modeling data from MySQL.")
            except Exception as join_error:
                print("Joined query failed. Loading hourly_behavior only.")
                print(f"Join error: {join_error}")
                df = pd.read_sql("SELECT * FROM hourly_behavior;", connection)

            connection.close()

            df = df.loc[:, ~df.columns.duplicated()]
            return df

        except Exception as error:
            print("MySQL loading failed.")
            print(f"Error: {error}")
            raise

    def load_data_from_csv_fallback(self) -> pd.DataFrame:
        """
        Load processed CSV if MySQL is unavailable.
        """

        possible_files = [
            PROJECT_ROOT / "data" / "processed" / "health_risk_hourly_dataset.csv",
            PROJECT_ROOT / "data" / "processed" / "health_risk_modeling_dataset.csv",
            PROJECT_ROOT / "outputs" / "health_risk_hourly_dataset.csv",
            PROJECT_ROOT / "health_risk_hourly_dataset.csv",
            Path("/mnt/data/health_risk_hourly_dataset.csv"),
        ]

        for file_path in possible_files:
            if file_path.exists():
                print(f"Loaded fallback CSV: {file_path}")
                return pd.read_csv(file_path)

        raise FileNotFoundError(
            "No MySQL data loaded and no processed CSV file was found."
        )

    def load_data(self) -> pd.DataFrame:
        """
        Load data from MySQL first, then CSV fallback.
        """

        try:
            self.data = self.load_data_from_mysql()
        except Exception:
            print("Trying CSV fallback...")
            self.data = self.load_data_from_csv_fallback()

        print(f"\nDataset shape: {self.data.shape}")
        print(f"Total columns: {len(self.data.columns)}")

        return self.data

    # ------------------------------------------------------------------
    # Target creation
    # ------------------------------------------------------------------

    def create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary health-risk target.

        Target:
            0 = Not High Risk
            1 = High Risk
        """

        df = df.copy()

        possible_targets = [
            "health_risk_binary",
            "health_risk_level",
            "health_risk_label",
            "health_risk",
            "risk_label",
            "risk_category",
        ]

        existing_target = None

        for col in possible_targets:
            if col in df.columns:
                existing_target = col
                break

        if existing_target is not None:
            print(f"\nUsing target column: {existing_target}")

            if pd.api.types.is_numeric_dtype(df[existing_target]):
                unique_values = sorted(df[existing_target].dropna().unique())

                if set(unique_values).issubset({0, 1}):
                    df[self.target_column] = df[existing_target].astype(int)
                else:
                    median_value = df[existing_target].median()
                    df[self.target_column] = (
                        df[existing_target] > median_value
                    ).astype(int)

            else:
                target_text = df[existing_target].astype(str).str.lower()

                df[self.target_column] = np.where(
                    target_text.str.contains("high|risk|1|yes|true"),
                    1,
                    0,
                )

        elif "health_score" in df.columns:
            print("\nCreating binary target from health_score.")
            df[self.target_column] = (
                pd.to_numeric(df["health_score"], errors="coerce") < 60
            ).astype(int)

        else:
            raise ValueError(
                "No health-risk target found. Expected health_risk_binary, "
                "health_risk_level, health_risk, risk_label, or health_score."
            )

        df = df.dropna(subset=[self.target_column]).copy()
        df[self.target_column] = df[self.target_column].astype(int)

        print("\nTarget distribution:")
        print(df[self.target_column].value_counts())
        print(f"High-risk rate: {df[self.target_column].mean() * 100:.2f}%")

        return df

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def add_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create predictive features from activity, sleep, lifestyle, weather,
        time, user history, lag patterns, and daily trends.
        """

        df = df.copy()
        eps = 1e-6

        numeric_candidates = [
            "hour",
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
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
            "temperature_c",
            "humidity_percent",
            "pressure_hpa",
            "wind_speed_mps",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
        ]

        for col in numeric_candidates:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["__original_order"] = np.arange(len(df))

        # ------------------------------------------------------------
        # Date, user, and sorting keys
        # ------------------------------------------------------------

        if "ActivityHour" in df.columns:
            df["ActivityHour_dt"] = pd.to_datetime(df["ActivityHour"], errors="coerce")

        if "ActivityDate" in df.columns:
            df["ActivityDate_dt"] = pd.to_datetime(df["ActivityDate"], errors="coerce")

        user_col = None

        for col in ["Id", "user_id", "UserId", "id"]:
            if col in df.columns:
                user_col = col
                break

        date_col = None

        for col in ["ActivityDate", "activity_date", "date", "Date", "date_id"]:
            if col in df.columns:
                date_col = col
                break

        if user_col is not None:
            df["__user_key"] = df[user_col].astype(str)
        else:
            df["__user_key"] = "single_user"

        if date_col is not None:
            df["__date_key"] = df[date_col].astype(str)
        elif "ActivityHour_dt" in df.columns:
            df["__date_key"] = df["ActivityHour_dt"].dt.date.astype(str)
        else:
            df["__date_key"] = "single_date"

        df["__user_day_key"] = df["__user_key"] + "_" + df["__date_key"]

        if "ActivityHour_dt" in df.columns:
            df["__time_sort"] = df["ActivityHour_dt"]
        elif "ActivityDate_dt" in df.columns and "hour" in df.columns:
            df["__time_sort"] = (
                df["ActivityDate_dt"] + pd.to_timedelta(df["hour"], unit="h")
            )
        elif "hour" in df.columns:
            df["__time_sort"] = (
                pd.to_datetime(df["__date_key"], errors="coerce")
                + pd.to_timedelta(df["hour"], unit="h")
            )
        else:
            df["__time_sort"] = df["__original_order"]

        df = df.sort_values(
            ["__user_key", "__time_sort", "__original_order"]
        ).reset_index(drop=True)

        # ------------------------------------------------------------
        # Time pattern features
        # ------------------------------------------------------------

        if "hour" in df.columns:
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

            df["is_morning"] = df["hour"].between(6, 11).astype(int)
            df["is_afternoon"] = df["hour"].between(12, 17).astype(int)
            df["is_evening"] = df["hour"].between(18, 21).astype(int)
            df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

            df["expected_day_progress"] = ((df["hour"].fillna(0) + 1) / 24).clip(0, 1)
            df["remaining_day_hours"] = (23 - df["hour"].fillna(0)).clip(lower=0)

        if "day_of_week" in df.columns:
            day_map = {
                "Monday": 0,
                "Tuesday": 1,
                "Wednesday": 2,
                "Thursday": 3,
                "Friday": 4,
                "Saturday": 5,
                "Sunday": 6,
            }

            df["day_of_week_num"] = df["day_of_week"].map(day_map)

            if df["day_of_week_num"].isna().all():
                df["day_of_week_num"] = pd.to_numeric(
                    df["day_of_week"],
                    errors="coerce",
                )

            df["day_of_week_num"] = df["day_of_week_num"].fillna(0)

            df["day_sin"] = np.sin(2 * np.pi * df["day_of_week_num"] / 7)
            df["day_cos"] = np.cos(2 * np.pi * df["day_of_week_num"] / 7)

        # ------------------------------------------------------------
        # Hourly activity features
        # ------------------------------------------------------------

        if {"StepTotal", "Calories"}.issubset(df.columns):
            df["steps_per_calorie"] = df["StepTotal"] / (df["Calories"] + eps)
            df["calories_per_100_steps"] = df["Calories"] / (df["StepTotal"] + 100)

        if {"StepTotal", "TotalIntensity"}.issubset(df.columns):
            df["intensity_per_step"] = df["TotalIntensity"] / (df["StepTotal"] + eps)
            df["steps_intensity_product"] = df["StepTotal"] * df["TotalIntensity"]

        if {"Calories", "TotalIntensity"}.issubset(df.columns):
            df["calories_per_intensity"] = df["Calories"] / (df["TotalIntensity"] + 1)

        if {"rolling_6hr_steps", "StepTotal"}.issubset(df.columns):
            df["rolling_steps_vs_current"] = df["rolling_6hr_steps"] / (
                df["StepTotal"] + 1
            )

        if {"rolling_6hr_intensity", "TotalIntensity"}.issubset(df.columns):
            df["rolling_intensity_vs_current"] = df["rolling_6hr_intensity"] / (
                df["TotalIntensity"] + 1
            )

        if {"rolling_6hr_calories", "Calories"}.issubset(df.columns):
            df["rolling_calories_vs_current"] = df["rolling_6hr_calories"] / (
                df["Calories"] + 1
            )

        # ------------------------------------------------------------
        # Daily activity features
        # ------------------------------------------------------------

        if {"DailyTotalSteps", "DailyActiveMinutes"}.issubset(df.columns):
            df["steps_per_active_minute"] = df["DailyTotalSteps"] / (
                df["DailyActiveMinutes"] + eps
            )

        if {"DailyCalories", "DailyTotalSteps"}.issubset(df.columns):
            df["daily_calories_per_1000_steps"] = df["DailyCalories"] / (
                (df["DailyTotalSteps"] / 1000) + eps
            )

        if {"DailyActiveMinutes", "DailySedentaryMinutes"}.issubset(df.columns):
            df["active_to_sedentary_ratio"] = df["DailyActiveMinutes"] / (
                df["DailySedentaryMinutes"] + eps
            )

            df["sedentary_to_active_ratio"] = df["DailySedentaryMinutes"] / (
                df["DailyActiveMinutes"] + eps
            )

            df["active_minutes_share"] = df["DailyActiveMinutes"] / (
                df["DailyActiveMinutes"] + df["DailySedentaryMinutes"] + eps
            )

        if {
            "VeryActiveMinutes",
            "FairlyActiveMinutes",
            "LightlyActiveMinutes",
            "DailyActiveMinutes",
        }.issubset(df.columns):
            df["moderate_vigorous_minutes"] = (
                df["VeryActiveMinutes"] + df["FairlyActiveMinutes"]
            )

            df["mvpa_share"] = df["moderate_vigorous_minutes"] / (
                df["DailyActiveMinutes"] + eps
            )

            df["light_activity_share"] = df["LightlyActiveMinutes"] / (
                df["DailyActiveMinutes"] + eps
            )

        # ------------------------------------------------------------
        # Sleep features
        # ------------------------------------------------------------

        if "sleep_hours" in df.columns:
            df["sleep_deficit_7h"] = np.maximum(0, 7 - df["sleep_hours"])
            df["sleep_surplus_9h"] = np.maximum(0, df["sleep_hours"] - 9)
            df["optimal_sleep_flag"] = (
                (df["sleep_hours"] >= 7) & (df["sleep_hours"] <= 9)
            ).astype(int)
            df["short_sleep_flag"] = (df["sleep_hours"] < 6).astype(int)
            df["very_short_sleep_flag"] = (df["sleep_hours"] < 5).astype(int)

        if {"TotalMinutesAsleep", "TotalTimeInBed"}.issubset(df.columns):
            df["awake_minutes_in_bed"] = (
                df["TotalTimeInBed"] - df["TotalMinutesAsleep"]
            )

        # ------------------------------------------------------------
        # Lifestyle interaction features
        # ------------------------------------------------------------

        if {"stress_level", "sleep_hours"}.issubset(df.columns):
            if "sleep_deficit_7h" in df.columns:
                df["stress_sleep_interaction"] = (
                    df["stress_level"] * df["sleep_deficit_7h"]
                )
            else:
                df["stress_sleep_interaction"] = (
                    df["stress_level"] * (7 - df["sleep_hours"])
                )

            df["stress_adjusted_sleep"] = df["stress_level"] / (
                df["sleep_hours"] + eps
            )

        if {"stress_level", "screen_time_hours"}.issubset(df.columns):
            df["stress_screen_interaction"] = (
                df["stress_level"] * df["screen_time_hours"]
            )

        if {"screen_time_hours", "sleep_hours"}.issubset(df.columns):
            df["screen_sleep_ratio"] = df["screen_time_hours"] / (
                df["sleep_hours"] + eps
            )

        if {"sedentary_hours", "sleep_hours"}.issubset(df.columns):
            df["sedentary_sleep_ratio"] = df["sedentary_hours"] / (
                df["sleep_hours"] + eps
            )

        if {"stress_level", "DailySedentaryMinutes"}.issubset(df.columns):
            df["stress_sedentary_interaction"] = (
                df["stress_level"] * df["DailySedentaryMinutes"] / 60
            )

        if {"stress_level", "DailyActiveMinutes"}.issubset(df.columns):
            df["stress_activity_balance"] = df["stress_level"] / (
                df["DailyActiveMinutes"] + 1
            )

        if {"DailyActiveMinutes", "sleep_hours"}.issubset(df.columns):
            df["activity_sleep_balance"] = df["DailyActiveMinutes"] / (
                df["sleep_hours"] + eps
            )

        if {"DailySedentaryMinutes", "screen_time_hours"}.issubset(df.columns):
            df["screen_sedentary_interaction"] = (
                df["screen_time_hours"] * df["DailySedentaryMinutes"] / 60
            )

        # ------------------------------------------------------------
        # Weather features
        # ------------------------------------------------------------

        if {"temperature_c", "humidity_percent"}.issubset(df.columns):
            df["temp_humidity_interaction"] = (
                df["temperature_c"] * df["humidity_percent"]
            )

            df["humidity_discomfort"] = np.maximum(0, df["humidity_percent"] - 70)
            df["temperature_discomfort"] = np.maximum(0, df["temperature_c"] - 25)

        if {"wind_speed_mps", "temperature_c"}.issubset(df.columns):
            df["wind_temp_interaction"] = (
                df["wind_speed_mps"] * df["temperature_c"]
            )

        # ------------------------------------------------------------
        # Daily progress features
        # ------------------------------------------------------------

        if "StepTotal" in df.columns:
            df["cumulative_steps_today"] = df.groupby("__user_day_key")[
                "StepTotal"
            ].cumsum()

        if "Calories" in df.columns:
            df["cumulative_calories_today"] = df.groupby("__user_day_key")[
                "Calories"
            ].cumsum()

        if "TotalIntensity" in df.columns:
            df["cumulative_intensity_today"] = df.groupby("__user_day_key")[
                "TotalIntensity"
            ].cumsum()

        if {"cumulative_steps_today", "DailyTotalSteps"}.issubset(df.columns):
            df["steps_progress_share"] = df["cumulative_steps_today"] / (
                df["DailyTotalSteps"] + eps
            )

            if "expected_day_progress" in df.columns:
                df["steps_progress_gap"] = (
                    df["steps_progress_share"] - df["expected_day_progress"]
                )

        if {"cumulative_calories_today", "DailyCalories"}.issubset(df.columns):
            df["calories_progress_share"] = df["cumulative_calories_today"] / (
                df["DailyCalories"] + eps
            )

        if {"cumulative_intensity_today", "DailyActiveMinutes"}.issubset(df.columns):
            df["intensity_progress_ratio"] = df["cumulative_intensity_today"] / (
                df["DailyActiveMinutes"] + eps
            )

        # ------------------------------------------------------------
        # Sedentary streak features
        # ------------------------------------------------------------

        if "is_sedentary_hour" in df.columns:
            df["current_sedentary_flag"] = pd.to_numeric(
                df["is_sedentary_hour"],
                errors="coerce",
            ).fillna(0).astype(int)

        elif {"StepTotal", "TotalIntensity"}.issubset(df.columns):
            df["current_sedentary_flag"] = (
                (df["StepTotal"].fillna(0) <= 0)
                & (df["TotalIntensity"].fillna(0) <= 0)
            ).astype(int)

        if "current_sedentary_flag" in df.columns:

            def calculate_streak(flag_series):
                flag_series = flag_series.astype(int)
                blocks = (flag_series != flag_series.shift()).cumsum()
                streak = flag_series.groupby(blocks).cumcount() + 1
                return streak.where(flag_series == 1, 0)

            df["sedentary_streak_hours"] = df.groupby("__user_day_key")[
                "current_sedentary_flag"
            ].transform(calculate_streak)

        # ------------------------------------------------------------
        # User historical baseline features
        # ------------------------------------------------------------

        baseline_columns = [
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "stress_level",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
        ]

        baseline_columns = [col for col in baseline_columns if col in df.columns]

        for col in baseline_columns:
            hist_mean_col = f"{col}_user_hist_mean"
            hist_std_col = f"{col}_user_hist_std"
            diff_col = f"{col}_vs_user_hist_mean"
            ratio_col = f"{col}_ratio_user_hist_mean"
            z_col = f"{col}_user_hist_zscore"

            df[hist_mean_col] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).expanding(min_periods=3).mean()
            )

            df[hist_std_col] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).expanding(min_periods=3).std()
            )

            df[diff_col] = df[col] - df[hist_mean_col]
            df[ratio_col] = df[col] / (df[hist_mean_col] + eps)
            df[z_col] = df[diff_col] / (df[hist_std_col] + eps)

        # ------------------------------------------------------------
        # Hourly lag and rolling trend features
        # ------------------------------------------------------------

        lag_columns = [
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
            "stress_level",
            "screen_time_hours",
            "sedentary_hours",
            "sleep_hours",
        ]

        lag_columns = [col for col in lag_columns if col in df.columns]

        for col in lag_columns:
            df[f"{col}_lag_1hr"] = df.groupby("__user_key")[col].shift(1)
            df[f"{col}_lag_2hr"] = df.groupby("__user_key")[col].shift(2)
            df[f"{col}_lag_3hr"] = df.groupby("__user_key")[col].shift(3)

            df[f"{col}_change_1hr"] = df[col] - df[f"{col}_lag_1hr"]
            df[f"{col}_change_3hr"] = df[col] - df[f"{col}_lag_3hr"]

            df[f"{col}_rolling_3hr_mean"] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
            )

            df[f"{col}_rolling_3hr_std"] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).rolling(window=3, min_periods=2).std()
            )

            df[f"{col}_rolling_6hr_mean"] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).rolling(window=6, min_periods=1).mean()
            )

            df[f"{col}_rolling_6hr_std"] = df.groupby("__user_key")[col].transform(
                lambda s: s.shift(1).rolling(window=6, min_periods=2).std()
            )

            df[f"{col}_vs_rolling_3hr_mean"] = df[col] - df[f"{col}_rolling_3hr_mean"]
            df[f"{col}_vs_rolling_6hr_mean"] = df[col] - df[f"{col}_rolling_6hr_mean"]

        # ------------------------------------------------------------
        # User-day daily summary trend features
        # ------------------------------------------------------------

        daily_agg_map = {}

        daily_candidate_columns = [
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "stress_level",
        ]

        for col in daily_candidate_columns:
            if col in df.columns:
                daily_agg_map[col] = "first"

        if daily_agg_map:
            daily_df = (
                df.groupby(["__user_key", "__date_key"], as_index=False)
                .agg(daily_agg_map)
                .sort_values(["__user_key", "__date_key"])
            )

            for col in daily_agg_map.keys():
                daily_df[f"{col}_prev_day"] = daily_df.groupby("__user_key")[col].shift(1)
                daily_df[f"{col}_change_prev_day"] = (
                    daily_df[col] - daily_df[f"{col}_prev_day"]
                )

                daily_df[f"{col}_rolling_3day_mean"] = daily_df.groupby("__user_key")[
                    col
                ].transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())

                daily_df[f"{col}_vs_rolling_3day_mean"] = (
                    daily_df[col] - daily_df[f"{col}_rolling_3day_mean"]
                )

            daily_feature_cols = [
                col
                for col in daily_df.columns
                if col not in ["__user_key", "__date_key"]
                and (
                    col.endswith("_prev_day")
                    or col.endswith("_change_prev_day")
                    or col.endswith("_rolling_3day_mean")
                    or col.endswith("_vs_rolling_3day_mean")
                )
            ]

            df = df.merge(
                daily_df[["__user_key", "__date_key"] + daily_feature_cols],
                on=["__user_key", "__date_key"],
                how="left",
            )

        # ------------------------------------------------------------
        # Combined risk pattern features
        # ------------------------------------------------------------

        if {"sleep_deficit_7h", "stress_level", "screen_time_hours"}.issubset(df.columns):
            df["sleep_stress_screen_index"] = (
                df["sleep_deficit_7h"]
                + df["stress_level"]
                + df["screen_time_hours"]
            )

        if {"sedentary_hours", "stress_level", "sleep_deficit_7h"}.issubset(df.columns):
            df["sedentary_stress_sleep_index"] = (
                df["sedentary_hours"]
                + df["stress_level"]
                + df["sleep_deficit_7h"]
            )

        if {"DailyActiveMinutes", "sleep_hours", "stress_level"}.issubset(df.columns):
            df["wellness_balance_index"] = (
                df["DailyActiveMinutes"] / 60
                + df["sleep_hours"]
                - df["stress_level"]
            )

        if {"DailySedentaryMinutes", "DailyActiveMinutes", "stress_level"}.issubset(df.columns):
            df["activity_risk_balance"] = (
                df["DailySedentaryMinutes"] / 60
                + df["stress_level"]
                - df["DailyActiveMinutes"] / 60
            )

        # ------------------------------------------------------------
        # Log transformed features
        # ------------------------------------------------------------

        log_columns = [
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "screen_time_hours",
            "sedentary_hours",
            "cumulative_steps_today",
            "cumulative_calories_today",
            "cumulative_intensity_today",
            "sedentary_streak_hours",
        ]

        for col in log_columns:
            if col in df.columns:
                df[f"log1p_{col}"] = np.log1p(np.maximum(df[col], 0))

        # ------------------------------------------------------------
        # Clean temporary columns and restore original order
        # ------------------------------------------------------------

        df = df.replace([np.inf, -np.inf], np.nan)

        df = df.sort_values("__original_order").reset_index(drop=True)

        temp_columns = [
            "__original_order",
            "__user_key",
            "__date_key",
            "__user_day_key",
            "__time_sort",
        ]

        df = df.drop(columns=[col for col in temp_columns if col in df.columns])

        print("\nFeature engineering completed.")
        print(f"Dataset shape after feature engineering: {df.shape}")

        return df

    # ------------------------------------------------------------------
    # Feature selection
    # ------------------------------------------------------------------

    def get_excluded_columns(self) -> list[str]:
        """
        Columns excluded from model predictors.
        """

        return [
            "health_score",
            "health_risk",
            "health_risk_level",
            "health_risk_label",
            "health_risk_binary",
            "future_health_risk_binary",
            "current_health_risk_binary",
            "risk_label",
            "risk_category",
            "risk_level",
            "risk_score",
            "risk_flag",
            "hourly_behavior_risk",
            "behavior_risk_score",
            "daily_behavior_risk",
            "weather_risk_score",
            "headache",
            "fatigue",
            "mild_illness",
            "mild_sickness",
            "illness",
            "symptom_count",
            "health_outcome",
            "ActivityHour_dt",
            "ActivityDate_dt",
        ]

    def get_identifier_columns(self) -> list[str]:
        """
        Identifier and timestamp columns excluded from model predictors.
        """

        return [
            "id",
            "Id",
            "ID",
            "user_id",
            "UserId",
            "date_id",
            "hour_id",
            "ActivityHour",
            "ActivityDate",
            "activity_date",
            "date",
            "Date",
            "created_at",
            "updated_at",
        ]

    def is_excluded_by_name(self, column_name: str) -> bool:
        """
        Exclude target, outcome, and score-like columns by name.
        """

        lower_col = column_name.lower()

        excluded_keywords = [
            "health_score",
            "health_risk",
            "risk_label",
            "risk_category",
            "risk_level",
            "behavior_risk",
            "symptom",
            "headache",
            "fatigue",
            "illness",
            "outcome",
            "diagnosis",
        ]

        return any(keyword in lower_col for keyword in excluded_keywords)

    def get_safe_feature_candidates(self) -> list[str]:
        """
        Candidate predictors used by the classification models.
        """

        base_features = [
            "hour",
            "day_of_week",
            "day_of_week_num",
            "is_weekend",
            "time_period",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "is_morning",
            "is_afternoon",
            "is_evening",
            "is_night",
            "expected_day_progress",
            "remaining_day_hours",

            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "is_active_hour",
            "is_sedentary_hour",
            "is_high_intensity_hour",
            "calories_per_step",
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

            "temperature_c",
            "humidity_percent",
            "pressure_hpa",
            "wind_speed_mps",
            "weather_condition",
            "heat_risk_flag",
            "humidity_risk_flag",
            "wind_risk_flag",
            "rain_flag",

            "steps_per_calorie",
            "calories_per_100_steps",
            "intensity_per_step",
            "steps_intensity_product",
            "calories_per_intensity",
            "rolling_steps_vs_current",
            "rolling_intensity_vs_current",
            "rolling_calories_vs_current",
            "steps_per_active_minute",
            "daily_calories_per_1000_steps",
            "active_to_sedentary_ratio",
            "sedentary_to_active_ratio",
            "active_minutes_share",
            "moderate_vigorous_minutes",
            "mvpa_share",
            "light_activity_share",

            "sleep_deficit_7h",
            "sleep_surplus_9h",
            "optimal_sleep_flag",
            "short_sleep_flag",
            "very_short_sleep_flag",
            "awake_minutes_in_bed",

            "stress_sleep_interaction",
            "stress_adjusted_sleep",
            "stress_screen_interaction",
            "screen_sleep_ratio",
            "sedentary_sleep_ratio",
            "stress_sedentary_interaction",
            "stress_activity_balance",
            "activity_sleep_balance",
            "screen_sedentary_interaction",

            "temp_humidity_interaction",
            "humidity_discomfort",
            "temperature_discomfort",
            "wind_temp_interaction",

            "cumulative_steps_today",
            "cumulative_calories_today",
            "cumulative_intensity_today",
            "steps_progress_share",
            "steps_progress_gap",
            "calories_progress_share",
            "intensity_progress_ratio",
            "current_sedentary_flag",
            "sedentary_streak_hours",

            "sleep_stress_screen_index",
            "sedentary_stress_sleep_index",
            "wellness_balance_index",
            "activity_risk_balance",
        ]

        baseline_source_columns = [
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "stress_level",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
        ]

        baseline_features = []

        for col in baseline_source_columns:
            baseline_features.extend(
                [
                    f"{col}_user_hist_mean",
                    f"{col}_user_hist_std",
                    f"{col}_vs_user_hist_mean",
                    f"{col}_ratio_user_hist_mean",
                    f"{col}_user_hist_zscore",
                ]
            )

        lag_source_columns = [
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
            "stress_level",
            "screen_time_hours",
            "sedentary_hours",
            "sleep_hours",
        ]

        lag_features = []

        for col in lag_source_columns:
            lag_features.extend(
                [
                    f"{col}_lag_1hr",
                    f"{col}_lag_2hr",
                    f"{col}_lag_3hr",
                    f"{col}_change_1hr",
                    f"{col}_change_3hr",
                    f"{col}_rolling_3hr_mean",
                    f"{col}_rolling_3hr_std",
                    f"{col}_rolling_6hr_mean",
                    f"{col}_rolling_6hr_std",
                    f"{col}_vs_rolling_3hr_mean",
                    f"{col}_vs_rolling_6hr_mean",
                ]
            )

        daily_source_columns = [
            "DailyTotalSteps",
            "DailyCalories",
            "DailySedentaryMinutes",
            "DailyActiveMinutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "stress_level",
        ]

        daily_trend_features = []

        for col in daily_source_columns:
            daily_trend_features.extend(
                [
                    f"{col}_prev_day",
                    f"{col}_change_prev_day",
                    f"{col}_rolling_3day_mean",
                    f"{col}_vs_rolling_3day_mean",
                ]
            )

        log_features = [
            "log1p_StepTotal",
            "log1p_Calories",
            "log1p_TotalIntensity",
            "log1p_rolling_6hr_steps",
            "log1p_rolling_6hr_calories",
            "log1p_rolling_6hr_intensity",
            "log1p_DailyTotalSteps",
            "log1p_DailyCalories",
            "log1p_DailySedentaryMinutes",
            "log1p_DailyActiveMinutes",
            "log1p_screen_time_hours",
            "log1p_sedentary_hours",
            "log1p_cumulative_steps_today",
            "log1p_cumulative_calories_today",
            "log1p_cumulative_intensity_today",
            "log1p_sedentary_streak_hours",
        ]

        return (
            base_features
            + baseline_features
            + lag_features
            + daily_trend_features
            + log_features
        )

    def select_features(self, df: pd.DataFrame) -> list[str]:
        """
        Select model predictors.
        """

        excluded_columns = set(self.get_excluded_columns())
        identifier_columns = set(self.get_identifier_columns())
        candidates = self.get_safe_feature_candidates()

        selected_features = []

        for col in candidates:
            if col not in df.columns:
                continue

            if col in excluded_columns:
                continue

            if col in identifier_columns:
                continue

            if col == self.target_column:
                continue

            if self.is_excluded_by_name(col):
                continue

            if pd.api.types.is_numeric_dtype(df[col]) or df[col].dtype == "object":
                selected_features.append(col)

        if len(selected_features) < 10:
            print("\nAdding extra valid predictors from available columns.")

            blocked = excluded_columns.union(identifier_columns).union({self.target_column})

            for col in df.columns:
                if col in blocked:
                    continue

                if col in selected_features:
                    continue

                if self.is_excluded_by_name(col):
                    continue

                if col.startswith("__"):
                    continue

                if pd.api.types.is_numeric_dtype(df[col]) or df[col].dtype == "object":
                    selected_features.append(col)

        if not selected_features:
            raise ValueError("No valid model predictors found.")

        self.feature_columns = selected_features

        removed_columns = [
            col for col in df.columns
            if col in excluded_columns or self.is_excluded_by_name(col)
        ]

        pd.DataFrame({"excluded_column": removed_columns}).to_csv(
            REPORT_DIR / "excluded_model_columns.csv",
            index=False,
        )

        pd.DataFrame({"selected_feature": selected_features}).to_csv(
            REPORT_DIR / "selected_model_features.csv",
            index=False,
        )

        print("\nExcluded columns:")
        print(removed_columns)

        print("\nSelected model features:")
        for col in selected_features:
            print(f"- {col}")

        print(f"\nTotal selected features: {len(selected_features)}")

        return selected_features

    # ------------------------------------------------------------------
    # Train/test split
    # ------------------------------------------------------------------

    def find_group_column(self, df: pd.DataFrame) -> pd.Series | None:
        """
        Create group labels for splitting related rows together.
        """

        user_candidates = ["Id", "user_id", "UserId", "id"]
        date_candidates = ["ActivityDate", "activity_date", "date", "Date", "date_id"]

        user_col = None
        date_col = None

        for col in user_candidates:
            if col in df.columns and df[col].nunique() > 1:
                user_col = col
                break

        for col in date_candidates:
            if col in df.columns and df[col].nunique() > 1:
                date_col = col
                break

        if user_col is not None and date_col is not None:
            self.group_column_used = f"{user_col}_{date_col}"
            return df[user_col].astype(str) + "_" + df[date_col].astype(str)

        if user_col is not None:
            self.group_column_used = user_col
            return df[user_col].astype(str)

        if date_col is not None:
            self.group_column_used = date_col
            return df[date_col].astype(str)

        self.group_column_used = None
        return None

    def prepare_data(self, df: pd.DataFrame | None = None):
        """
        Prepare target, features, and train/test data.
        """

        if df is None:
            if self.data is None:
                df = self.load_data()
            else:
                df = self.data

        df = self.create_target(df)
        df = self.add_feature_engineering(df)

        feature_columns = self.select_features(df)

        X = df[feature_columns].copy()
        y = df[self.target_column].copy()

        groups = self.find_group_column(df)

        if groups is not None and groups.nunique() >= 4:
            print(f"\nUsing group-based split by: {self.group_column_used}")

            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.25,
                random_state=self.random_state,
            )

            train_idx, test_idx = next(splitter.split(X, y, groups))

            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_train = y.iloc[train_idx].copy()
            y_test = y.iloc[test_idx].copy()

            if y_train.nunique() < 2 or y_test.nunique() < 2:
                print("Group split created one-class set. Using stratified row split.")
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.25,
                    random_state=self.random_state,
                    stratify=y,
                )

        else:
            print("\nNo valid group column found. Using stratified row split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.25,
                random_state=self.random_state,
                stratify=y,
            )

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        print("\nTrain/Test Split:")
        print(f"Training records: {len(X_train):,}")
        print(f"Test records    : {len(X_test):,}")

        print("\nTraining target distribution:")
        print(y_train.value_counts())

        print("\nTest target distribution:")
        print(y_test.value_counts())

        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------------------
    # Preprocessing and models
    # ------------------------------------------------------------------

    def create_one_hot_encoder(self):
        """
        Create OneHotEncoder compatible with different sklearn versions.
        """

        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Build preprocessing pipeline.
        """

        numeric_features = [
            col for col in X.columns
            if pd.api.types.is_numeric_dtype(X[col])
        ]

        categorical_features = [
            col for col in X.columns
            if col not in numeric_features
        ]

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", self.create_one_hot_encoder()),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numeric_features),
                ("cat", categorical_pipeline, categorical_features),
            ],
            remainder="drop",
        )

        return preprocessor

    def build_models(self, preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
        """
        Build classification models.
        """

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=3000,
                C=1.0,
                class_weight="balanced",
                random_state=self.random_state,
            ),

            "Decision Tree": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=20,
                min_samples_split=40,
                class_weight="balanced",
                random_state=self.random_state,
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=350,
                max_depth=12,
                min_samples_leaf=8,
                min_samples_split=20,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=1,
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=220,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=15,
                subsample=0.85,
                random_state=self.random_state,
            ),

            "AdaBoost": AdaBoostClassifier(
                n_estimators=200,
                learning_rate=0.05,
                random_state=self.random_state,
            ),
        }

        pipelines = {}

        for model_name, model in models.items():
            pipelines[model_name] = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

        return pipelines

    # ------------------------------------------------------------------
    # Threshold and evaluation
    # ------------------------------------------------------------------

    def get_prediction_probability(self, model: Pipeline, X: pd.DataFrame) -> np.ndarray:
        """
        Get predicted probability for the high-risk class.
        """

        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]

        return model.predict(X)

    def predict_with_threshold(
        self,
        model: Pipeline,
        X: pd.DataFrame,
        threshold: float,
    ) -> np.ndarray:
        """
        Convert probabilities into class labels using a threshold.
        """

        y_prob = self.get_prediction_probability(model, X)
        return (y_prob >= threshold).astype(int)

    def threshold_score(
        self,
        accuracy: float,
        f1: float,
        recall: float,
        roc_auc: float,
    ) -> float:
        """
        Score used to select a prediction threshold.
        """

        return (
            0.45 * accuracy
            + 0.35 * f1
            + 0.10 * recall
            + 0.10 * roc_auc
        )

    def find_best_threshold(
        self,
        model: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> tuple[float, pd.DataFrame]:
        """
        Select the best probability threshold using validation data.
        """

        y_prob = self.get_prediction_probability(model, X_val)

        threshold_results = []

        for threshold in np.arange(0.10, 0.91, 0.01):
            y_pred = (y_prob >= threshold).astype(int)

            try:
                roc_auc = roc_auc_score(y_val, y_prob)
            except Exception:
                roc_auc = np.nan

            accuracy = accuracy_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred, zero_division=0)
            recall = recall_score(y_val, y_pred, zero_division=0)
            f1 = f1_score(y_val, y_pred, zero_division=0)

            score = self.threshold_score(
                accuracy=accuracy,
                f1=f1,
                recall=recall,
                roc_auc=0 if np.isnan(roc_auc) else roc_auc,
            )

            threshold_results.append(
                {
                    "threshold": threshold,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1,
                    "roc_auc": roc_auc,
                    "threshold_score": score,
                }
            )

        threshold_df = pd.DataFrame(threshold_results)
        best_row = threshold_df.loc[threshold_df["threshold_score"].idxmax()]

        return float(best_row["threshold"]), threshold_df

    def evaluate_model(
        self,
        model_name: str,
        model: Pipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float,
    ) -> dict:
        """
        Evaluate one model.
        """

        y_prob = self.get_prediction_probability(model, X_test)
        y_pred = (y_prob >= threshold).astype(int)

        try:
            roc_auc = roc_auc_score(y_test, y_prob)
        except Exception:
            roc_auc = np.nan

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        model_selection_score = (
            0.40 * accuracy
            + 0.30 * f1
            + 0.15 * recall
            + 0.15 * (0 if np.isnan(roc_auc) else roc_auc)
        )

        return {
            "model_name": model_name,
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "model_selection_score": model_selection_score,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_and_evaluate_models(self):
        """
        Train and evaluate all selected models.
        """

        if self.X_train is None:
            self.prepare_data()

        preprocessor = self.build_preprocessor(self.X_train)
        pipelines = self.build_models(preprocessor)

        self.results = []
        self.trained_models = {}
        self.model_thresholds = {}

        for model_name, pipeline in pipelines.items():
            print(f"\nTraining model: {model_name}")

            X_fit, X_val, y_fit, y_val = train_test_split(
                self.X_train,
                self.y_train,
                test_size=0.20,
                random_state=self.random_state,
                stratify=self.y_train,
            )

            pipeline.fit(X_fit, y_fit)

            threshold, threshold_df = self.find_best_threshold(
                model=pipeline,
                X_val=X_val,
                y_val=y_val,
            )

            threshold_file = (
                REPORT_DIR
                / f"threshold_tuning_{model_name.lower().replace(' ', '_')}.csv"
            )
            threshold_df.to_csv(threshold_file, index=False)

            final_model = clone(pipeline)
            final_model.fit(self.X_train, self.y_train)

            result = self.evaluate_model(
                model_name=model_name,
                model=final_model,
                X_test=self.X_test,
                y_test=self.y_test,
                threshold=threshold,
            )

            self.results.append(result)
            self.trained_models[model_name] = final_model
            self.model_thresholds[model_name] = threshold

            y_pred = self.predict_with_threshold(final_model, self.X_test, threshold)

            report = classification_report(
                self.y_test,
                y_pred,
                target_names=["Not High Risk", "High Risk"],
                output_dict=True,
                zero_division=0,
            )

            report_df = pd.DataFrame(report).transpose()
            report_file = (
                REPORT_DIR
                / f"classification_report_{model_name.lower().replace(' ', '_')}.csv"
            )
            report_df.to_csv(report_file)

            print(
                f"{model_name} | "
                f"Threshold: {threshold:.2f} | "
                f"Accuracy: {result['accuracy']:.4f} | "
                f"Precision: {result['precision']:.4f} | "
                f"Recall: {result['recall']:.4f} | "
                f"F1: {result['f1_score']:.4f} | "
                f"ROC-AUC: {result['roc_auc']:.4f}"
            )

        results_df = pd.DataFrame(self.results)
        results_df = results_df.sort_values("model_selection_score", ascending=False)

        results_file = REPORT_DIR / "health_risk_model_comparison.csv"
        results_df.to_csv(results_file, index=False)

        self.best_model_name = results_df.iloc[0]["model_name"]
        self.best_model = self.trained_models[self.best_model_name]
        self.best_threshold = self.model_thresholds[self.best_model_name]

        print("\nBest Model Selected:")
        print(f"{self.best_model_name}")
        print(f"Best threshold: {self.best_threshold:.2f}")
        print(results_df.head(1).to_string(index=False))

        return results_df

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_model_comparison(self, results_df: pd.DataFrame) -> None:
        """
        Plot model comparison.
        """

        metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        x = np.arange(len(results_df))
        width = 0.15

        plt.figure(figsize=(13, 6))

        for i, metric in enumerate(metrics):
            plt.bar(
                x + i * width,
                results_df[metric] * 100,
                width,
                label=metric.replace("_", " ").title(),
            )

        plt.title(
            "Health Risk Model Performance",
            fontsize=16,
            fontweight="bold",
        )
        plt.ylabel("Score (%)", fontsize=12)
        plt.xticks(
            x + width * 2,
            results_df["model_name"],
            rotation=25,
            ha="right",
        )
        plt.ylim(0, 105)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_model_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def plot_confusion_matrix(
        self,
        model: Pipeline,
        model_name: str,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float,
    ) -> None:
        """
        Plot confusion matrix.
        """

        y_pred = self.predict_with_threshold(model, X_test, threshold)

        matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

        total = matrix.sum()
        correct_predictions = matrix[0, 0] + matrix[1, 1]
        wrong_predictions = matrix[0, 1] + matrix[1, 0]
        accuracy = correct_predictions / total
        percentages = matrix / total * 100

        labels = ["Not High Risk", "High Risk"]

        fig, ax = plt.subplots(figsize=(8, 6.5))
        image = ax.imshow(matrix, cmap="viridis")

        ax.set_title(
            f"Confusion Matrix - {model_name}\n"
            f"Accuracy: {accuracy * 100:.2f}% | Errors: {wrong_predictions:,} / {total:,}",
            fontsize=16,
            fontweight="bold",
            pad=18,
        )

        ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold", labelpad=10)
        ax.set_ylabel("Actual Label", fontsize=13, fontweight="bold", labelpad=10)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
        ax.set_yticklabels(labels, fontsize=12, fontweight="bold")

        threshold_value = matrix.max() / 2

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                cell_value = matrix[row, col]
                cell_percent = percentages[row, col]

                text_color = "black" if cell_value > threshold_value else "white"

                ax.text(
                    col,
                    row,
                    f"{cell_value:,}\n({cell_percent:.2f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=15,
                    fontweight="bold",
                )

        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=11)

        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_confusion_matrix_best_model.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            MODEL_FIGURE_DIR / "poster_confusion_matrix_best_model.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print("\nConfusion Matrix Summary")
        print("-" * 50)
        print(f"Model               : {model_name}")
        print(f"Threshold           : {threshold:.2f}")
        print(f"Total test records  : {total:,}")
        print(f"Correct predictions : {correct_predictions:,}")
        print(f"Wrong predictions   : {wrong_predictions:,}")
        print(f"Accuracy            : {accuracy * 100:.2f}%")
        print("-" * 50)

    def get_feature_names(self, model: Pipeline) -> list[str]:
        """
        Get transformed feature names.
        """

        preprocessor = model.named_steps["preprocessor"]

        try:
            feature_names = preprocessor.get_feature_names_out()
            return [
                name.replace("num__", "").replace("cat__", "")
                for name in feature_names
            ]
        except Exception:
            return self.feature_columns

    def plot_feature_importance(self, model: Pipeline, model_name: str) -> None:
        """
        Plot feature importance.
        """

        estimator = model.named_steps["model"]
        feature_names = self.get_feature_names(model)

        if hasattr(estimator, "feature_importances_"):
            importance_values = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            importance_values = np.abs(estimator.coef_[0])
        else:
            print(f"Feature importance not available for {model_name}.")
            return

        length = min(len(feature_names), len(importance_values))

        importance_df = pd.DataFrame(
            {
                "feature": feature_names[:length],
                "importance": importance_values[:length],
            }
        )

        importance_df = importance_df.sort_values("importance", ascending=False)

        importance_file = REPORT_DIR / "health_risk_feature_importance.csv"
        importance_df.to_csv(importance_file, index=False)

        top_features = importance_df.head(15).sort_values("importance", ascending=True)

        plt.figure(figsize=(10, 8))
        bars = plt.barh(top_features["feature"], top_features["importance"])

        plt.title(
            f"Top Health Risk Predictors - {model_name}",
            fontsize=15,
            fontweight="bold",
        )
        plt.xlabel("Feature Importance", fontsize=12)
        plt.ylabel("Feature", fontsize=12)
        plt.grid(axis="x", alpha=0.3)

        for bar in bars:
            width = bar.get_width()
            plt.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.3f}",
                va="center",
                fontsize=9,
            )

        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_feature_importance.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            MODEL_FIGURE_DIR / "poster_feature_importance.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def plot_roc_curves(self) -> None:
        """
        Plot ROC curves.
        """

        plt.figure(figsize=(8, 6))

        for model_name, model in self.trained_models.items():
            y_prob = self.get_prediction_probability(model, self.X_test)

            try:
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                auc_value = roc_auc_score(self.y_test, y_prob)

                plt.plot(
                    fpr,
                    tpr,
                    linewidth=2,
                    label=f"{model_name} (AUC={auc_value:.3f})",
                )

            except Exception:
                continue

        plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        plt.title("ROC Curve Comparison", fontsize=16, fontweight="bold")
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_roc_curve_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    def save_predictions(self, model: Pipeline, model_name: str, threshold: float) -> None:
        """
        Save prediction output.
        """

        y_prob = self.get_prediction_probability(model, self.X_test)
        y_pred = (y_prob >= threshold).astype(int)

        prediction_df = self.X_test.copy()
        prediction_df["actual_health_risk"] = self.y_test.values
        prediction_df["predicted_health_risk"] = y_pred
        prediction_df["predicted_probability"] = y_prob
        prediction_df["threshold_used"] = threshold
        prediction_df["model_name"] = model_name
        prediction_df["target_type"] = "current_health_risk"

        prediction_file = REPORT_DIR / "health_risk_predictions.csv"
        prediction_df.to_csv(prediction_file, index=False)

        print(f"Saved predictions: {prediction_file}")

    def save_best_model(self) -> None:
        """
        Save best trained model with threshold.
        """

        if self.best_model is None:
            return

        model_file = MODEL_OUTPUT_DIR / "best_health_risk_model.joblib"

        joblib.dump(
            {
                "model": self.best_model,
                "threshold": self.best_threshold,
                "model_name": self.best_model_name,
                "feature_columns": self.feature_columns,
                "target_type": "current_health_risk",
            },
            model_file,
        )

        print(f"Saved best model: {model_file}")

    def create_summary_report(self, results_df: pd.DataFrame) -> None:
        """
        Create markdown model summary.
        """

        best = results_df.iloc[0]

        text = f"""
# Health Risk Model Summary

## Modeling Objective

The model predicts **current high-risk health behavior** using activity,
sleep, lifestyle, weather, time, user-history, lag, and trend-based predictors.

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost

## Feature Groups

The model uses the following types of predictors:

- Hourly activity features
- Daily activity features
- Sleep features
- Sedentary behavior features
- Stress and screen-time features
- Weather context features
- Time-based features
- User baseline features
- Hourly lag features
- Daily trend features
- Interaction and ratio-based features

## Best Model

Best model: **{best["model_name"]}**

| Metric | Score |
|---|---:|
| Threshold | {best["threshold"]:.2f} |
| Accuracy | {best["accuracy"] * 100:.2f}% |
| Precision | {best["precision"] * 100:.2f}% |
| Recall | {best["recall"] * 100:.2f}% |
| F1-Score | {best["f1_score"] * 100:.2f}% |
| ROC-AUC | {best["roc_auc"] * 100:.2f}% |

## Interpretation

The results show that behavioral and lifestyle features can be used to classify
high-risk health patterns. The strongest predictors can be reviewed from the
feature importance output.
"""

        summary_file = REPORT_DIR / "health_risk_model_summary.md"
        summary_file.write_text(text, encoding="utf-8")

        print(f"Saved summary report: {summary_file}")

    def print_final_summary(self, results_df: pd.DataFrame) -> None:
        """
        Print final terminal summary.
        """

        best = results_df.iloc[0]

        print("\n" + "=" * 80)
        print("HEALTH RISK MODEL FINAL SUMMARY")
        print("=" * 80)

        print("\nModel Comparison:")
        print(
            results_df[
                [
                    "model_name",
                    "threshold",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "roc_auc",
                ]
            ].to_string(index=False)
        )

        print("\nBest Model:")
        print(f"Model     : {best['model_name']}")
        print(f"Threshold : {best['threshold']:.2f}")
        print(f"Accuracy  : {best['accuracy'] * 100:.2f}%")
        print(f"Precision : {best['precision'] * 100:.2f}%")
        print(f"Recall    : {best['recall'] * 100:.2f}%")
        print(f"F1-Score  : {best['f1_score'] * 100:.2f}%")
        print(f"ROC-AUC   : {best['roc_auc'] * 100:.2f}%")

        print("=" * 80 + "\n")

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self):
        """
        Run the full modeling workflow.
        """

        print("\nStarting Health Risk Classification Model...\n")

        self.load_data()
        self.prepare_data()

        results_df = self.train_and_evaluate_models()

        self.plot_model_comparison(results_df)

        self.plot_confusion_matrix(
            model=self.best_model,
            model_name=self.best_model_name,
            X_test=self.X_test,
            y_test=self.y_test,
            threshold=self.best_threshold,
        )

        self.plot_feature_importance(
            model=self.best_model,
            model_name=self.best_model_name,
        )

        self.plot_roc_curves()

        self.save_predictions(
            model=self.best_model,
            model_name=self.best_model_name,
            threshold=self.best_threshold,
        )

        self.save_best_model()
        self.create_summary_report(results_df)
        self.print_final_summary(results_df)

        print("Health risk modeling completed successfully.")


if __name__ == "__main__":
    model_builder = HealthRiskModelBuilder()
    model_builder.run()