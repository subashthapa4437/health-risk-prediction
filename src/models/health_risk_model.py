"""
Final Health Risk Classification Model
--------------------------------------

This module trains and compares machine learning models for predicting
binary health risk from digital lifestyle behavior.

Final version changes:
- Uses corrected SQL join based on date_key and hour_key.
- Avoids old join error caused by hb.date_id.
- Uses joined SQL data as the main data source.
- Falls back to CSV only if SQL loading fails.
- Removes leakage columns from model features.
- Keeps safe feature engineering:
    * activity ratios
    * sleep ratios
    * sedentary/activity balance
    * stress interactions
    * weather interactions
    * rolling / lag activity features
    * time-based features
- Selects threshold using validation data, not test data.
- Saves model comparison, predictions, feature importance, and figures.

Run from project root:
    python -m src.models.health_risk_model
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import re
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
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

from src.config import ROOT_DIR
from src.database.mysql_connection import get_database_connection


warnings.filterwarnings("ignore")


# ============================================================
# PATH SETTINGS
# ============================================================

PROJECT_ROOT = Path(ROOT_DIR)

REPORT_DIR = PROJECT_ROOT / "reports" / "models"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "models"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "outputs"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


CSV_FALLBACK_PATHS = [
    PROJECT_ROOT / "data" / "processed" / "health_risk_hourly_dataset.csv",
    PROJECT_ROOT / "reports" / "health_risk_hourly_dataset.csv",
    PROJECT_ROOT / "health_risk_hourly_dataset.csv",
]


# ============================================================
# MAIN MODEL BUILDER
# ============================================================

class HealthRiskModelBuilder:
    """
    Final health-risk model builder.

    This class is also used by health_risk_tuning.py, so the method names are
    kept compatible:
        - load_data()
        - create_target()
        - add_feature_engineering()
        - select_features()
        - find_group_column()
        - prepare_data()
        - build_preprocessor()
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

        self.df: pd.DataFrame | None = None

        self.target_column = "health_risk_binary"

        self.feature_columns: list[str] = []
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []

        self.group_column_used: str | None = None

        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

        self.models: dict[str, Pipeline] = {}
        self.model_results: list[dict[str, Any]] = []
        self.trained_models: dict[str, Pipeline] = {}

        self.best_model_name: str | None = None
        self.best_model: Pipeline | None = None
        self.best_threshold: float = 0.50
        self.best_result: dict[str, Any] | None = None

    # ========================================================
    # COLUMN CLEANING
    # ========================================================

    def to_snake_case(self, value: str) -> str:
        """
        Convert column names to clean snake_case.
        """

        value = str(value).strip()
        value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
        value = re.sub(r"[^A-Za-z0-9]+", "_", value)
        value = value.strip("_").lower()
        return value

    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize column names and remove duplicated columns.
        """

        df = df.copy()
        df.columns = [self.to_snake_case(col) for col in df.columns]

        # Remove exact duplicate column names caused by SELECT *
        df = df.loc[:, ~df.columns.duplicated()].copy()

        rename_map = {
            "id": "user_id",
            "user": "user_id",
            "activitydate": "activity_date",
            "activity_hour_": "activity_hour",
            "activityhour": "activity_hour",
            "date": "activity_date",
            "hour": "hour_of_day",
            "hour_key_": "hour_key",
            "date_key_": "date_key",
        }

        valid_rename_map = {
            old: new
            for old, new in rename_map.items()
            if old in df.columns and new not in df.columns
        }

        df = df.rename(columns=valid_rename_map)

        return df

    # ========================================================
    # DATA LOADING
    # ========================================================

    def get_joined_sql_query(self) -> str:
        """
        Corrected SQL query.

        Important:
        - hourly_behavior uses date_key and hour_key.
        - weather_context does not have hour_key, so it is joined by date_key only.
        """

        query = """
        SELECT *
        FROM hourly_behavior hb
        LEFT JOIN dates d
            ON hb.date_key = d.date_key
        LEFT JOIN hours h
            ON hb.hour_key = h.hour_key
        LEFT JOIN daily_health_context dh
            ON hb.user_id = dh.user_id
            AND hb.date_key = dh.date_key
        LEFT JOIN weather_context wc
            ON hb.date_key = wc.date_key;
        """

        return query

    def load_data_from_sql(self) -> pd.DataFrame:
        """
        Load joined dataset from MySQL using corrected query.
        """

        print("\nLoading joined SQL data...")

        connection = get_database_connection()

        try:
            query = self.get_joined_sql_query()
            df = pd.read_sql_query(query, connection)
            print("Joined SQL data loaded successfully.")
            print(f"SQL records loaded: {len(df):,}")
            return df

        finally:
            if connection.is_connected():
                connection.close()

    def load_data_from_csv(self) -> pd.DataFrame:
        """
        Load dataset from CSV fallback paths.
        """

        for path in CSV_FALLBACK_PATHS:
            if path.exists():
                print(f"\nLoading fallback CSV data: {path}")
                df = pd.read_csv(path)
                print(f"CSV records loaded: {len(df):,}")
                return df

        raise FileNotFoundError(
            "Could not load data from SQL or CSV. Expected CSV in:\n"
            + "\n".join(str(path) for path in CSV_FALLBACK_PATHS)
        )

    def load_data(self) -> pd.DataFrame:
        """
        Load final modeling data.

        Main source:
            MySQL joined query

        Fallback:
            health_risk_hourly_dataset.csv
        """

        try:
            df = self.load_data_from_sql()

        except Exception as error:
            print("\nSQL joined data loading failed.")
            print(f"SQL error: {error}")
            print("Loading CSV fallback instead.")
            df = self.load_data_from_csv()

        df = self.clean_column_names(df)

        self.df = df

        print("\nData loaded and column names cleaned.")
        print(f"Rows   : {len(df):,}")
        print(f"Columns: {len(df.columns):,}")

        return df

    # ========================================================
    # TARGET CREATION
    # ========================================================

    def create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary health-risk target.

        Priority:
        1. Use health_risk_binary if available.
        2. Use health_risk_level if available.
        3. Use health_score if available.

        health_score is allowed for target creation but will be excluded from
        feature columns to avoid leakage.
        """

        df = df.copy()
        df = self.clean_column_names(df)

        if "health_risk_binary" in df.columns:
            target = pd.to_numeric(df["health_risk_binary"], errors="coerce")
            df[self.target_column] = target

        elif "health_risk_level" in df.columns:
            risk_text = df["health_risk_level"].astype(str).str.lower()

            df[self.target_column] = np.where(
                risk_text.str.contains("high|risk|unhealthy|poor"),
                1,
                0,
            )

        elif "health_score" in df.columns:
            health_score = pd.to_numeric(df["health_score"], errors="coerce")

            # Lower health score means higher risk.
            # Threshold 70 is easy to explain for project/report.
            df[self.target_column] = np.where(health_score < 70, 1, 0)

        else:
            raise ValueError(
                "No target source found. Expected one of: "
                "health_risk_binary, health_risk_level, health_score"
            )

        df[self.target_column] = pd.to_numeric(
            df[self.target_column],
            errors="coerce",
        )

        df = df[df[self.target_column].notna()].copy()
        df[self.target_column] = df[self.target_column].astype(int)

        print("\nTarget created.")
        print(df[self.target_column].value_counts().sort_index())

        return df

    # ========================================================
    # FEATURE ENGINEERING
    # ========================================================

    def safe_divide(self, numerator, denominator):
        """
        Safe division helper.
        """

        return numerator / denominator.replace(0, np.nan)

    def add_date_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add safe date/time features.
        """

        df = df.copy()

        if "activity_hour" in df.columns:
            df["activity_hour"] = pd.to_datetime(df["activity_hour"], errors="coerce")

            if "hour_of_day" not in df.columns:
                df["hour_of_day"] = df["activity_hour"].dt.hour

            if "activity_date" not in df.columns:
                df["activity_date"] = df["activity_hour"].dt.date

        if "activity_date" in df.columns:
            df["activity_date"] = pd.to_datetime(df["activity_date"], errors="coerce")

            if "day_of_week" not in df.columns:
                df["day_of_week"] = df["activity_date"].dt.dayofweek

            if "is_weekend" not in df.columns:
                df["is_weekend"] = df["activity_date"].dt.dayofweek.isin([5, 6]).astype(int)

        if "hour_of_day" in df.columns:
            hour = pd.to_numeric(df["hour_of_day"], errors="coerce")

            df["is_morning"] = hour.between(5, 11).astype(int)
            df["is_afternoon"] = hour.between(12, 17).astype(int)
            df["is_evening"] = hour.between(18, 22).astype(int)
            df["is_night"] = ((hour >= 23) | (hour <= 4)).astype(int)

            # Cyclic encoding for hour
            df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        if "day_of_week" in df.columns:
            day = pd.to_numeric(df["day_of_week"], errors="coerce")
            df["day_sin"] = np.sin(2 * np.pi * day / 7)
            df["day_cos"] = np.cos(2 * np.pi * day / 7)

        return df

    def add_lifestyle_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add safe lifestyle ratio features.
        """

        df = df.copy()

        # Sleep hours from minutes if needed
        if "sleep_hours" not in df.columns and "total_minutes_asleep" in df.columns:
            df["sleep_hours"] = pd.to_numeric(
                df["total_minutes_asleep"],
                errors="coerce",
            ) / 60

        if "sedentary_hours" not in df.columns and "daily_sedentary_minutes" in df.columns:
            df["sedentary_hours"] = pd.to_numeric(
                df["daily_sedentary_minutes"],
                errors="coerce",
            ) / 60

        # Sleep efficiency
        if "sleep_efficiency" not in df.columns:
            if "total_minutes_asleep" in df.columns and "total_time_in_bed" in df.columns:
                asleep = pd.to_numeric(df["total_minutes_asleep"], errors="coerce")
                bed = pd.to_numeric(df["total_time_in_bed"], errors="coerce")
                df["sleep_efficiency"] = self.safe_divide(asleep, bed)

        # Calories per step
        if "calories_per_step" not in df.columns:
            if "calories" in df.columns and "step_total" in df.columns:
                calories = pd.to_numeric(df["calories"], errors="coerce")
                steps = pd.to_numeric(df["step_total"], errors="coerce")
                df["calories_per_step"] = self.safe_divide(calories, steps)

        # Daily active/sedentary balance
        if "daily_active_minutes" in df.columns and "daily_sedentary_minutes" in df.columns:
            active = pd.to_numeric(df["daily_active_minutes"], errors="coerce")
            sedentary = pd.to_numeric(df["daily_sedentary_minutes"], errors="coerce")

            df["active_to_sedentary_ratio"] = self.safe_divide(active, sedentary)
            df["sedentary_to_active_ratio"] = self.safe_divide(sedentary, active)
            df["active_minutes_share"] = self.safe_divide(active, active + sedentary)

        # Steps per active minute
        if "daily_total_steps" in df.columns and "daily_active_minutes" in df.columns:
            steps = pd.to_numeric(df["daily_total_steps"], errors="coerce")
            active = pd.to_numeric(df["daily_active_minutes"], errors="coerce")
            df["steps_per_active_minute"] = self.safe_divide(steps, active)

        # Sleep and activity balance
        if "sleep_hours" in df.columns and "daily_active_minutes" in df.columns:
            sleep = pd.to_numeric(df["sleep_hours"], errors="coerce")
            active = pd.to_numeric(df["daily_active_minutes"], errors="coerce")
            df["sleep_active_balance"] = sleep * np.log1p(active)

        # Screen time burden
        if "screen_time_hours" in df.columns and "sleep_hours" in df.columns:
            screen = pd.to_numeric(df["screen_time_hours"], errors="coerce")
            sleep = pd.to_numeric(df["sleep_hours"], errors="coerce")
            df["screen_to_sleep_ratio"] = self.safe_divide(screen, sleep)

        return df

    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add safe interaction features.
        """

        df = df.copy()

        if "stress_level" in df.columns and "sleep_hours" in df.columns:
            stress = pd.to_numeric(df["stress_level"], errors="coerce")
            sleep = pd.to_numeric(df["sleep_hours"], errors="coerce")
            df["stress_sleep_interaction"] = stress * sleep
            df["stress_per_sleep_hour"] = self.safe_divide(stress, sleep)

        if "stress_level" in df.columns and "sedentary_hours" in df.columns:
            stress = pd.to_numeric(df["stress_level"], errors="coerce")
            sedentary = pd.to_numeric(df["sedentary_hours"], errors="coerce")
            df["stress_sedentary_interaction"] = stress * sedentary

        if "stress_level" in df.columns and "daily_active_minutes" in df.columns:
            stress = pd.to_numeric(df["stress_level"], errors="coerce")
            active = pd.to_numeric(df["daily_active_minutes"], errors="coerce")
            df["stress_activity_balance"] = self.safe_divide(stress, np.log1p(active))

        if "screen_time_hours" in df.columns and "sedentary_hours" in df.columns:
            screen = pd.to_numeric(df["screen_time_hours"], errors="coerce")
            sedentary = pd.to_numeric(df["sedentary_hours"], errors="coerce")
            df["screen_sedentary_interaction"] = screen * sedentary

        if "weather_risk_score" in df.columns and "stress_level" in df.columns:
            weather = pd.to_numeric(df["weather_risk_score"], errors="coerce")
            stress = pd.to_numeric(df["stress_level"], errors="coerce")
            df["weather_stress_interaction"] = weather * stress

        if "weather_risk_score" in df.columns and "daily_active_minutes" in df.columns:
            weather = pd.to_numeric(df["weather_risk_score"], errors="coerce")
            active = pd.to_numeric(df["daily_active_minutes"], errors="coerce")
            df["weather_activity_interaction"] = weather * np.log1p(active)

        return df

    def add_rolling_and_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add safe lag and rolling features using previous records only.

        These features are created from behavior values, not from target/outcome.
        """

        df = df.copy()

        group_col = None

        for possible_col in ["user_id", "id"]:
            if possible_col in df.columns:
                group_col = possible_col
                break

        time_col = None

        for possible_col in ["activity_hour", "activity_date", "date_key"]:
            if possible_col in df.columns:
                time_col = possible_col
                break

        if group_col is None:
            return df

        if time_col is not None:
            df = df.sort_values([group_col, time_col]).copy()

        lag_base_features = [
            "step_total",
            "calories",
            "total_intensity",
            "average_intensity",
        ]

        for feature in lag_base_features:
            if feature not in df.columns:
                continue

            values = pd.to_numeric(df[feature], errors="coerce")

            df[f"{feature}_lag_1"] = values.groupby(df[group_col]).shift(1)
            df[f"{feature}_lag_2"] = values.groupby(df[group_col]).shift(2)

            # Rolling mean uses shifted values so current row does not leak into rolling history
            shifted_values = values.groupby(df[group_col]).shift(1)

            df[f"{feature}_rolling_3_mean"] = (
                shifted_values
                .groupby(df[group_col])
                .rolling(window=3, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

            df[f"{feature}_rolling_6_mean"] = (
                shifted_values
                .groupby(df[group_col])
                .rolling(window=6, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

        return df

    def add_log_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add log-transformed features for skewed numeric variables.
        """

        df = df.copy()

        log_candidates = [
            "step_total",
            "daily_total_steps",
            "calories",
            "daily_calories",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
            "daily_active_minutes",
            "daily_sedentary_minutes",
            "screen_time_hours",
            "sedentary_hours",
        ]

        for col in log_candidates:
            if col in df.columns:
                numeric_values = pd.to_numeric(df[col], errors="coerce")
                numeric_values = numeric_values.clip(lower=0)
                df[f"log_{col}"] = np.log1p(numeric_values)

        return df

    def add_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all final safe feature engineering steps.
        """

        print("\nApplying final feature engineering...")

        df = df.copy()
        df = self.clean_column_names(df)

        df = self.add_date_time_features(df)
        df = self.add_lifestyle_ratio_features(df)
        df = self.add_interaction_features(df)
        df = self.add_rolling_and_lag_features(df)
        df = self.add_log_features(df)

        # Clean infinite values
        df = df.replace([np.inf, -np.inf], np.nan)

        print(f"Feature engineering completed. Columns now: {len(df.columns):,}")

        return df

    # ========================================================
    # FEATURE SELECTION
    # ========================================================

    def get_leakage_and_id_columns(self) -> set[str]:
        """
        Columns that must not be used as model predictors.

        Target/source/outcome columns are excluded to keep the model honest.
        """

        leakage_columns = {
            # Target and direct health score fields
            "health_score",
            "health_risk_binary",
            "health_risk_level",
            "health_risk",
            "risk_level",
            "risk_category",
            "hourly_behavior_risk",

            # Symptom/outcome columns
            "headache",
            "fatigue",
            "mild_illness",
            "actual_headache",
            "predicted_headache",
            "probability_headache",
            "actual_fatigue",
            "predicted_fatigue",
            "probability_fatigue",
            "actual_mild_illness",
            "predicted_mild_illness",
            "probability_mild_illness",

            # Prediction/output columns
            "actual_health_risk",
            "predicted_health_risk",
            "predicted_probability",
            "prediction_probability",
            "threshold",
            "threshold_used",
            "model_name",

            # IDs and raw join keys
            "hourly_record_id",
            "record_id",
            "prediction_id",
            "comparison_id",
            "user_id",
            "id",
            "date_id",
            "hour_id",
            "date_key",
            "hour_key",

            # Raw date/time fields
            "activity_hour",
            "activity_date",
            "created_at",
            "updated_at",
            "loaded_at",
        }

        return leakage_columns

    def select_features(self, df: pd.DataFrame) -> list[str]:
        """
        Select final model features.

        Keeps:
        - numeric lifestyle/activity/sleep/weather/time features
        - low-cardinality categorical context features

        Removes:
        - target leakage
        - IDs
        - dates
        - high-cardinality text columns
        - columns with too much missingness
        - constant columns
        """

        df = df.copy()
        df = self.clean_column_names(df)

        leakage_columns = self.get_leakage_and_id_columns()

        candidate_columns = [
            col
            for col in df.columns
            if col not in leakage_columns and col != self.target_column
        ]

        final_features = []

        for col in candidate_columns:
            missing_rate = df[col].isna().mean()

            if missing_rate > 0.95:
                continue

            unique_count = df[col].nunique(dropna=True)

            if unique_count <= 1:
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                final_features.append(col)

            else:
                # Keep only useful low-cardinality categorical columns
                if unique_count <= 30:
                    final_features.append(col)

        self.feature_columns = final_features

        self.numeric_features = [
            col
            for col in self.feature_columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]

        self.categorical_features = [
            col
            for col in self.feature_columns
            if col not in self.numeric_features
        ]

        print("\nFeature selection completed.")
        print(f"Total selected features : {len(self.feature_columns)}")
        print(f"Numeric features        : {len(self.numeric_features)}")
        print(f"Categorical features    : {len(self.categorical_features)}")

        feature_file = REPORT_DIR / "final_selected_features.csv"

        pd.DataFrame(
            {
                "feature_name": self.feature_columns,
                "feature_type": [
                    "numeric" if feature in self.numeric_features else "categorical"
                    for feature in self.feature_columns
                ],
            }
        ).to_csv(feature_file, index=False)

        print(f"Saved selected features: {feature_file}")

        return self.feature_columns

    # ========================================================
    # SPLIT AND PREPROCESSING
    # ========================================================

    def find_group_column(self, df: pd.DataFrame) -> pd.Series | None:
        """
        Find group column for group-based split.

        We prefer user_id because rows from the same user are highly related.
        """

        self.group_column_used = None

        for col in ["user_id", "id"]:
            if col in df.columns:
                groups = df[col]

                if groups.nunique(dropna=True) >= 4:
                    self.group_column_used = col
                    return groups

        return None

    def prepare_data(self):
        """
        Prepare train/test data.

        Uses group split by user_id where possible to reduce over-optimistic
        evaluation from repeated user records.
        """

        if self.df is None:
            df = self.load_data()
        else:
            df = self.df.copy()

        df = self.create_target(df)
        df = self.add_feature_engineering(df)

        feature_columns = self.select_features(df)

        X = df[feature_columns].copy()
        y = df[self.target_column].copy()

        valid_mask = y.notna()

        X = X.loc[valid_mask].copy()
        y = y.loc[valid_mask].copy()
        df_valid = df.loc[valid_mask].copy()

        groups = self.find_group_column(df_valid)

        if groups is not None and groups.nunique(dropna=True) >= 4:
            print(f"\nUsing group-based train/test split by: {self.group_column_used}")

            try:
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
                    print("Group split produced one-class train/test. Using stratified row split.")
                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.25,
                        random_state=self.random_state,
                        stratify=y,
                    )

            except Exception as error:
                print(f"Group split failed: {error}")
                print("Using stratified row split instead.")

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

        self.df = df
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        print("\nData prepared for modeling.")
        print(f"Training rows: {len(self.X_train):,}")
        print(f"Testing rows : {len(self.X_test):,}")

        print("\nTraining target distribution:")
        print(self.y_train.value_counts().sort_index())

        print("\nTesting target distribution:")
        print(self.y_test.value_counts().sort_index())

        return self.X_train, self.X_test, self.y_train, self.y_test

    def build_one_hot_encoder(self):
        """
        Build OneHotEncoder compatible with different sklearn versions.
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
            col
            for col in self.feature_columns
            if col in X.columns and pd.api.types.is_numeric_dtype(X[col])
        ]

        categorical_features = [
            col
            for col in self.feature_columns
            if col in X.columns and col not in numeric_features
        ]

        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", self.build_one_hot_encoder()),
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

    # ========================================================
    # MODELS
    # ========================================================

    def build_models(self) -> dict[str, Pipeline]:
        """
        Build final model pipelines.
        """

        preprocessor = self.build_preprocessor(self.X_train)

        model_definitions = {
            "Logistic Regression": LogisticRegression(
                max_iter=4000,
                class_weight="balanced",
                C=1.0,
                random_state=self.random_state,
            ),

            "Decision Tree": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                min_samples_split=40,
                class_weight="balanced",
                random_state=self.random_state,
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                min_samples_split=10,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.random_state,
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=20,
                subsample=0.85,
                random_state=self.random_state,
            ),

            "AdaBoost": AdaBoostClassifier(
                n_estimators=120,
                learning_rate=0.08,
                random_state=self.random_state,
            ),
        }

        models = {}

        for model_name, model in model_definitions.items():
            models[model_name] = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

        self.models = models

        return models

    # ========================================================
    # EVALUATION
    # ========================================================

    def get_probability(self, model, X: pd.DataFrame) -> np.ndarray:
        """
        Get probability for high-risk class.
        """

        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]

        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
            scores = np.clip(scores, -50, 50)
            return 1 / (1 + np.exp(-scores))

        return model.predict(X)

    def evaluate_at_threshold(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        """
        Evaluate model at a specific threshold.
        """

        y_pred = (y_prob >= threshold).astype(int)

        try:
            auc_value = roc_auc_score(y_true, y_prob)
        except Exception:
            auc_value = np.nan

        return {
            "threshold": threshold,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": auc_value,
        }

    def balanced_selection_score(self, result: dict[str, float]) -> float:
        """
        Balanced model selection score.

        This keeps the model from winning by accuracy alone.
        """

        roc_auc = 0 if np.isnan(result["roc_auc"]) else result["roc_auc"]

        return (
            0.30 * result["accuracy"]
            + 0.30 * result["f1_score"]
            + 0.25 * result["recall"]
            + 0.15 * roc_auc
        )

    def find_best_threshold(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
    ) -> tuple[float, pd.DataFrame]:
        """
        Find best threshold using validation data.
        """

        rows = []

        for threshold in np.arange(0.10, 0.91, 0.01):
            result = self.evaluate_at_threshold(
                y_true=y_true,
                y_prob=y_prob,
                threshold=float(threshold),
            )

            result["balanced_selection_score"] = self.balanced_selection_score(result)
            rows.append(result)

        threshold_df = pd.DataFrame(rows)
        best_row = threshold_df.loc[threshold_df["balanced_selection_score"].idxmax()]

        return float(best_row["threshold"]), threshold_df

    def train_and_evaluate_models(self) -> pd.DataFrame:
        """
        Train all models and evaluate them.
        """

        print("\nTraining and evaluating final models...")

        self.build_models()

        X_fit, X_val, y_fit, y_val = train_test_split(
            self.X_train,
            self.y_train,
            test_size=0.20,
            random_state=self.random_state,
            stratify=self.y_train,
        )

        rows = []
        trained_models = {}
        threshold_tables = {}

        for model_name, pipeline in self.models.items():
            print("\n" + "=" * 80)
            print(f"Training model: {model_name}")
            print("=" * 80)

            # Fit on internal training split for threshold selection
            threshold_model = clone(pipeline)
            threshold_model.fit(X_fit, y_fit)

            val_prob = self.get_probability(threshold_model, X_val)

            best_threshold, threshold_df = self.find_best_threshold(
                y_true=y_val,
                y_prob=val_prob,
            )

            threshold_tables[model_name] = threshold_df

            threshold_file = (
                REPORT_DIR
                / f"threshold_curve_{model_name.lower().replace(' ', '_')}.csv"
            )
            threshold_df.to_csv(threshold_file, index=False)

            # Fit final model on full training data
            final_model = clone(pipeline)
            final_model.fit(self.X_train, self.y_train)

            train_prob = self.get_probability(final_model, self.X_train)
            test_prob = self.get_probability(final_model, self.X_test)

            train_result = self.evaluate_at_threshold(
                y_true=self.y_train,
                y_prob=train_prob,
                threshold=best_threshold,
            )

            test_result = self.evaluate_at_threshold(
                y_true=self.y_test,
                y_prob=test_prob,
                threshold=best_threshold,
            )

            row = {
                "model_name": model_name,
                "threshold": best_threshold,

                "train_accuracy": train_result["accuracy"],
                "train_precision": train_result["precision"],
                "train_recall": train_result["recall"],
                "train_f1": train_result["f1_score"],
                "train_roc_auc": train_result["roc_auc"],

                "accuracy": test_result["accuracy"],
                "precision": test_result["precision"],
                "recall": test_result["recall"],
                "f1_score": test_result["f1_score"],
                "roc_auc": test_result["roc_auc"],

                "train_test_f1_gap": train_result["f1_score"] - test_result["f1_score"],
                "model_selection_score": self.balanced_selection_score(test_result),
            }

            rows.append(row)
            trained_models[model_name] = final_model

            print(f"Selected threshold: {best_threshold:.2f}")
            print(f"Accuracy : {test_result['accuracy'] * 100:.2f}%")
            print(f"Precision: {test_result['precision'] * 100:.2f}%")
            print(f"Recall   : {test_result['recall'] * 100:.2f}%")
            print(f"F1-Score : {test_result['f1_score'] * 100:.2f}%")
            print(f"ROC-AUC  : {test_result['roc_auc'] * 100:.2f}%")
            print(f"Train-Test F1 Gap: {row['train_test_f1_gap']:.4f}")

        results_df = pd.DataFrame(rows)

        results_df = results_df.sort_values(
            "model_selection_score",
            ascending=False,
        ).reset_index(drop=True)

        self.model_results = results_df.to_dict("records")
        self.trained_models = trained_models

        self.best_result = results_df.iloc[0].to_dict()
        self.best_model_name = self.best_result["model_name"]
        self.best_threshold = float(self.best_result["threshold"])
        self.best_model = self.trained_models[self.best_model_name]

        comparison_file = REPORT_DIR / "health_risk_model_comparison.csv"
        results_df.to_csv(comparison_file, index=False)

        print("\n" + "=" * 80)
        print("FINAL MODEL COMPARISON")
        print("=" * 80)

        display_cols = [
            "model_name",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "train_test_f1_gap",
        ]

        print(results_df[display_cols].to_string(index=False))

        print("\nBest Model:")
        print(f"Model     : {self.best_model_name}")
        print(f"Threshold : {self.best_threshold:.2f}")
        print(f"Accuracy  : {self.best_result['accuracy'] * 100:.2f}%")
        print(f"Precision : {self.best_result['precision'] * 100:.2f}%")
        print(f"Recall    : {self.best_result['recall'] * 100:.2f}%")
        print(f"F1-Score  : {self.best_result['f1_score'] * 100:.2f}%")
        print(f"ROC-AUC   : {self.best_result['roc_auc'] * 100:.2f}%")
        print(f"F1 Gap    : {self.best_result['train_test_f1_gap']:.4f}")

        print(f"\nSaved model comparison: {comparison_file}")

        return results_df

    # ========================================================
    # OUTPUTS
    # ========================================================

    def save_predictions(self) -> pd.DataFrame:
        """
        Save predictions for the best model.
        """

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_pred = (y_prob >= self.best_threshold).astype(int)

        prediction_df = self.X_test.copy()

        prediction_df["actual_health_risk"] = self.y_test.values
        prediction_df["predicted_health_risk"] = y_pred
        prediction_df["predicted_probability"] = y_prob
        prediction_df["threshold_used"] = self.best_threshold
        prediction_df["model_name"] = self.best_model_name

        prediction_file = REPORT_DIR / "health_risk_predictions.csv"
        prediction_df.to_csv(prediction_file, index=False)

        print(f"Saved predictions: {prediction_file}")

        return prediction_df

    def save_classification_report(self) -> None:
        """
        Save classification report for the best model.
        """

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_pred = (y_prob >= self.best_threshold).astype(int)

        report = classification_report(
            self.y_test,
            y_pred,
            target_names=["Not High Risk", "High Risk"],
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).transpose()

        report_file = REPORT_DIR / f"classification_report_{self.best_model_name.lower().replace(' ', '_')}.csv"
        report_df.to_csv(report_file)

        print(f"Saved classification report: {report_file}")

    def get_transformed_feature_names(self, model: Pipeline) -> list[str]:
        """
        Get final transformed feature names from preprocessor.
        """

        preprocessor = model.named_steps["preprocessor"]

        try:
            feature_names = preprocessor.get_feature_names_out()
            feature_names = [
                name.replace("num__", "").replace("cat__", "")
                for name in feature_names
            ]
            return list(feature_names)

        except Exception:
            return self.feature_columns

    def save_feature_importance(self) -> pd.DataFrame | None:
        """
        Save feature importance or coefficient importance for best model.
        """

        estimator = self.best_model.named_steps["model"]
        feature_names = self.get_transformed_feature_names(self.best_model)

        if hasattr(estimator, "feature_importances_"):
            importance_values = estimator.feature_importances_
            importance_type = "feature_importance"

        elif hasattr(estimator, "coef_"):
            coefficients = estimator.coef_

            if coefficients.ndim > 1:
                coefficients = coefficients[0]

            importance_values = np.abs(coefficients)
            importance_type = "absolute_coefficient"

        else:
            print("Best model does not support feature importance.")
            return None

        length = min(len(feature_names), len(importance_values))

        importance_df = pd.DataFrame(
            {
                "feature_name": feature_names[:length],
                "importance": importance_values[:length],
                "importance_type": importance_type,
                "model_name": self.best_model_name,
            }
        ).sort_values("importance", ascending=False)

        importance_file = REPORT_DIR / "health_risk_feature_importance.csv"
        importance_df.to_csv(importance_file, index=False)

        print(f"Saved feature importance: {importance_file}")

        return importance_df

    def save_model_object(self) -> None:
        """
        Save best model object.
        """

        model_file = MODEL_OUTPUT_DIR / "best_health_risk_model.joblib"

        joblib.dump(
            {
                "model": self.best_model,
                "model_name": self.best_model_name,
                "threshold": self.best_threshold,
                "feature_columns": self.feature_columns,
                "target_column": self.target_column,
                "split_type": "group_by_user_when_available",
                "leakage_removed": True,
            },
            model_file,
        )

        print(f"Saved best model: {model_file}")

    def save_summary_report(self, results_df: pd.DataFrame) -> None:
        """
        Save markdown summary report.
        """

        best = results_df.iloc[0]

        summary = f"""
# Final Health Risk Classification Model Summary

## Data Source

The final model uses the joined MySQL dataset from:

- hourly_behavior
- dates
- hours
- daily_health_context
- weather_context

The corrected join uses `date_key` and `hour_key`. Since `weather_context`
does not contain `hour_key`, weather is joined by `date_key` only.

## Leakage Control

The model excludes direct target or outcome columns from features, including:

- health_score
- health_risk_binary
- health_risk_level
- headache
- fatigue
- mild_illness
- prediction columns
- ID and raw date-key columns

## Feature Engineering

The model uses safe engineered features from:

- Activity behavior
- Rolling and lagged activity
- Sleep behavior
- Sedentary behavior
- Screen time
- Stress level
- Weather context
- Time of day and day of week
- Lifestyle ratios and interaction features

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
| Train-Test F1 Gap | {best["train_test_f1_gap"]:.4f} |

## Interpretation Note

If the model still performs very highly after leakage columns are removed,
the result suggests that the joined SQL dataset contains strong lifestyle
predictors such as sleep, sedentary behavior, activity, stress, screen time,
and weather context.
"""

        summary_file = REPORT_DIR / "health_risk_model_summary.md"
        summary_file.write_text(summary, encoding="utf-8")

        print(f"Saved summary report: {summary_file}")

    # ========================================================
    # FIGURES
    # ========================================================

    def plot_model_comparison(self, results_df: pd.DataFrame) -> None:
        """
        Plot final model comparison using professional poster-friendly colors.
        """

        df = results_df.copy().sort_values("f1_score", ascending=False)

        metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

        # Professional muted poster palette
        colors = {
            "accuracy": "#6C8EBF",   # slate blue
            "precision": "#7DAA92",  # sage green
            "recall": "#D9B26F",     # soft gold
            "f1_score": "#9B86BD",   # muted lavender
            "roc_auc": "#D98C7C",    # dusty coral
        }

        x = np.arange(len(df))
        width = 0.15

        fig, ax = plt.subplots(figsize=(16, 8), facecolor="white")
        ax.set_facecolor("#FCFCFC")

        for i, metric in enumerate(metrics):
            bars = ax.bar(
                x + (i - 2) * width,
                df[metric] * 100,
                width=width,
                label=metric_labels[i],
                color=colors[metric],
                edgecolor="#555555",
                linewidth=0.8,
                alpha=0.95,
            )

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1.0,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#333333",
                    rotation=0,
                )

        ax.set_title(
            "Health Risk Model Comparison",
            fontsize=24,
            fontweight="bold",
            color="#222222",
            pad=20,
        )

        ax.set_ylabel(
            "Score (%)",
            fontsize=16,
            fontweight="bold",
            color="#333333",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            df["model_name"],
            rotation=15,
            ha="right",
            fontsize=13,
            color="#333333",
        )

        ax.tick_params(axis="y", labelsize=12, colors="#333333")
        ax.set_ylim(0, 115)

        # Subtle grid
        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.25, color="#999999")

        # Cleaner border
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#BBBBBB")
        ax.spines["bottom"].set_color("#BBBBBB")

        # Legend
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=5,
            frameon=False,
            fontsize=13,
        )

        plt.tight_layout()

        output_file = FIGURE_DIR / "health_risk_model_comparison.png"
        poster_file = FIGURE_DIR / "poster_health_risk_model_comparison.png"

        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved figure: {output_file}")
        print(f"Saved poster figure: {poster_file}")

    def plot_confusion_matrix(self) -> None:
        """
        Plot professional light-color confusion matrix for best model.
        """

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_pred = (y_prob >= self.best_threshold).astype(int)

        matrix = confusion_matrix(self.y_test, y_pred, labels=[0, 1])

        total = matrix.sum()
        correct = matrix[0, 0] + matrix[1, 1]
        accuracy = correct / total

        labels = ["Not High Risk", "High Risk"]

        fig, ax = plt.subplots(figsize=(8.5, 7), facecolor="white")
        ax.set_facecolor("white")

        # Light blue professional matrix
        image = ax.imshow(matrix, cmap="Blues")

        ax.set_title(
            f"Confusion Matrix - {self.best_model_name}\nAccuracy: {accuracy * 100:.2f}%",
            fontsize=18,
            fontweight="bold",
            color="#222222",
            pad=20,
        )

        ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold", color="#333333", labelpad=10)
        ax.set_ylabel("Actual Label", fontsize=13, fontweight="bold", color="#333333", labelpad=10)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(labels, fontsize=12, color="#333333")
        ax.set_yticklabels(labels, fontsize=12, color="#333333")

        threshold_value = matrix.max() / 2

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                percent = value / total * 100

                text_color = "white" if value > threshold_value else "#222222"

                ax.text(
                    col,
                    row,
                    f"{value:,}\n({percent:.2f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=16,
                    fontweight="bold",
                )

        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=10, colors="#333333")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_color("#CCCCCC")

        plt.tight_layout()

        output_file = FIGURE_DIR / "health_risk_confusion_matrix_best_model.png"
        poster_file = FIGURE_DIR / "poster_health_risk_confusion_matrix_light.png"

        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved figure: {output_file}")
        print(f"Saved poster figure: {poster_file}")


    def plot_roc_curves(self) -> None:
        """
        Plot professional light-color ROC curves for all trained models.
        """

        colors = [
            "#6FA8DC",  # soft blue
            "#93C47D",  # soft green
            "#F6B26B",  # soft orange
            "#B4A7D6",  # soft purple
            "#E06666",  # soft red
        ]

        plt.figure(figsize=(9, 7), facecolor="white")
        ax = plt.gca()
        ax.set_facecolor("white")

        for index, (model_name, model) in enumerate(self.trained_models.items()):
            y_prob = self.get_probability(model, self.X_test)

            try:
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                auc_value = roc_auc_score(self.y_test, y_prob)
            except Exception:
                continue

            plt.plot(
                fpr,
                tpr,
                linewidth=2.5,
                color=colors[index % len(colors)],
                label=f"{model_name} (AUC={auc_value:.3f})",
            )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.4,
            color="#999999",
            label="Random baseline",
        )

        plt.title("ROC Curve Comparison", fontsize=18, fontweight="bold", color="#222222", pad=16)
        plt.xlabel("False Positive Rate", fontsize=13, fontweight="bold", color="#333333")
        plt.ylabel("True Positive Rate", fontsize=13, fontweight="bold", color="#333333")

        plt.xticks(fontsize=11, color="#333333")
        plt.yticks(fontsize=11, color="#333333")

        plt.legend(frameon=False, fontsize=10, loc="lower right")
        plt.grid(alpha=0.25, linestyle="--", linewidth=0.8)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_color("#CCCCCC")

        plt.tight_layout()

        output_file = FIGURE_DIR / "health_risk_roc_curve_comparison.png"
        poster_file = FIGURE_DIR / "poster_health_risk_roc_curve_light.png"

        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved figure: {output_file}")
        print(f"Saved poster figure: {poster_file}")


    def plot_feature_importance(self, importance_df: pd.DataFrame | None) -> None:
        """
        Plot professional light-color top feature importance.
        """

        if importance_df is None or importance_df.empty:
            return

        top_df = importance_df.head(15).sort_values("importance", ascending=True)

        plt.figure(figsize=(11, 8.5), facecolor="white")
        ax = plt.gca()
        ax.set_facecolor("white")

        bars = plt.barh(
            top_df["feature_name"],
            top_df["importance"],
            color="#A7C7E7",
            edgecolor="#444444",
            linewidth=0.6,
        )

        plt.title(
            f"Top Predictors - {self.best_model_name}",
            fontsize=18,
            fontweight="bold",
            color="#222222",
            pad=16,
        )

        plt.xlabel("Importance", fontsize=13, fontweight="bold", color="#333333")
        plt.ylabel("Feature", fontsize=13, fontweight="bold", color="#333333")

        plt.xticks(fontsize=10.5, color="#333333")
        plt.yticks(fontsize=10.5, color="#333333")

        plt.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.8)

        for bar in bars:
            width = bar.get_width()
            plt.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.3f}",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#333333",
            )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_color("#CCCCCC")

        plt.tight_layout()

        output_file = FIGURE_DIR / "health_risk_feature_importance.png"
        poster_file = FIGURE_DIR / "poster_health_risk_feature_importance_light.png"

        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_file, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved figure: {output_file}")
        print(f"Saved poster figure: {poster_file}")

    # ========================================================
    # MAIN RUN
    # ========================================================

    def run(self) -> pd.DataFrame:
        """
        Full final workflow.
        """

        print("\nStarting final health risk model workflow...")

        self.load_data()
        self.prepare_data()

        results_df = self.train_and_evaluate_models()

        self.save_predictions()
        self.save_classification_report()

        importance_df = self.save_feature_importance()

        self.save_model_object()
        self.save_summary_report(results_df)

        self.plot_model_comparison(results_df)
        self.plot_confusion_matrix()
        self.plot_roc_curves()
        self.plot_feature_importance(importance_df)

        print("\nFinal health risk model workflow completed successfully.")

        return results_df


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

def main() -> None:
    """
    Run final model.
    """

    builder = HealthRiskModelBuilder()
    builder.run()


if __name__ == "__main__":
    main()