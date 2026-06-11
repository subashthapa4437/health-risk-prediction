"""
Multi-Output Health Outcome Prediction Model

Purpose:
This script builds a multi-output classification model to predict multiple
health outcomes at the same time.

Proposal Requirement:
Forecast several health outcomes at once:
- headache
- fatigue
- mild_illness

Data Source:
MySQL database tables joined into one analytical dataset.

Target Variables:
- headache
- fatigue
- mild_illness

Important:
This version includes feature engineering and leakage control.

Feature Engineering Used:
- Rolling activity features
- Log transformations
- Ratio features
- Interaction features
- Cyclical time features
- Weather-stress interaction features
- Lag behavior features

Leakage Control:
The model removes:
- headache, fatigue, mild_illness from input features
- health_score
- health_risk_binary
- health_risk_level
- hourly_behavior_risk
- prediction columns
- raw ID/key/date columns

Models Used:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost

Outputs:
reports/models/
    multi_output_model_comparison.csv
    multi_output_predictions.csv
    multi_output_target_metrics.csv
    multi_output_model_summary.md

reports/figures/models/
    multi_output_model_comparison.png
    multi_output_target_f1_scores.png
    multi_output_best_model_target_metrics.png

models/outputs/
    best_multi_output_health_model.joblib

Run:
    python -m src.models.multi_output_model
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import ROOT_DIR, DEFAULT_RANDOM_STATE
from src.database.mysql_connection import get_database_connection


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

MODEL_REPORT_DIR = ROOT_DIR / "reports" / "models"
MODEL_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "models"
MODEL_OUTPUT_DIR = ROOT_DIR / "models" / "outputs"

MODEL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# STYLE
# ============================================================

COLORS = {
    "blue": "#4C78A8",
    "green": "#59A14F",
    "gold": "#D9A441",
    "coral": "#E15759",
    "purple": "#8E7DBE",
    "dark": "#222222",
    "text": "#333333",
    "grid": "#B8B8B8",
    "bg": "#FAFAFA",
}


# ============================================================
# TERMINAL HELPERS
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_table(title: str, table: pd.DataFrame, max_rows: int = 10) -> None:
    print_section(title)

    if table.empty:
        print("No data available.")
        return

    print(table.head(max_rows).to_string(index=False))


def dataframe_to_markdown(df: pd.DataFrame) -> str:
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


def style_axis(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(COLORS["bg"])

    if grid_axis == "x":
        ax.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.25, color=COLORS["grid"])
    else:
        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.25, color=COLORS["grid"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(axis="both", colors=COLORS["text"])


# ============================================================
# MULTI-OUTPUT MODEL CLASS
# ============================================================

@dataclass
class MultiOutputHealthModelBuilder:
    """
    Builds a multi-output classification model for symptom prediction.

    This class:
    - loads modeling data from MySQL
    - applies leakage-safe feature engineering
    - predicts headache, fatigue, and mild illness together
    - compares several models
    - saves outputs for reporting and dashboard use
    """

    random_state: int = DEFAULT_RANDOM_STATE
    test_size: float = 0.2

    target_columns: tuple[str, str, str] = (
        "headache",
        "fatigue",
        "mild_illness",
    )

    leakage_columns: tuple[str, ...] = (
        # Multi-output targets
        "headache",
        "fatigue",
        "mild_illness",

        # Direct health-risk outcomes / derived labels
        "health_score",
        "health_risk_binary",
        "health_risk_level",

        # Risk-score fields that may directly encode the outcome
        "hourly_behavior_risk",

        # IDs, keys, timestamps
        "Id",
        "ActivityDate",
        "ActivityHour",
        "date_key",
        "hour_key",
        "user_id",

        # Any prediction output fields
        "predicted_headache",
        "predicted_fatigue",
        "predicted_mild_illness",
        "probability_headache",
        "probability_fatigue",
        "probability_mild_illness",
    )

    # --------------------------------------------------------
    # DATA LOADING FROM MYSQL
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load modeling dataset from MySQL using corrected SQL joins.

        Weather is joined using date_key because the weather table does not
        contain hour_key.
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
                hb.health_risk_binary,
                hb.health_risk_level,
                hb.hourly_behavior_risk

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

        df["ActivityHour"] = pd.to_datetime(df["ActivityHour"], errors="coerce")
        df["ActivityDate"] = pd.to_datetime(df["ActivityDate"], errors="coerce")

        return df

    # --------------------------------------------------------
    # FEATURE ENGINEERING
    # --------------------------------------------------------

    def add_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add leakage-safe engineered features for multi-output prediction.

        Important:
        This function does not create features from headache, fatigue,
        mild_illness, health_score, or health_risk labels.
        """

        engineered_df = df.copy()

        numeric_base_columns = [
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
            "weather_risk_score",
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",
            "hour",
            "is_weekend",
        ]

        for column in numeric_base_columns:
            if column in engineered_df.columns:
                engineered_df[column] = pd.to_numeric(
                    engineered_df[column],
                    errors="coerce",
                )

        # ----------------------------------------------------
        # Log transformations
        # ----------------------------------------------------

        if "StepTotal" in engineered_df.columns:
            engineered_df["log_hourly_steps"] = np.log1p(
                engineered_df["StepTotal"].clip(lower=0)
            )

        if "Calories" in engineered_df.columns:
            engineered_df["log_hourly_calories"] = np.log1p(
                engineered_df["Calories"].clip(lower=0)
            )

        if "DailyTotalSteps" in engineered_df.columns:
            engineered_df["log_daily_steps"] = np.log1p(
                engineered_df["DailyTotalSteps"].clip(lower=0)
            )

        if "DailyCalories" in engineered_df.columns:
            engineered_df["log_daily_calories"] = np.log1p(
                engineered_df["DailyCalories"].clip(lower=0)
            )

        if "DailySedentaryMinutes" in engineered_df.columns:
            engineered_df["log_sedentary_minutes"] = np.log1p(
                engineered_df["DailySedentaryMinutes"].clip(lower=0)
            )

        # ----------------------------------------------------
        # Ratio features
        # ----------------------------------------------------

        if {"DailyActiveMinutes", "DailySedentaryMinutes"}.issubset(engineered_df.columns):
            engineered_df["activity_to_sedentary_ratio"] = (
                engineered_df["DailyActiveMinutes"]
                / (engineered_df["DailySedentaryMinutes"] + 1)
            )

        if {"DailyTotalSteps", "DailyCalories"}.issubset(engineered_df.columns):
            engineered_df["steps_per_calorie"] = (
                engineered_df["DailyTotalSteps"]
                / (engineered_df["DailyCalories"] + 1)
            )

        if {"Calories", "StepTotal"}.issubset(engineered_df.columns):
            engineered_df["safe_calories_per_step"] = (
                engineered_df["Calories"]
                / (engineered_df["StepTotal"] + 1)
            )

        if {"TotalMinutesAsleep", "TotalTimeInBed"}.issubset(engineered_df.columns):
            engineered_df["sleep_efficiency_ratio"] = (
                engineered_df["TotalMinutesAsleep"]
                / (engineered_df["TotalTimeInBed"] + 1)
            )

        if {"screen_time_hours", "sleep_hours"}.issubset(engineered_df.columns):
            engineered_df["screen_to_sleep_ratio"] = (
                engineered_df["screen_time_hours"]
                / (engineered_df["sleep_hours"] + 1)
            )

        # ----------------------------------------------------
        # Sleep balance features
        # ----------------------------------------------------

        if "sleep_hours" in engineered_df.columns:
            engineered_df["sleep_deficit"] = np.maximum(
                0,
                7 - engineered_df["sleep_hours"],
            )

            engineered_df["sleep_excess"] = np.maximum(
                0,
                engineered_df["sleep_hours"] - 9,
            )

            engineered_df["is_short_sleep"] = (
                engineered_df["sleep_hours"] < 6
            ).astype(int)

        # ----------------------------------------------------
        # Interaction features
        # ----------------------------------------------------

        if {"stress_level", "sedentary_hours"}.issubset(engineered_df.columns):
            engineered_df["stress_sedentary_interaction"] = (
                engineered_df["stress_level"] * engineered_df["sedentary_hours"]
            )

        if {"stress_level", "sleep_hours"}.issubset(engineered_df.columns):
            engineered_df["stress_sleep_interaction"] = (
                engineered_df["stress_level"] * engineered_df["sleep_hours"]
            )

        if {"stress_level", "screen_time_hours"}.issubset(engineered_df.columns):
            engineered_df["stress_screen_interaction"] = (
                engineered_df["stress_level"] * engineered_df["screen_time_hours"]
            )

        if {"screen_time_hours", "sedentary_hours"}.issubset(engineered_df.columns):
            engineered_df["screen_sedentary_interaction"] = (
                engineered_df["screen_time_hours"] * engineered_df["sedentary_hours"]
            )

        if {"DailyActiveMinutes", "sleep_hours"}.issubset(engineered_df.columns):
            engineered_df["activity_sleep_interaction"] = (
                engineered_df["DailyActiveMinutes"] * engineered_df["sleep_hours"]
            )

        if {"weather_risk_score", "stress_level"}.issubset(engineered_df.columns):
            engineered_df["weather_stress_interaction"] = (
                engineered_df["weather_risk_score"] * engineered_df["stress_level"]
            )

        if {"temperature_c", "screen_time_hours"}.issubset(engineered_df.columns):
            engineered_df["temperature_screen_interaction"] = (
                engineered_df["temperature_c"] * engineered_df["screen_time_hours"]
            )

        # ----------------------------------------------------
        # Cyclical time features
        # ----------------------------------------------------

        if "hour" in engineered_df.columns:
            engineered_df["hour_sin"] = np.sin(
                2 * np.pi * engineered_df["hour"] / 24
            )
            engineered_df["hour_cos"] = np.cos(
                2 * np.pi * engineered_df["hour"] / 24
            )

        # ----------------------------------------------------
        # Lag and rolling features by user
        # ----------------------------------------------------

        if {"Id", "ActivityHour"}.issubset(engineered_df.columns):
            engineered_df = engineered_df.sort_values(["Id", "ActivityHour"])

            lag_columns = [
                "StepTotal",
                "Calories",
                "TotalIntensity",
                "AverageIntensity",
            ]

            for column in lag_columns:
                if column in engineered_df.columns:
                    engineered_df[f"lag_1hr_{column}"] = (
                        engineered_df.groupby("Id")[column].shift(1)
                    )

                    engineered_df[f"rolling_3hr_{column}_mean"] = (
                        engineered_df.groupby("Id")[column]
                        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
                    )

        # Replace infinite values from ratios
        engineered_df = engineered_df.replace([np.inf, -np.inf], np.nan)

        return engineered_df

    # --------------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------------

    def get_feature_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """
        Select input features for multi-output symptom prediction.

        Leakage-safe rule:
        No target fields, health score, health-risk labels, prediction outputs,
        raw IDs, raw keys, or target-derived risk fields are used as inputs.
        """

        candidate_numeric_features = [
            # Time features
            "hour",
            "is_weekend",
            "hour_sin",
            "hour_cos",

            # Hourly activity behavior
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "is_active_hour",
            "is_sedentary_hour",
            "is_high_intensity_hour",
            "calories_per_step",

            # Rolling time-series features from pipeline
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",

            # Engineered lag and rolling features
            "lag_1hr_StepTotal",
            "lag_1hr_Calories",
            "lag_1hr_TotalIntensity",
            "lag_1hr_AverageIntensity",
            "rolling_3hr_StepTotal_mean",
            "rolling_3hr_Calories_mean",
            "rolling_3hr_TotalIntensity_mean",
            "rolling_3hr_AverageIntensity_mean",

            # Daily activity and sleep context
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

            # Lifestyle predictors
            "screen_time_hours",
            "caffeine_intake",
            "stress_level",

            # Weather predictors
            "temperature_c",
            "humidity_percent",
            "pressure_hpa",
            "wind_speed_mps",
            "heat_risk_flag",
            "humidity_risk_flag",
            "wind_risk_flag",
            "rain_flag",
            "weather_risk_score",

            # Log transforms
            "log_hourly_steps",
            "log_hourly_calories",
            "log_daily_steps",
            "log_daily_calories",
            "log_sedentary_minutes",

            # Ratios
            "activity_to_sedentary_ratio",
            "steps_per_calorie",
            "safe_calories_per_step",
            "sleep_efficiency_ratio",
            "screen_to_sleep_ratio",

            # Sleep balance
            "sleep_deficit",
            "sleep_excess",
            "is_short_sleep",

            # Interactions
            "stress_sedentary_interaction",
            "stress_sleep_interaction",
            "stress_screen_interaction",
            "screen_sedentary_interaction",
            "activity_sleep_interaction",
            "weather_stress_interaction",
            "temperature_screen_interaction",
        ]

        candidate_categorical_features = [
            "day_of_week",
            "time_period",
            "weather_condition",
        ]

        leakage_set = set(self.leakage_columns)

        numeric_features = [
            column for column in candidate_numeric_features
            if column in df.columns and column not in leakage_set
        ]

        categorical_features = [
            column for column in candidate_categorical_features
            if column in df.columns and column not in leakage_set
        ]

        return numeric_features, categorical_features

    def prepare_model_data(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], pd.DataFrame]:
        """
        Prepare X and multi-output target matrix y.
        """

        missing_targets = [
            target for target in self.target_columns
            if target not in df.columns
        ]

        if missing_targets:
            raise ValueError(f"Missing target columns: {missing_targets}")

        engineered_df = self.add_feature_engineering(df)

        numeric_features, categorical_features = self.get_feature_columns(engineered_df)

        selected_features = numeric_features + categorical_features

        if not selected_features:
            raise ValueError("No valid input features were selected.")

        model_df = engineered_df[
            selected_features + list(self.target_columns)
        ].copy()

        for target in self.target_columns:
            model_df[target] = pd.to_numeric(model_df[target], errors="coerce")

        model_df = model_df.dropna(subset=list(self.target_columns))

        for target in self.target_columns:
            model_df[target] = model_df[target].astype(int)

        for column in numeric_features:
            model_df[column] = pd.to_numeric(model_df[column], errors="coerce")
            model_df[column] = model_df[column].fillna(model_df[column].median())

        for column in categorical_features:
            model_df[column] = model_df[column].fillna("Unknown").astype(str)

        X = model_df[selected_features]
        y = model_df[list(self.target_columns)]

        original_rows = engineered_df.loc[model_df.index].copy()

        return X, y, numeric_features, categorical_features, original_rows

    # --------------------------------------------------------
    # TRAIN TEST SPLIT
    # --------------------------------------------------------

    def create_multilabel_stratify_label(self, y: pd.DataFrame) -> pd.Series | None:
        """
        Create combined target label for approximate stratification.

        Example:
        headache=1, fatigue=0, mild_illness=1 -> "101"
        """

        combined = y.astype(str).agg("".join, axis=1)
        counts = combined.value_counts()

        if (counts < 2).any():
            print("Some target combinations are too rare. Using normal random split.")
            return None

        return combined

    # --------------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------------

    def build_preprocessor(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
    ) -> ColumnTransformer:
        """
        Build preprocessing pipeline.
        """

        transformers = []

        if numeric_features:
            transformers.append(
                (
                    "numeric",
                    StandardScaler(),
                    numeric_features,
                )
            )

        if categorical_features:
            transformers.append(
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                )
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

    # --------------------------------------------------------
    # MODEL DEFINITIONS
    # --------------------------------------------------------

    def build_models(
        self,
        preprocessor: ColumnTransformer,
    ) -> dict[str, Pipeline]:
        """
        Build multi-output model pipelines.
        """

        models = {
            "Logistic Regression": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        MultiOutputClassifier(
                            LogisticRegression(
                                max_iter=1000,
                                class_weight="balanced",
                                random_state=self.random_state,
                            ),
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),

            "Decision Tree": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        MultiOutputClassifier(
                            DecisionTreeClassifier(
                                max_depth=8,
                                min_samples_leaf=10,
                                class_weight="balanced",
                                random_state=self.random_state,
                            ),
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),

            "Random Forest": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        MultiOutputClassifier(
                            RandomForestClassifier(
                                n_estimators=200,
                                max_depth=12,
                                min_samples_leaf=5,
                                class_weight="balanced",
                                random_state=self.random_state,
                                n_jobs=-1,
                            ),
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),

            "Gradient Boosting": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        MultiOutputClassifier(
                            GradientBoostingClassifier(
                                n_estimators=120,
                                learning_rate=0.05,
                                max_depth=2,
                                min_samples_leaf=10,
                                random_state=self.random_state,
                            ),
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),

            "AdaBoost": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        MultiOutputClassifier(
                            AdaBoostClassifier(
                                n_estimators=100,
                                learning_rate=0.05,
                                random_state=self.random_state,
                            ),
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        }

        return models

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    def evaluate_multi_output_model(
        self,
        model: Pipeline,
        model_name: str,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.DataFrame,
        y_test: pd.DataFrame,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """
        Evaluate one multi-output model.
        """

        y_train_pred = pd.DataFrame(
            model.predict(X_train),
            columns=self.target_columns,
            index=y_train.index,
        )

        y_test_pred = pd.DataFrame(
            model.predict(X_test),
            columns=self.target_columns,
            index=y_test.index,
        )

        target_results = []

        for target in self.target_columns:
            target_results.append({
                "model_name": model_name,
                "target": target,
                "accuracy": round(
                    accuracy_score(y_test[target], y_test_pred[target]),
                    4,
                ),
                "precision": round(
                    precision_score(
                        y_test[target],
                        y_test_pred[target],
                        zero_division=0,
                    ),
                    4,
                ),
                "recall": round(
                    recall_score(
                        y_test[target],
                        y_test_pred[target],
                        zero_division=0,
                    ),
                    4,
                ),
                "f1_score": round(
                    f1_score(
                        y_test[target],
                        y_test_pred[target],
                        zero_division=0,
                    ),
                    4,
                ),
            })

        target_metrics_df = pd.DataFrame(target_results)

        train_f1_scores = [
            f1_score(
                y_train[target],
                y_train_pred[target],
                zero_division=0,
            )
            for target in self.target_columns
        ]

        train_mean_f1 = float(np.mean(train_f1_scores))
        test_mean_f1 = float(target_metrics_df["f1_score"].mean())
        train_test_gap = train_mean_f1 - test_mean_f1

        subset_accuracy = accuracy_score(y_test, y_test_pred)
        output_hamming_loss = hamming_loss(y_test, y_test_pred)

        model_selection_score = (
            (test_mean_f1 * 0.60)
            + ((1 - output_hamming_loss) * 0.25)
            + (subset_accuracy * 0.15)
            - max(train_test_gap, 0) * 0.25
        )

        if train_mean_f1 >= 0.98 and test_mean_f1 >= 0.98:
            fit_status = "Very strong fit - interpret carefully"
        elif train_mean_f1 > 0.90 and train_test_gap > 0.10:
            fit_status = "Possible overfitting"
        elif train_mean_f1 < 0.60 and test_mean_f1 < 0.60:
            fit_status = "Possible underfitting"
        else:
            fit_status = "Acceptable fit"

        overall_metrics = {
            "model_name": model_name,
            "subset_accuracy": round(float(subset_accuracy), 4),
            "hamming_loss": round(float(output_hamming_loss), 4),
            "train_mean_f1": round(float(train_mean_f1), 4),
            "test_mean_f1": round(float(test_mean_f1), 4),
            "train_test_f1_gap": round(float(train_test_gap), 4),
            "model_selection_score": round(float(model_selection_score), 4),
            "fit_status": fit_status,
        }

        return overall_metrics, target_metrics_df

    # --------------------------------------------------------
    # PREDICTION PROBABILITIES
    # --------------------------------------------------------

    def get_prediction_probabilities(
        self,
        model: Pipeline,
        X_test: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Extract prediction probabilities for each output target.
        """

        classifier = model.named_steps["classifier"]

        if not hasattr(classifier, "predict_proba"):
            return pd.DataFrame(index=X_test.index)

        transformed_X = model.named_steps["preprocessor"].transform(X_test)
        probability_outputs = classifier.predict_proba(transformed_X)

        probability_df = pd.DataFrame(index=X_test.index)

        for target, probability_array in zip(self.target_columns, probability_outputs):
            if probability_array.shape[1] > 1:
                probability_df[f"probability_{target}"] = probability_array[:, 1]
            else:
                probability_df[f"probability_{target}"] = 0.0

        return probability_df

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_model_comparison(self, model_comparison: pd.DataFrame) -> None:
        """
        Plot mean F1-score comparison across multi-output models.
        """

        plot_df = model_comparison.sort_values("test_mean_f1", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
        style_axis(ax, grid_axis="x")

        bars = ax.barh(
            plot_df["model_name"],
            plot_df["test_mean_f1"] * 100,
            color=COLORS["blue"],
            edgecolor="#444444",
            linewidth=0.8,
        )

        ax.set_title(
            "Multi-Output Model Comparison by Mean F1-Score",
            fontsize=18,
            fontweight="bold",
            color=COLORS["dark"],
            pad=14,
        )
        ax.set_xlabel("Mean F1-Score (%)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Model", fontsize=13, fontweight="bold")
        ax.set_xlim(0, 105)

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                fontsize=10,
                fontweight="bold",
                color=COLORS["text"],
            )

        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "multi_output_model_comparison.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    def plot_target_f1_scores(self, target_metrics: pd.DataFrame) -> None:
        """
        Plot F1-score by target for each model.
        """

        fig, ax = plt.subplots(figsize=(12, 7), facecolor="white")
        style_axis(ax, grid_axis="y")

        models = target_metrics["model_name"].unique()
        targets = list(self.target_columns)

        pretty_targets = {
            "headache": "Headache",
            "fatigue": "Fatigue",
            "mild_illness": "Mild Illness",
        }

        x_positions = np.arange(len(targets))
        bar_width = 0.16

        palette = [
            COLORS["blue"],
            COLORS["green"],
            COLORS["gold"],
            COLORS["coral"],
            COLORS["purple"],
        ]

        for index, model_name in enumerate(models):
            model_df = target_metrics[target_metrics["model_name"] == model_name]

            f1_values = [
                model_df.loc[model_df["target"] == target, "f1_score"].values[0] * 100
                for target in targets
            ]

            ax.bar(
                x_positions + index * bar_width,
                f1_values,
                width=bar_width,
                label=model_name,
                color=palette[index % len(palette)],
                edgecolor="#444444",
                linewidth=0.6,
            )

        ax.set_xticks(x_positions + bar_width * (len(models) - 1) / 2)
        ax.set_xticklabels([pretty_targets[target] for target in targets])

        ax.set_title(
            "F1-Score by Health Outcome Target",
            fontsize=18,
            fontweight="bold",
            color=COLORS["dark"],
            pad=14,
        )
        ax.set_xlabel("Target Outcome", fontsize=13, fontweight="bold")
        ax.set_ylabel("F1-Score (%)", fontsize=13, fontweight="bold")
        ax.set_ylim(0, 110)

        ax.legend(
            title="Model",
            fontsize=9,
            title_fontsize=10,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
        )

        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "multi_output_target_f1_scores.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    def plot_best_model_target_metrics(
        self,
        target_metrics: pd.DataFrame,
        best_model_name: str,
    ) -> None:
        """
        Plot accuracy, precision, recall, and F1 by target for the best model.
        """

        best_df = target_metrics[target_metrics["model_name"] == best_model_name].copy()

        if best_df.empty:
            return

        metric_columns = ["accuracy", "precision", "recall", "f1_score"]

        pretty_metric_names = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
        }

        pretty_targets = {
            "headache": "Headache",
            "fatigue": "Fatigue",
            "mild_illness": "Mild Illness",
        }

        x_positions = np.arange(len(best_df))
        bar_width = 0.18

        fig, ax = plt.subplots(figsize=(11, 6.5), facecolor="white")
        style_axis(ax, grid_axis="y")

        palette = [
            COLORS["blue"],
            COLORS["green"],
            COLORS["gold"],
            COLORS["coral"],
        ]

        for index, metric in enumerate(metric_columns):
            values = best_df[metric].values * 100

            ax.bar(
                x_positions + (index - 1.5) * bar_width,
                values,
                width=bar_width,
                label=pretty_metric_names[metric],
                color=palette[index],
                edgecolor="#444444",
                linewidth=0.6,
            )

        ax.set_title(
            f"Best Multi-Output Model Target Metrics ({best_model_name})",
            fontsize=18,
            fontweight="bold",
            color=COLORS["dark"],
            pad=14,
        )

        ax.set_xlabel("Target Outcome", fontsize=13, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=13, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            [pretty_targets.get(target, target) for target in best_df["target"]],
            fontsize=11,
        )
        ax.set_ylim(0, 110)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=4,
            frameon=False,
            fontsize=10,
        )

        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "multi_output_best_model_target_metrics.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    def save_best_model(
        self,
        best_model: Pipeline,
        best_model_name: str,
        numeric_features: list[str],
        categorical_features: list[str],
    ) -> None:
        """
        Save the best multi-output model.
        """

        output_path = MODEL_OUTPUT_DIR / "best_multi_output_health_model.joblib"

        joblib.dump(
            {
                "model_name": best_model_name,
                "model": best_model,
                "target_columns": self.target_columns,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "feature_engineering": [
                    "rolling averages",
                    "log transformations",
                    "ratio features",
                    "interaction terms",
                    "cyclical time features",
                    "lag features",
                ],
                "leakage_removed": list(self.leakage_columns),
            },
            output_path,
        )

        print(f"Best multi-output model saved to: {output_path}")

    def save_predictions(
        self,
        best_model: Pipeline,
        best_model_name: str,
        original_test_rows: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.DataFrame,
    ) -> None:
        """
        Save multi-output prediction results for report and dashboard use.
        """

        y_pred = pd.DataFrame(
            best_model.predict(X_test),
            columns=[f"predicted_{target}" for target in self.target_columns],
            index=y_test.index,
        )

        probability_df = self.get_prediction_probabilities(
            best_model,
            X_test,
        )

        prediction_df = pd.DataFrame({
            "user_id": original_test_rows["Id"].values,
            "activity_hour": original_test_rows["ActivityHour"].astype(str).values,
            "activity_date": original_test_rows["ActivityDate"].astype(str).values,
            "model_name": best_model_name,
        })

        for target in self.target_columns:
            prediction_df[f"actual_{target}"] = y_test[target].values
            prediction_df[f"predicted_{target}"] = y_pred[f"predicted_{target}"].values

            probability_column = f"probability_{target}"

            if probability_column in probability_df.columns:
                prediction_df[probability_column] = (
                    probability_df[probability_column].values.round(4)
                )

        prediction_df.to_csv(
            MODEL_REPORT_DIR / "multi_output_predictions.csv",
            index=False,
        )

        print(
            "Multi-output predictions saved to: "
            f"{MODEL_REPORT_DIR / 'multi_output_predictions.csv'}"
        )

    def save_model_summary(
        self,
        model_comparison: pd.DataFrame,
        target_metrics: pd.DataFrame,
        best_model_name: str,
        numeric_features: list[str],
        categorical_features: list[str],
    ) -> None:
        """
        Save report-ready multi-output model summary.
        """

        summary_path = MODEL_REPORT_DIR / "multi_output_model_summary.md"

        best_row = model_comparison[
            model_comparison["model_name"] == best_model_name
        ].iloc[0]

        best_target_metrics = target_metrics[
            target_metrics["model_name"] == best_model_name
        ].copy()

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Multi-Output Health Outcome Prediction Summary\n\n")

            file.write("## Purpose\n\n")
            file.write(
                "This model predicts three health outcomes at the same time: "
                "headache, fatigue, and mild illness. This supports the project "
                "requirement to forecast several health outcomes together.\n\n"
            )

            file.write("## Data Source\n\n")
            file.write(
                "The model data was loaded from the corrected MySQL analytical join "
                "across hourly behavior, dates, hours, daily health context, and "
                "weather context tables.\n\n"
            )

            file.write("## Targets\n\n")
            for target in self.target_columns:
                file.write(f"- {target}\n")

            file.write("\n## Feature Engineering\n\n")
            file.write(
                "Feature engineering was added to improve the multi-output model. "
                "The engineered features included rolling averages, log transformations, "
                "ratio features, interaction terms, cyclical hour features, lag features, "
                "and weather-stress interaction features.\n\n"
            )

            file.write("## Feature Groups Used\n\n")
            file.write("- Time and cyclical hour features\n")
            file.write("- Hourly activity features\n")
            file.write("- Rolling and lag activity features\n")
            file.write("- Log-transformed steps, calories, and sedentary features\n")
            file.write("- Ratio features such as activity-to-sedentary ratio\n")
            file.write("- Sleep balance features such as sleep deficit and short sleep flag\n")
            file.write("- Screen-time, caffeine, and stress features\n")
            file.write("- Weather context and weather interaction features\n")

            file.write("\n## Leakage Control\n\n")
            file.write(
                "To reduce leakage, the target variables headache, fatigue, and mild illness "
                "were not used as input features. Health score, health-risk labels, "
                "hourly behavior risk, prediction columns, ID columns, raw timestamps, "
                "and raw key fields were also excluded from the input feature set.\n\n"
            )

            file.write("## Best Model\n\n")
            file.write(f"Best multi-output model: **{best_model_name}**\n\n")
            file.write(f"- Subset accuracy: {best_row['subset_accuracy']}\n")
            file.write(f"- Hamming loss: {best_row['hamming_loss']}\n")
            file.write(f"- Train mean F1: {best_row['train_mean_f1']}\n")
            file.write(f"- Test mean F1: {best_row['test_mean_f1']}\n")
            file.write(f"- Train-test F1 gap: {best_row['train_test_f1_gap']}\n")
            file.write(f"- Selection score: {best_row['model_selection_score']}\n")
            file.write(f"- Fit status: {best_row['fit_status']}\n\n")

            file.write("## Model Comparison\n\n")
            file.write(dataframe_to_markdown(model_comparison))

            file.write("\n## Best Model Target-Level Metrics\n\n")
            file.write(dataframe_to_markdown(best_target_metrics))

            file.write("\n## Interpretation\n\n")
            file.write(
                "The multi-output model shows whether lifestyle, activity, sleep, stress, "
                "time, and weather features can jointly predict multiple health-related "
                "outcomes. Feature engineering helped the model capture short-term behavior, "
                "activity imbalance, sleep patterns, screen-time stress effects, and weather "
                "context. If tree-based models still perform very highly, the results should "
                "be interpreted carefully because the symptom targets may be partly rule-based "
                "or synthetically generated. Therefore, this model supports the analytical "
                "pipeline, but it should not be interpreted as clinical evidence.\n"
            )

        print(f"Multi-output model summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN WORKFLOW
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the full multi-output health outcome prediction workflow.
        """

        print_section("Starting Multi-Output Health Outcome Prediction")

        df = self.load_dataset_from_mysql()

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        X, y, numeric_features, categorical_features, original_rows = (
            self.prepare_model_data(df)
        )

        print_section("Multi-Output Modeling Dataset Summary")
        print(f"Total selected features after engineering: {X.shape[1]}")
        print(f"Numeric features selected: {len(numeric_features)}")
        print(f"Categorical features selected: {len(categorical_features)}")

        print("\nLeakage fields removed from feature set:")
        for column in self.leakage_columns:
            print(f"- {column}")

        print("\nFeature engineering included:")
        print("- rolling averages")
        print("- log transformations")
        print("- ratio features")
        print("- interaction terms")
        print("- cyclical time features")
        print("- lag features")

        print("\nTarget distributions:")
        for target in self.target_columns:
            print(f"\n{target}:")
            print(y[target].value_counts().to_string())

        stratify_label = self.create_multilabel_stratify_label(y)

        X_train, X_test, y_train, y_test, original_train_rows, original_test_rows = (
            train_test_split(
                X,
                y,
                original_rows,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify_label,
            )
        )

        print_section("Train/Test Split")
        print(f"Training rows: {X_train.shape[0]}")
        print(f"Testing rows: {X_test.shape[0]}")

        preprocessor = self.build_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        models = self.build_models(preprocessor)

        trained_models = {}
        overall_results = []
        target_results = []

        print_section("Training Multi-Output Models")

        for model_name, model in models.items():
            print(f"Training: {model_name}")

            model.fit(X_train, y_train)

            trained_models[model_name] = model

            overall_metrics, target_metrics_df = self.evaluate_multi_output_model(
                model=model,
                model_name=model_name,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )

            overall_results.append(overall_metrics)
            target_results.append(target_metrics_df)

        model_comparison = pd.DataFrame(overall_results)

        model_comparison = (
            model_comparison
            .sort_values("model_selection_score", ascending=False)
            .reset_index(drop=True)
        )

        target_metrics = pd.concat(target_results, ignore_index=True)

        model_comparison.to_csv(
            MODEL_REPORT_DIR / "multi_output_model_comparison.csv",
            index=False,
        )

        target_metrics.to_csv(
            MODEL_REPORT_DIR / "multi_output_target_metrics.csv",
            index=False,
        )

        print_table(
            "Multi-Output Model Comparison",
            model_comparison,
            max_rows=10,
        )

        print_table(
            "Per-Target Model Metrics",
            target_metrics,
            max_rows=30,
        )

        best_model_name = model_comparison.loc[0, "model_name"]
        best_model = trained_models[best_model_name]

        print_section("Best Multi-Output Model Selected")
        print(f"Best model: {best_model_name}")

        self.plot_model_comparison(model_comparison)
        self.plot_target_f1_scores(target_metrics)
        self.plot_best_model_target_metrics(
            target_metrics=target_metrics,
            best_model_name=best_model_name,
        )

        self.save_best_model(
            best_model=best_model,
            best_model_name=best_model_name,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        self.save_predictions(
            best_model=best_model,
            best_model_name=best_model_name,
            original_test_rows=original_test_rows,
            X_test=X_test,
            y_test=y_test,
        )

        self.save_model_summary(
            model_comparison=model_comparison,
            target_metrics=target_metrics,
            best_model_name=best_model_name,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        print_section("Multi-Output Health Outcome Prediction Completed")
        print(f"Reports saved to: {MODEL_REPORT_DIR}")
        print(f"Figures saved to: {MODEL_FIGURE_DIR}")
        print(f"Model saved to: {MODEL_OUTPUT_DIR}")


# ============================================================
# MAIN RUNNER
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.models.multi_output_model
    """

    builder = MultiOutputHealthModelBuilder()
    builder.run()


if __name__ == "__main__":
    main()