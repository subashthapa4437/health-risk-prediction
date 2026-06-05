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

Models Used:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Outputs:
reports/models/
    multi_output_model_comparison.csv
    multi_output_predictions.csv
    multi_output_target_metrics.csv

reports/figures/models/
    multi_output_model_comparison.png
    multi_output_target_f1_scores.png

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
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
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
# TERMINAL HELPERS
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


# ============================================================
# MULTI-OUTPUT MODEL CLASS
# ============================================================

@dataclass
class MultiOutputHealthModelBuilder:
    """
    Builds a multi-output classification model for symptom prediction.

    This class:
    - loads modeling data from MySQL
    - prepares lifestyle, activity, time, sleep, stress, and weather features
    - predicts headache, fatigue, and mild illness together
    - compares several baseline models
    - saves prediction outputs for reporting and future dashboard use
    """

    random_state: int = DEFAULT_RANDOM_STATE
    test_size: float = 0.2

    target_columns: tuple[str, str, str] = (
        "headache",
        "fatigue",
        "mild_illness",
    )

    # --------------------------------------------------------
    # DATA LOADING FROM MYSQL
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load modeling dataset from MySQL using SQL joins.

        The model uses MySQL as the analytical source instead of reading
        directly from CSV.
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
                wc.weather_risk_score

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
    # FEATURE SELECTION
    # --------------------------------------------------------

    def get_feature_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """
        Select input features for multi-output symptom prediction.

        Important:
        The target columns headache, fatigue, and mild_illness are not included
        as input features because that would create target leakage.

        Health score and health risk labels are also excluded because they are
        derived outcome variables.
        """

        numeric_features = [
            # Time features
            "hour",
            "is_weekend",

            # Hourly activity behavior
            "StepTotal",
            "Calories",
            "TotalIntensity",
            "AverageIntensity",
            "is_active_hour",
            "is_sedentary_hour",
            "is_high_intensity_hour",
            "calories_per_step",
            "hourly_behavior_risk",

            # Rolling time-series features
            "rolling_6hr_steps",
            "rolling_6hr_calories",
            "rolling_6hr_intensity",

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
        ]

        categorical_features = [
            "day_of_week",
            "time_period",
            "weather_condition",
        ]

        numeric_features = [
            column for column in numeric_features
            if column in df.columns
        ]

        categorical_features = [
            column for column in categorical_features
            if column in df.columns
        ]

        return numeric_features, categorical_features

    def prepare_model_data(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], pd.DataFrame]:
        """
        Prepare X and multi-output target matrix y.

        Returns:
        - X: input features
        - y: multi-output target DataFrame
        - numeric feature list
        - categorical feature list
        - original rows for prediction output
        """

        missing_targets = [
            target for target in self.target_columns
            if target not in df.columns
        ]

        if missing_targets:
            raise ValueError(f"Missing target columns: {missing_targets}")

        numeric_features, categorical_features = self.get_feature_columns(df)

        selected_features = numeric_features + categorical_features

        if not selected_features:
            raise ValueError("No valid input features were selected.")

        model_df = df[selected_features + list(self.target_columns)].copy()

        # Convert targets into valid binary numeric values.
        for target in self.target_columns:
            model_df[target] = pd.to_numeric(model_df[target], errors="coerce")

        model_df = model_df.dropna(subset=list(self.target_columns))

        for target in self.target_columns:
            model_df[target] = model_df[target].astype(int)

        # Fill numeric missing values using median.
        for column in numeric_features:
            model_df[column] = pd.to_numeric(model_df[column], errors="coerce")
            model_df[column] = model_df[column].fillna(model_df[column].median())

        # Fill categorical missing values using Unknown.
        for column in categorical_features:
            model_df[column] = model_df[column].fillna("Unknown").astype(str)

        X = model_df[selected_features]
        y = model_df[list(self.target_columns)]

        original_rows = df.loc[model_df.index].copy()

        return X, y, numeric_features, categorical_features, original_rows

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

        Numeric features are scaled.
        Categorical features are one-hot encoded.
        """

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    StandardScaler(),
                    numeric_features,
                ),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                ),
            ],
            remainder="drop",
        )

        return preprocessor

    # --------------------------------------------------------
    # MODEL DEFINITIONS
    # --------------------------------------------------------

    def build_models(
        self,
        preprocessor: ColumnTransformer,
    ) -> dict[str, Pipeline]:
        """
        Build multi-output model pipelines.

        MultiOutputClassifier trains one classifier per target variable:
        - one for headache
        - one for fatigue
        - one for mild_illness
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
                            )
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
                                class_weight="balanced",
                                random_state=self.random_state,
                            )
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
                                class_weight="balanced",
                                random_state=self.random_state,
                                n_jobs=-1,
                            )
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
                                n_estimators=150,
                                learning_rate=0.05,
                                max_depth=3,
                                random_state=self.random_state,
                            )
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

        Metrics are calculated:
        - overall
        - separately for each target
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
                    accuracy_score(y_test[target], y_test_pred[target]), 4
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

        train_mean_f1 = np.mean([
            f1_score(
                y_train[target],
                y_train_pred[target],
                zero_division=0,
            )
            for target in self.target_columns
        ])

        test_mean_f1 = target_metrics_df["f1_score"].mean()

        train_test_gap = train_mean_f1 - test_mean_f1

        if train_mean_f1 > 0.90 and train_test_gap > 0.10:
            fit_status = "Possible overfitting"
        elif train_mean_f1 < 0.60 and test_mean_f1 < 0.60:
            fit_status = "Possible underfitting"
        else:
            fit_status = "Acceptable fit"

        overall_metrics = {
            "model_name": model_name,
            "subset_accuracy": round(
                accuracy_score(y_test, y_test_pred),
                4,
            ),
            "hamming_loss": round(
                hamming_loss(y_test, y_test_pred),
                4,
            ),
            "train_mean_f1": round(float(train_mean_f1), 4),
            "test_mean_f1": round(float(test_mean_f1), 4),
            "train_test_f1_gap": round(float(train_test_gap), 4),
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

        MultiOutputClassifier returns one probability array per target.
        """

        classifier = model.named_steps["classifier"]

        if not hasattr(classifier, "predict_proba"):
            return pd.DataFrame(index=X_test.index)

        probability_outputs = classifier.predict_proba(
            model.named_steps["preprocessor"].transform(X_test)
        )

        probability_df = pd.DataFrame(index=X_test.index)

        for target, probability_array in zip(self.target_columns, probability_outputs):
            # probability_array[:, 1] = probability of target = 1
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

        plt.figure(figsize=(8, 5))
        plt.bar(
            model_comparison["model_name"],
            model_comparison["test_mean_f1"],
        )
        plt.title("Multi-Output Model Comparison by Mean F1-Score")
        plt.xlabel("Model")
        plt.ylabel("Mean F1-Score")
        plt.xticks(rotation=25)
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "multi_output_model_comparison.png",
            dpi=300,
        )

        plt.close()

    def plot_target_f1_scores(self, target_metrics: pd.DataFrame) -> None:
        """
        Plot F1-score by target for each model.
        """

        plt.figure(figsize=(10, 6))

        models = target_metrics["model_name"].unique()
        targets = list(self.target_columns)

        x_positions = np.arange(len(targets))
        bar_width = 0.18

        for index, model_name in enumerate(models):
            model_df = target_metrics[target_metrics["model_name"] == model_name]

            f1_values = [
                model_df.loc[model_df["target"] == target, "f1_score"].values[0]
                for target in targets
            ]

            plt.bar(
                x_positions + index * bar_width,
                f1_values,
                width=bar_width,
                label=model_name,
            )

        plt.xticks(
            x_positions + bar_width,
            targets,
        )
        plt.title("F1-Score by Health Outcome Target")
        plt.xlabel("Target Outcome")
        plt.ylabel("F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "multi_output_target_f1_scores.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    def save_best_model(
        self,
        best_model: Pipeline,
        best_model_name: str,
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
        print(f"Numeric features selected: {len(numeric_features)}")
        print(f"Categorical features selected: {len(categorical_features)}")

        print("\nTarget distributions:")
        for target in self.target_columns:
            print(f"\n{target}:")
            print(y[target].value_counts().to_string())

        X_train, X_test, y_train, y_test, original_train_rows, original_test_rows = (
            train_test_split(
                X,
                y,
                original_rows,
                test_size=self.test_size,
                random_state=self.random_state,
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
            .sort_values("test_mean_f1", ascending=False)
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
            max_rows=20,
        )

        best_model_name = model_comparison.loc[0, "model_name"]
        best_model = trained_models[best_model_name]

        print_section("Best Multi-Output Model Selected")
        print(f"Best model: {best_model_name}")

        self.plot_model_comparison(model_comparison)
        self.plot_target_f1_scores(target_metrics)

        self.save_best_model(
            best_model=best_model,
            best_model_name=best_model_name,
        )

        self.save_predictions(
            best_model=best_model,
            best_model_name=best_model_name,
            original_test_rows=original_test_rows,
            X_test=X_test,
            y_test=y_test,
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