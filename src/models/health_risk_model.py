"""
Multi-Factor Health Risk Prediction Model

Purpose:
This script builds baseline machine learning models to predict health risk
using lifestyle, activity, sleep, stress, time-based, and weather-related
features.

"Single predictive model by combining several lifestyle factors."

Data Source:
    MySQL database: health_risk_db

Target Variable:
    health_risk_binary

Models Used:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting

Evaluation Metrics:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC
    - Train vs test F1 gap

Outputs:
    reports/models/
        health_risk_model_comparison.csv
        health_risk_predictions.csv
        classification_report_<model>.csv

    reports/figures/models/
        health_risk_confusion_matrix_best_model.png
        health_risk_roc_curve_comparison.png
        health_risk_feature_importance.png

    models/outputs/
        best_health_risk_model.joblib

Run:
    python -m src.models.health_risk_model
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
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
)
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
# TERMINAL PRINT HELPERS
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


# ============================================================
# MAIN MODEL CLASS
# ============================================================

@dataclass
class HealthRiskModelBuilder:
    """
    OOP-style model builder for health risk prediction.

    This class:
    - loads model data from MySQL
    - prepares features and target
    - trains multiple classification models
    - evaluates model performance
    - saves model outputs for report and Power BI use
    """

    target_column: str = "health_risk_binary"
    random_state: int = DEFAULT_RANDOM_STATE
    test_size: float = 0.2

    # --------------------------------------------------------
    # MYSQL DATA LOADING
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load model dataset from MySQL using SQL joins.

        This confirms that downstream machine learning uses the relational
        database as the analytical source instead of reading directly from CSV.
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

        df["ActivityHour"] = pd.to_datetime(
            df["ActivityHour"],
            errors="coerce",
        )

        df["ActivityDate"] = pd.to_datetime(
            df["ActivityDate"],
            errors="coerce",
        )

        return df

    # --------------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------------

    def get_feature_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """
        Select numeric and categorical predictors.

        Important:
        We do NOT use health_score or health_risk_level as model features
        because they are directly related to the target and would cause
        target leakage.
        """

        numeric_features = [
            # Time features
            "hour",
            "is_weekend",

            # Hourly activity features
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

            # Daily behavior and sleep context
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

            # Lifestyle and symptom indicators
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
    ) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], pd.DataFrame]:
        """
        Prepare features and target variable for modeling.

        Steps:
        - validate target column
        - select model features
        - handle missing numeric values
        - handle missing categorical values
        - return X, y, and original rows for saving predictions
        """

        if self.target_column not in df.columns:
            raise ValueError(f"Target column not found: {self.target_column}")

        numeric_features, categorical_features = self.get_feature_columns(df)

        selected_features = numeric_features + categorical_features

        if not selected_features:
            raise ValueError("No valid model features were selected.")

        model_df = df[selected_features + [self.target_column]].copy()

        # Remove rows where target is missing.
        model_df = model_df.dropna(subset=[self.target_column])

        # Convert target to integer.
        model_df[self.target_column] = pd.to_numeric(
            model_df[self.target_column],
            errors="coerce",
        )

        model_df = model_df.dropna(subset=[self.target_column])
        model_df[self.target_column] = model_df[self.target_column].astype(int)

        # Fill numeric missing values with median.
        for column in numeric_features:
            model_df[column] = pd.to_numeric(model_df[column], errors="coerce")
            model_df[column] = model_df[column].fillna(model_df[column].median())

        # Fill categorical missing values with Unknown.
        for column in categorical_features:
            model_df[column] = model_df[column].fillna("Unknown").astype(str)

        X = model_df[selected_features]
        y = model_df[self.target_column]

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
        Build preprocessing transformer.

        Numeric features:
            StandardScaler

        Categorical features:
            OneHotEncoder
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
        Build baseline classification models.

        Models were selected because:
        - Logistic Regression is interpretable and useful as a baseline.
        - Decision Tree captures non-linear rules.
        - Random Forest improves tree-based performance and reduces overfitting.
        - Gradient Boosting is an advanced boosting method.
        """

        models = {
            "Logistic Regression": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
            "Decision Tree": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            max_depth=8,
                            class_weight="balanced",
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
            "Random Forest": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=12,
                            class_weight="balanced",
                            random_state=self.random_state,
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
                        GradientBoostingClassifier(
                            n_estimators=150,
                            learning_rate=0.05,
                            max_depth=3,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
        }

        return models

    # --------------------------------------------------------
    # MODEL EVALUATION
    # --------------------------------------------------------

    def evaluate_model(
        self,
        model: Pipeline,
        model_name: str,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> dict[str, Any]:
        """
        Evaluate one classification model.

        This includes:
        - train metrics
        - test metrics
        - train/test gap
        - ROC-AUC
        """

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_f1 = f1_score(y_train, train_pred, zero_division=0)
        test_f1 = f1_score(y_test, test_pred, zero_division=0)

        test_accuracy = accuracy_score(y_test, test_pred)
        test_precision = precision_score(y_test, test_pred, zero_division=0)
        test_recall = recall_score(y_test, test_pred, zero_division=0)

        if hasattr(model, "predict_proba"):
            test_probability = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, test_probability)
        else:
            roc_auc = np.nan

        train_test_gap = train_f1 - test_f1

        # Basic fit interpretation.
        if train_f1 > 0.90 and train_test_gap > 0.10:
            fit_status = "Possible overfitting"
        elif train_f1 < 0.60 and test_f1 < 0.60:
            fit_status = "Possible underfitting"
        else:
            fit_status = "Acceptable fit"

        return {
            "model_name": model_name,
            "train_f1": round(float(train_f1), 4),
            "test_accuracy": round(float(test_accuracy), 4),
            "test_precision": round(float(test_precision), 4),
            "test_recall": round(float(test_recall), 4),
            "test_f1": round(float(test_f1), 4),
            "roc_auc": round(float(roc_auc), 4) if not pd.isna(roc_auc) else np.nan,
            "train_test_f1_gap": round(float(train_test_gap), 4),
            "fit_status": fit_status,
        }

    def run_cross_validation(
        self,
        model: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[float, float]:
        """
        Run 5-fold cross-validation using F1-score.

        Cross-validation checks whether model performance is stable across
        different train/validation splits.
        """

        scores = cross_val_score(
            model,
            X,
            y,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )

        return round(float(scores.mean()), 4), round(float(scores.std()), 4)

    def save_classification_report(
        self,
        model: Pipeline,
        model_name: str,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Save classification report for one model.
        """

        y_pred = model.predict(X_test)

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).T

        clean_model_name = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        report_df.to_csv(
            MODEL_REPORT_DIR / f"classification_report_{clean_model_name}.csv"
        )

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_confusion_matrix(
        self,
        model: Pipeline,
        model_name: str,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Plot confusion matrix for the best model.
        """

        y_pred = model.predict(X_test)

        matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

        plt.figure(figsize=(6, 5))
        plt.imshow(matrix)
        plt.title(f"Confusion Matrix - {model_name}")
        plt.colorbar()

        labels = ["Not High Risk", "High Risk"]

        plt.xticks([0, 1], labels, rotation=20)
        plt.yticks([0, 1], labels)

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                plt.text(
                    col,
                    row,
                    matrix[row, col],
                    ha="center",
                    va="center",
                )

        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_confusion_matrix_best_model.png",
            dpi=300,
        )

        plt.close()

    def plot_roc_curves(
        self,
        trained_models: dict[str, Pipeline],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Plot ROC curves for all trained models.
        """

        if y_test.nunique() < 2:
            print("ROC curve skipped because test target has only one class.")
            return

        plt.figure(figsize=(8, 6))

        for model_name, model in trained_models.items():
            if not hasattr(model, "predict_proba"):
                continue

            probability = model.predict_proba(X_test)[:, 1]

            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_test,
                probability,
            )

            auc_score = roc_auc_score(y_test, probability)

            plt.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{model_name} AUC={auc_score:.3f}",
            )

        plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

        plt.title("ROC Curve Comparison - Health Risk Prediction")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_roc_curve_comparison.png",
            dpi=300,
        )

        plt.close()

    def plot_feature_importance(
        self,
        model: Pipeline,
        model_name: str,
        max_features: int = 20,
    ) -> None:
        """
        Plot feature importance for tree-based models.

        Logistic Regression does not provide feature_importances_, so this
        function only works for Decision Tree, Random Forest, and
        Gradient Boosting.
        """

        classifier = model.named_steps["classifier"]

        if not hasattr(classifier, "feature_importances_"):
            print(f"Feature importance not available for {model_name}.")
            return

        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": classifier.feature_importances_,
        })

        importance_df = (
            importance_df
            .sort_values("importance", ascending=False)
            .head(max_features)
        )

        importance_df.to_csv(
            MODEL_REPORT_DIR / "health_risk_feature_importance.csv",
            index=False,
        )

        plt.figure(figsize=(10, 6))
        plt.barh(
            importance_df["feature"][::-1],
            importance_df["importance"][::-1],
        )
        plt.title(f"Top Feature Importance - {model_name}")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURE_DIR / "health_risk_feature_importance.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # OUTPUT SAVING
    # --------------------------------------------------------

    def save_best_model(
        self,
        best_model: Pipeline,
        best_model_name: str,
    ) -> None:
        """
        Save best trained model for future prediction use.
        """

        output_path = MODEL_OUTPUT_DIR / "best_health_risk_model.joblib"

        joblib.dump(
            {
                "model_name": best_model_name,
                "model": best_model,
                "target_column": self.target_column,
            },
            output_path,
        )

        print(f"Best model saved to: {output_path}")

    def save_predictions_for_power_bi(
        self,
        best_model: Pipeline,
        best_model_name: str,
        original_test_rows: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Save prediction results for future Power BI dashboard use.

        This output can later be loaded into MySQL as a model prediction table.
        """

        y_pred = best_model.predict(X_test)
        y_probability = best_model.predict_proba(X_test)[:, 1]

        predictions_df = pd.DataFrame({
            "user_id": original_test_rows["Id"].values,
            "activity_hour": original_test_rows["ActivityHour"].astype(str).values,
            "actual_health_risk": y_test.values,
            "predicted_health_risk": y_pred,
            "predicted_probability": y_probability.round(4),
            "model_name": best_model_name,
        })

        predictions_df.to_csv(
            MODEL_REPORT_DIR / "health_risk_predictions.csv",
            index=False,
        )

        print(
            "Power BI prediction output saved to: "
            f"{MODEL_REPORT_DIR / 'health_risk_predictions.csv'}"
        )

    # --------------------------------------------------------
    # MAIN WORKFLOW
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the complete health risk modeling workflow.
        """

        print_section("Starting Story 8: Multi-Factor Health Risk Prediction")

        df = self.load_dataset_from_mysql()

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        X, y, numeric_features, categorical_features, original_rows = (
            self.prepare_model_data(df)
        )

        print_section("Modeling Dataset Summary")
        print(f"Selected numeric features: {len(numeric_features)}")
        print(f"Selected categorical features: {len(categorical_features)}")
        print("\nTarget distribution:")
        print(y.value_counts().to_string())

        X_train, X_test, y_train, y_test, original_train_rows, original_test_rows = (
            train_test_split(
                X,
                y,
                original_rows,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y,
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
        model_results = []

        print_section("Training Models")

        for model_name, model in models.items():
            print(f"Training: {model_name}")

            model.fit(X_train, y_train)

            trained_models[model_name] = model

            metrics = self.evaluate_model(
                model=model,
                model_name=model_name,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )

            cv_mean, cv_std = self.run_cross_validation(
                model=model,
                X=X,
                y=y,
            )

            metrics["cv_f1_mean"] = cv_mean
            metrics["cv_f1_std"] = cv_std

            model_results.append(metrics)

            self.save_classification_report(
                model=model,
                model_name=model_name,
                X_test=X_test,
                y_test=y_test,
            )

        results_df = pd.DataFrame(model_results)

        # Select best model by test F1-score.
        results_df = (
            results_df
            .sort_values("test_f1", ascending=False)
            .reset_index(drop=True)
        )

        results_df.to_csv(
            MODEL_REPORT_DIR / "health_risk_model_comparison.csv",
            index=False,
        )

        print_table(
            "Health Risk Model Comparison",
            results_df,
            max_rows=10,
        )

        best_model_name = results_df.loc[0, "model_name"]
        best_model = trained_models[best_model_name]

        print_section("Best Model Selected")
        print(f"Best model: {best_model_name}")

        self.plot_confusion_matrix(
            model=best_model,
            model_name=best_model_name,
            X_test=X_test,
            y_test=y_test,
        )

        self.plot_roc_curves(
            trained_models=trained_models,
            X_test=X_test,
            y_test=y_test,
        )

        self.plot_feature_importance(
            model=best_model,
            model_name=best_model_name,
        )

        self.save_best_model(
            best_model=best_model,
            best_model_name=best_model_name,
        )

        self.save_predictions_for_power_bi(
            best_model=best_model,
            best_model_name=best_model_name,
            original_test_rows=original_test_rows,
            X_test=X_test,
            y_test=y_test,
        )

        print_section("Health Risk Modeling Completed Successfully")
        print(f"Reports saved to: {MODEL_REPORT_DIR}")
        print(f"Figures saved to: {MODEL_FIGURE_DIR}")
        print(f"Best model saved to: {MODEL_OUTPUT_DIR}")


# ============================================================
# MAIN RUNNER
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.models.health_risk_model
    """

    builder = HealthRiskModelBuilder()
    builder.run()


if __name__ == "__main__":
    main()