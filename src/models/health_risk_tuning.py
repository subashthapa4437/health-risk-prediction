"""
Final Health Risk Model Tuning
------------------------------

This module tunes the final health-risk classification models.

This final version is designed to work with the refined final model file:

    src/models/health_risk_model.py

It uses:
- Corrected SQL joined data through HealthRiskModelBuilder
- Leakage-safe feature selection from HealthRiskModelBuilder
- Final feature engineering from HealthRiskModelBuilder
- Validation-based threshold selection
- RandomizedSearchCV
- Overfitting-aware model selection
- Final tuned predictions and reports

Models tuned:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost

Run from project root:
    python -m src.models.health_risk_tuning
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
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
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import joblib

from src.config import ROOT_DIR
from src.models.health_risk_model import HealthRiskModelBuilder


warnings.filterwarnings("ignore")


# ============================================================
# PATH SETTINGS
# ============================================================

PROJECT_ROOT = Path(ROOT_DIR)

TUNING_REPORT_DIR = PROJECT_ROOT / "reports" / "model_tuning"
TUNING_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "model_tuning"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "outputs"

TUNING_REPORT_DIR.mkdir(parents=True, exist_ok=True)
TUNING_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FINAL MODEL TUNER
# ============================================================

class HealthRiskModelTuner:
    """
    Final tuner for health-risk classification models.
    """

    def __init__(self, random_state: int = 42, n_iter: int = 25):
        self.random_state = random_state
        self.n_iter = n_iter

        self.builder = HealthRiskModelBuilder(random_state=random_state)

        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

        self.tuning_results: list[dict[str, Any]] = []
        self.tuned_models: dict[str, Pipeline] = {}
        self.threshold_tables: dict[str, pd.DataFrame] = {}

        self.best_model_name: str | None = None
        self.best_model: Pipeline | None = None
        self.best_threshold: float = 0.50
        self.best_result: dict[str, Any] | None = None

    # ========================================================
    # DATA PREPARATION
    # ========================================================

    def load_data(self) -> None:
        """
        Load final modeling data using the refined HealthRiskModelBuilder.

        The builder handles:
        - corrected SQL join
        - CSV fallback if SQL fails
        - target creation
        - final feature engineering
        - leakage-safe feature selection
        - train/test split
        """

        print("\nLoading final prepared data for tuning...")

        self.builder.load_data()

        self.X_train, self.X_test, self.y_train, self.y_test = self.builder.prepare_data()

        print("\nData ready for final tuning.")
        print(f"Training records : {len(self.X_train):,}")
        print(f"Test records     : {len(self.X_test):,}")
        print(f"Selected features: {len(self.builder.feature_columns)}")

        print("\nTraining target distribution:")
        print(self.y_train.value_counts().sort_index())

        print("\nTest target distribution:")
        print(self.y_test.value_counts().sort_index())

    # ========================================================
    # MODEL DEFINITIONS
    # ========================================================

    def get_base_models(self) -> dict[str, Pipeline]:
        """
        Build base model pipelines using the final builder preprocessor.
        """

        preprocessor = self.builder.build_preprocessor(self.X_train)

        model_definitions = {
            "Logistic Regression": LogisticRegression(
                max_iter=5000,
                random_state=self.random_state,
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=self.random_state,
            ),

            "Random Forest": RandomForestClassifier(
                random_state=self.random_state,
                n_jobs=1,
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=self.random_state,
            ),

            "AdaBoost": AdaBoostClassifier(
                random_state=self.random_state,
            ),
        }

        pipelines = {}

        for model_name, model in model_definitions.items():
            pipelines[model_name] = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

        return pipelines

    def get_param_grids(self) -> dict[str, Any]:
        """
        Final tuning search spaces.

        These ranges are controlled to avoid overly complex models.
        """

        return {
            "Logistic Regression": [
                {
                    "model__penalty": ["l2"],
                    "model__solver": ["lbfgs", "liblinear"],
                    "model__C": [0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5, 10],
                    "model__class_weight": [
                        None,
                        "balanced",
                        {0: 1, 1: 2},
                        {0: 1, 1: 3},
                    ],
                    "model__max_iter": [5000],
                },
                {
                    "model__penalty": ["l1"],
                    "model__solver": ["liblinear"],
                    "model__C": [0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5],
                    "model__class_weight": [
                        None,
                        "balanced",
                        {0: 1, 1: 2},
                        {0: 1, 1: 3},
                    ],
                    "model__max_iter": [5000],
                },
            ],

            "Decision Tree": {
                "model__max_depth": [3, 4, 5, 6, 7, 8, 10],
                "model__min_samples_leaf": [10, 15, 20, 25, 30, 40, 60],
                "model__min_samples_split": [20, 30, 40, 50, 60, 80, 100],
                "model__class_weight": [
                    None,
                    "balanced",
                    {0: 1, 1: 2},
                    {0: 1, 1: 3},
                ],
            },

            "Random Forest": {
                "model__n_estimators": [150, 200, 250, 300],
                "model__max_depth": [6, 8, 10, 12, 14],
                "model__min_samples_leaf": [3, 5, 8, 10, 15],
                "model__min_samples_split": [10, 20, 30, 40, 60],
                "model__max_features": ["sqrt", "log2"],
                "model__class_weight": [
                    None,
                    "balanced",
                    "balanced_subsample",
                    {0: 1, 1: 2},
                    {0: 1, 1: 3},
                ],
            },

            "Gradient Boosting": {
                "model__n_estimators": [80, 100, 120, 150, 180, 220],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
                "model__max_depth": [1, 2, 3],
                "model__min_samples_leaf": [5, 10, 15, 20, 30],
                "model__subsample": [0.75, 0.85, 0.95, 1.0],
            },

            "AdaBoost": {
                "model__n_estimators": [50, 80, 100, 120, 150, 200],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1, 0.2, 0.3],
            },
        }

    def grid_size(self, param_grid: Any) -> int:
        """
        Count total parameter combinations.
        """

        if isinstance(param_grid, list):
            total = 0

            for grid in param_grid:
                subtotal = 1

                for values in grid.values():
                    subtotal *= len(values)

                total += subtotal

            return total

        total = 1

        for values in param_grid.values():
            total *= len(values)

        return total

    # ========================================================
    # EVALUATION HELPERS
    # ========================================================

    def get_probability(self, model, X: pd.DataFrame) -> np.ndarray:
        """
        Get predicted probability for high-risk class.
        """

        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]

        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
            scores = np.clip(scores, -50, 50)
            return 1 / (1 + np.exp(-scores))

        return model.predict(X)

    def evaluate_predictions(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        """
        Evaluate predictions at one threshold.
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

    def balanced_score(self, result: dict[str, float]) -> float:
        """
        Balanced score for threshold selection.

        This prevents the threshold from being selected using accuracy alone.
        """

        roc_auc = 0 if np.isnan(result["roc_auc"]) else result["roc_auc"]

        return (
            0.30 * result["accuracy"]
            + 0.30 * result["f1_score"]
            + 0.25 * result["recall"]
            + 0.15 * roc_auc
        )

    def final_model_selection_score(self, result: dict[str, float]) -> float:
        """
        Final model selection score.

        Includes a small penalty for train-test F1 gap to reduce overfitting.
        """

        roc_auc = 0 if np.isnan(result["test_roc_auc"]) else result["test_roc_auc"]
        f1_gap = abs(result["train_test_f1_gap"])

        base_score = (
            0.25 * result["test_accuracy"]
            + 0.30 * result["test_f1"]
            + 0.25 * result["test_recall"]
            + 0.15 * roc_auc
            + 0.05 * result["test_precision"]
        )

        overfit_penalty = 0.20 * f1_gap

        return base_score - overfit_penalty

    def find_best_threshold(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
    ) -> tuple[float, pd.DataFrame]:
        """
        Select threshold using validation data.
        """

        rows = []

        for threshold in np.arange(0.10, 0.91, 0.01):
            result = self.evaluate_predictions(
                y_true=y_true,
                y_prob=y_prob,
                threshold=float(threshold),
            )

            result["balanced_score"] = self.balanced_score(result)
            rows.append(result)

        threshold_df = pd.DataFrame(rows)

        best_row = threshold_df.loc[threshold_df["balanced_score"].idxmax()]

        return float(best_row["threshold"]), threshold_df

    def compare_threshold_policies(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        model_name: str,
    ) -> pd.DataFrame:
        """
        Compare different threshold policies for one model.
        """

        rows = []

        for threshold in np.arange(0.10, 0.91, 0.01):
            result = self.evaluate_predictions(
                y_true=y_true,
                y_prob=y_prob,
                threshold=float(threshold),
            )

            result["balanced_score"] = self.balanced_score(result)
            rows.append(result)

        threshold_df = pd.DataFrame(rows)

        policies = {
            "Best Accuracy": threshold_df.loc[threshold_df["accuracy"].idxmax()],
            "Best Precision": threshold_df.loc[threshold_df["precision"].idxmax()],
            "Best Recall": threshold_df.loc[threshold_df["recall"].idxmax()],
            "Best F1": threshold_df.loc[threshold_df["f1_score"].idxmax()],
            "Best Balanced Score": threshold_df.loc[
                threshold_df["balanced_score"].idxmax()
            ],
        }

        policy_rows = []

        for policy_name, row in policies.items():
            policy_rows.append(
                {
                    "model_name": model_name,
                    "policy": policy_name,
                    "threshold": row["threshold"],
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1_score": row["f1_score"],
                    "roc_auc": row["roc_auc"],
                    "balanced_score": row["balanced_score"],
                }
            )

        policy_df = pd.DataFrame(policy_rows)

        output_file = (
            TUNING_REPORT_DIR
            / f"threshold_policy_comparison_{model_name.lower().replace(' ', '_')}.csv"
        )

        policy_df.to_csv(output_file, index=False)

        return policy_df

    def get_search_scoring(self, model_name: str) -> str:
        """
        Choose RandomizedSearchCV scoring metric.
        """

        if model_name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
            return "f1"

        return "roc_auc"

    # ========================================================
    # TUNING
    # ========================================================

    def tune_single_model(
        self,
        model_name: str,
        pipeline: Pipeline,
        param_grid: Any,
    ) -> tuple[dict[str, Any], Pipeline]:
        """
        Tune one model.
        """

        print("\n" + "=" * 80)
        print(f"Tuning model: {model_name}")
        print("=" * 80)

        X_fit, X_val, y_fit, y_val = train_test_split(
            self.X_train,
            self.y_train,
            test_size=0.20,
            random_state=self.random_state,
            stratify=self.y_train,
        )

        cv = StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=self.random_state,
        )

        n_iter = min(self.n_iter, self.grid_size(param_grid))
        search_scoring = self.get_search_scoring(model_name)

        print(f"Search iterations: {n_iter}")
        print("CV folds: 2")
        print(f"Search scoring: {search_scoring}")

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=search_scoring,
            cv=cv,
            random_state=self.random_state,
            n_jobs=1,
            verbose=1,
            error_score=np.nan,
        )

        search.fit(X_fit, y_fit)

        best_pipeline = search.best_estimator_

        val_prob = self.get_probability(best_pipeline, X_val)

        best_threshold, threshold_df = self.find_best_threshold(
            y_true=y_val,
            y_prob=val_prob,
        )

        threshold_file = (
            TUNING_REPORT_DIR
            / f"threshold_tuning_{model_name.lower().replace(' ', '_')}.csv"
        )

        threshold_df.to_csv(threshold_file, index=False)

        final_model = clone(best_pipeline)
        final_model.fit(self.X_train, self.y_train)

        train_prob = self.get_probability(final_model, self.X_train)
        test_prob = self.get_probability(final_model, self.X_test)

        train_result = self.evaluate_predictions(
            y_true=self.y_train,
            y_prob=train_prob,
            threshold=best_threshold,
        )

        test_result = self.evaluate_predictions(
            y_true=self.y_test,
            y_prob=test_prob,
            threshold=best_threshold,
        )

        threshold_policy_df = self.compare_threshold_policies(
            y_true=self.y_test,
            y_prob=test_prob,
            model_name=model_name,
        )

        result = {
            "model_name": model_name,
            "search_scoring": search_scoring,
            "best_threshold": best_threshold,
            "best_cv_score": search.best_score_,

            "train_accuracy": train_result["accuracy"],
            "train_precision": train_result["precision"],
            "train_recall": train_result["recall"],
            "train_f1": train_result["f1_score"],
            "train_roc_auc": train_result["roc_auc"],

            "test_accuracy": test_result["accuracy"],
            "test_precision": test_result["precision"],
            "test_recall": test_result["recall"],
            "test_f1": test_result["f1_score"],
            "test_roc_auc": test_result["roc_auc"],

            "train_test_f1_gap": train_result["f1_score"] - test_result["f1_score"],
            "best_params": search.best_params_,
        }

        result["model_selection_score"] = self.final_model_selection_score(result)

        print("\nBest parameters:")
        print(search.best_params_)

        print("\nValidation-selected threshold:")
        print(f"{best_threshold:.2f}")

        print("\nTest results:")
        print(f"Accuracy : {test_result['accuracy'] * 100:.2f}%")
        print(f"Precision: {test_result['precision'] * 100:.2f}%")
        print(f"Recall   : {test_result['recall'] * 100:.2f}%")
        print(f"F1-Score : {test_result['f1_score'] * 100:.2f}%")
        print(f"ROC-AUC  : {test_result['roc_auc'] * 100:.2f}%")
        print(f"F1 Gap   : {result['train_test_f1_gap']:.4f}")
        print(f"Selection Score: {result['model_selection_score']:.4f}")

        print("\nThreshold policy comparison:")
        print(threshold_policy_df.to_string(index=False))

        self.threshold_tables[model_name] = threshold_df

        return result, final_model

    def tune_all_models(self) -> pd.DataFrame:
        """
        Tune all models.
        """

        base_models = self.get_base_models()
        param_grids = self.get_param_grids()

        rows = []
        tuned_models = {}

        for model_name, pipeline in base_models.items():
            try:
                result, final_model = self.tune_single_model(
                    model_name=model_name,
                    pipeline=pipeline,
                    param_grid=param_grids[model_name],
                )

                rows.append(result)
                tuned_models[model_name] = final_model

            except Exception as error:
                print(f"\nSkipping {model_name} because tuning failed.")
                print(f"Error: {error}")

        results_df = pd.DataFrame(rows)

        if results_df.empty:
            raise ValueError("No models completed tuning successfully.")

        results_df = results_df.sort_values(
            "model_selection_score",
            ascending=False,
        ).reset_index(drop=True)

        output_file = TUNING_REPORT_DIR / "tuned_health_risk_model_comparison.csv"
        results_df.to_csv(output_file, index=False)

        self.tuning_results = results_df.to_dict("records")
        self.tuned_models = tuned_models

        self.best_result = results_df.iloc[0].to_dict()
        self.best_model_name = self.best_result["model_name"]
        self.best_threshold = float(self.best_result["best_threshold"])
        self.best_model = tuned_models[self.best_model_name]

        print("\n" + "=" * 80)
        print("BEST FINAL TUNED MODEL")
        print("=" * 80)
        print(f"Model     : {self.best_model_name}")
        print(f"Threshold : {self.best_threshold:.2f}")
        print(f"Accuracy  : {self.best_result['test_accuracy'] * 100:.2f}%")
        print(f"Precision : {self.best_result['test_precision'] * 100:.2f}%")
        print(f"Recall    : {self.best_result['test_recall'] * 100:.2f}%")
        print(f"F1-Score  : {self.best_result['test_f1'] * 100:.2f}%")
        print(f"ROC-AUC   : {self.best_result['test_roc_auc'] * 100:.2f}%")
        print(f"F1 Gap    : {self.best_result['train_test_f1_gap']:.4f}")
        print(f"Selection : {self.best_result['model_selection_score']:.4f}")
        print("=" * 80)

        print(f"\nSaved tuned model comparison: {output_file}")

        return results_df

    # ========================================================
    # CHARTS
    # ========================================================

    def plot_tuned_model_comparison(self, results_df: pd.DataFrame) -> None:
        """
        Plot tuned model comparison across major metrics.
        """

        df = results_df.copy().sort_values("model_selection_score", ascending=False)

        metrics = [
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
        ]

        labels = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
        ]

        x = np.arange(len(df))
        width = 0.15

        plt.figure(figsize=(14, 7))

        for i, metric in enumerate(metrics):
            bars = plt.bar(
                x + i * width,
                df[metric] * 100,
                width,
                label=labels[i],
            )

            for bar in bars:
                height = bar.get_height()

                plt.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    rotation=0,
                )

        plt.title("Final Tuned Health Risk Model Comparison", fontsize=17, fontweight="bold")
        plt.ylabel("Score (%)", fontsize=12)
        plt.xticks(
            x + width * 2,
            df["model_name"],
            rotation=20,
            ha="right",
        )
        plt.ylim(0, 115)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        output_path = TUNING_FIGURE_DIR / "tuned_model_comparison.png"
        poster_path = TUNING_FIGURE_DIR / "poster_tuned_model_comparison.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_train_test_f1_comparison(self, results_df: pd.DataFrame) -> None:
        """
        Plot train vs test F1-score.
        """

        df = results_df.copy().sort_values("model_selection_score", ascending=False)

        x = np.arange(len(df))
        width = 0.35

        plt.figure(figsize=(11, 6))

        train_bars = plt.bar(
            x - width / 2,
            df["train_f1"] * 100,
            width,
            label="Train F1",
        )

        test_bars = plt.bar(
            x + width / 2,
            df["test_f1"] * 100,
            width,
            label="Test F1",
        )

        plt.title("Final Tuned Models: Train vs Test F1-Score", fontsize=16, fontweight="bold")
        plt.ylabel("F1-Score (%)", fontsize=12)
        plt.xticks(x, df["model_name"], rotation=20, ha="right")
        plt.ylim(0, 115)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)

        for bars in [train_bars, test_bars]:
            for bar in bars:
                height = bar.get_height()

                plt.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    rotation=0,
                )

        plt.tight_layout()

        output_path = TUNING_FIGURE_DIR / "tuned_train_test_f1_comparison.png"
        poster_path = TUNING_FIGURE_DIR / "poster_tuned_train_test_f1_comparison.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_roc_curve_comparison(self) -> None:
        """
        Plot ROC curves for tuned models.
        """

        plt.figure(figsize=(8, 6))

        for model_name, model in self.tuned_models.items():
            y_prob = self.get_probability(model, self.X_test)

            try:
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                auc_value = roc_auc_score(self.y_test, y_prob)
            except Exception:
                continue

            plt.plot(
                fpr,
                tpr,
                linewidth=2,
                label=f"{model_name} (AUC={auc_value:.3f})",
            )

        plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)

        plt.title("Final Tuned ROC Curve Comparison", fontsize=16, fontweight="bold")
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        output_path = TUNING_FIGURE_DIR / "tuned_roc_curve_comparison.png"
        poster_path = TUNING_FIGURE_DIR / "poster_tuned_roc_curve_comparison.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_best_threshold_curve(self) -> None:
        """
        Plot threshold curve for best tuned model.
        """

        threshold_df = self.threshold_tables[self.best_model_name].copy()

        plt.figure(figsize=(10, 6))

        plt.plot(
            threshold_df["threshold"],
            threshold_df["accuracy"] * 100,
            linewidth=2,
            label="Accuracy",
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["precision"] * 100,
            linewidth=2,
            label="Precision",
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["recall"] * 100,
            linewidth=2,
            label="Recall",
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["f1_score"] * 100,
            linewidth=2,
            label="F1-Score",
        )

        plt.axvline(
            self.best_threshold,
            linestyle="--",
            linewidth=2,
            label=f"Selected threshold = {self.best_threshold:.2f}",
        )

        plt.title(
            f"Threshold Tuning - {self.best_model_name}",
            fontsize=16,
            fontweight="bold",
        )
        plt.xlabel("Prediction Threshold", fontsize=12)
        plt.ylabel("Score (%)", fontsize=12)
        plt.ylim(0, 105)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        output_path = TUNING_FIGURE_DIR / "best_model_threshold_curve.png"
        poster_path = TUNING_FIGURE_DIR / "poster_best_model_threshold_curve.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_best_confusion_matrix(self) -> None:
        """
        Plot confusion matrix for best tuned model.
        """

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_pred = (y_prob >= self.best_threshold).astype(int)

        matrix = confusion_matrix(self.y_test, y_pred, labels=[0, 1])

        total = matrix.sum()
        correct = matrix[0, 0] + matrix[1, 1]
        wrong = matrix[0, 1] + matrix[1, 0]
        accuracy = correct / total

        percentages = matrix / total * 100

        labels = ["Not High Risk", "High Risk"]

        fig, ax = plt.subplots(figsize=(8, 6.5))
        image = ax.imshow(matrix, cmap="viridis")

        ax.set_title(
            f"Final Tuned Confusion Matrix - {self.best_model_name}\n"
            f"Accuracy: {accuracy * 100:.2f}% | Errors: {wrong:,} / {total:,}",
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

        output_path = TUNING_FIGURE_DIR / "tuned_confusion_matrix_best_model.png"
        poster_path = TUNING_FIGURE_DIR / "poster_tuned_confusion_matrix_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_best_feature_importance(self) -> None:
        """
        Plot feature importance or coefficient importance for best tuned model.
        """

        estimator = self.best_model.named_steps["model"]

        if not hasattr(estimator, "feature_importances_") and not hasattr(estimator, "coef_"):
            print("Feature importance is not available for this model.")
            return

        preprocessor = self.best_model.named_steps["preprocessor"]

        try:
            feature_names = preprocessor.get_feature_names_out()
            feature_names = [
                name.replace("num__", "").replace("cat__", "")
                for name in feature_names
            ]
        except Exception:
            feature_names = self.builder.feature_columns

        if hasattr(estimator, "feature_importances_"):
            importance_values = estimator.feature_importances_
            importance_label = "Feature Importance"
            importance_type = "feature_importance"
        else:
            coef_values = estimator.coef_

            if coef_values.ndim > 1:
                coef_values = coef_values[0]

            importance_values = np.abs(coef_values)
            importance_label = "Absolute Coefficient Importance"
            importance_type = "absolute_coefficient"

        length = min(len(feature_names), len(importance_values))

        importance_df = pd.DataFrame(
            {
                "feature_name": feature_names[:length],
                "importance": importance_values[:length],
                "importance_type": importance_type,
                "model_name": self.best_model_name,
            }
        ).sort_values("importance", ascending=False)

        importance_file = TUNING_REPORT_DIR / "tuned_health_risk_feature_importance.csv"
        importance_df.to_csv(importance_file, index=False)

        top_features = importance_df.head(15).sort_values("importance", ascending=True)

        plt.figure(figsize=(10, 8))
        bars = plt.barh(top_features["feature_name"], top_features["importance"])

        plt.title(
            f"Top Tuned Health Risk Predictors - {self.best_model_name}",
            fontsize=15,
            fontweight="bold",
        )
        plt.xlabel(importance_label, fontsize=12)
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

        output_path = TUNING_FIGURE_DIR / "tuned_feature_importance.png"
        poster_path = TUNING_FIGURE_DIR / "poster_tuned_feature_importance.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {importance_file}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    def save_best_model_and_predictions(self) -> None:
        """
        Save best tuned model and prediction results.
        """

        model_path = MODEL_OUTPUT_DIR / "best_tuned_health_risk_model.joblib"

        joblib.dump(
            {
                "model": self.best_model,
                "threshold": self.best_threshold,
                "model_name": self.best_model_name,
                "feature_columns": self.builder.feature_columns,
                "target_type": "current_health_risk",
                "tuning_mode": "final_refined_sql_joined_data",
                "leakage_removed": True,
                "overfit_penalty_used": True,
            },
            model_path,
        )

        print(f"Saved tuned model: {model_path}")

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_pred = (y_prob >= self.best_threshold).astype(int)

        prediction_df = self.X_test.copy()
        prediction_df["actual_health_risk"] = self.y_test.values
        prediction_df["predicted_health_risk"] = y_pred
        prediction_df["predicted_probability"] = y_prob
        prediction_df["threshold_used"] = self.best_threshold
        prediction_df["model_name"] = self.best_model_name

        prediction_file = TUNING_REPORT_DIR / "tuned_health_risk_predictions.csv"
        prediction_df.to_csv(prediction_file, index=False)

        print(f"Saved tuned predictions: {prediction_file}")

        report = classification_report(
            self.y_test,
            y_pred,
            target_names=["Not High Risk", "High Risk"],
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).transpose()

        report_file = TUNING_REPORT_DIR / "classification_report_best_tuned_model.csv"
        report_df.to_csv(report_file)

        print(f"Saved classification report: {report_file}")

    def create_summary_report(self, results_df: pd.DataFrame) -> None:
        """
        Create markdown tuning summary.
        """

        best = results_df.iloc[0]

        summary = f"""
# Final Tuned Health Risk Model Summary

## Data Source

The tuned model uses the final refined health-risk modeling pipeline from
`health_risk_model.py`.

The model data comes from the corrected SQL join across:

- hourly_behavior
- dates
- hours
- daily_health_context
- weather_context

The corrected join uses `date_key` and `hour_key`. Weather is joined by
`date_key` because the weather table does not contain `hour_key`.

## Leakage Control

The tuning pipeline uses the same leakage-safe feature selection as the final
main model. Direct outcome and target fields are excluded from model features,
including:

- health_score
- health_risk_binary
- health_risk_level
- headache
- fatigue
- mild_illness
- prediction columns
- ID columns
- raw date/hour keys

## Models Tuned

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost

## Tuning Settings

- RandomizedSearchCV iterations per model: {self.n_iter}
- Cross-validation folds: 2
- Threshold selection: validation-based balanced score
- Final model selection: performance score with train-test F1 gap penalty

## Best Tuned Model

Best model: **{best["model_name"]}**

| Metric | Score |
|---|---:|
| Threshold | {best["best_threshold"]:.2f} |
| Accuracy | {best["test_accuracy"] * 100:.2f}% |
| Precision | {best["test_precision"] * 100:.2f}% |
| Recall | {best["test_recall"] * 100:.2f}% |
| F1-Score | {best["test_f1"] * 100:.2f}% |
| ROC-AUC | {best["test_roc_auc"] * 100:.2f}% |
| Train-Test F1 Gap | {best["train_test_f1_gap"]:.4f} |
| Selection Score | {best["model_selection_score"]:.4f} |

## Feature Groups Used

- Activity features
- Rolling and lag activity features
- Sleep features
- Sedentary behavior features
- Screen-time features
- Stress features
- Weather context features
- Time-based features
- Ratio and interaction features

## Interpretation Note

If the tuned model still performs very highly after leakage removal, the result
suggests that the corrected joined SQL dataset contains strong predictors of
health-risk behavior. The train-test F1 gap should be reviewed to check whether
the model is generalizing well or overfitting.
"""

        summary_path = TUNING_REPORT_DIR / "tuned_health_risk_model_summary.md"
        summary_path.write_text(summary, encoding="utf-8")

        print(f"Saved summary: {summary_path}")

    def print_final_summary(self, results_df: pd.DataFrame) -> None:
        """
        Print final tuning summary.
        """

        best = results_df.iloc[0]

        print("\n" + "=" * 80)
        print("FINAL TUNED HEALTH RISK MODEL SUMMARY")
        print("=" * 80)

        print("\nBest Tuned Model:")
        print(f"Model     : {best['model_name']}")
        print(f"Threshold : {best['best_threshold']:.2f}")
        print(f"Accuracy  : {best['test_accuracy'] * 100:.2f}%")
        print(f"Precision : {best['test_precision'] * 100:.2f}%")
        print(f"Recall    : {best['test_recall'] * 100:.2f}%")
        print(f"F1-Score  : {best['test_f1'] * 100:.2f}%")
        print(f"ROC-AUC   : {best['test_roc_auc'] * 100:.2f}%")
        print(f"F1 Gap    : {best['train_test_f1_gap']:.4f}")
        print(f"Selection : {best['model_selection_score']:.4f}")

        print("\nFull Tuned Model Comparison:")

        display_columns = [
            "model_name",
            "best_threshold",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "train_test_f1_gap",
            "model_selection_score",
        ]

        print(results_df[display_columns].to_string(index=False))

        print("=" * 80 + "\n")

    # ========================================================
    # MAIN WORKFLOW
    # ========================================================

    def run(self) -> pd.DataFrame:
        """
        Run full final tuning workflow.
        """

        print("\nStarting final refined health-risk model tuning...\n")

        self.load_data()

        results_df = self.tune_all_models()

        self.plot_tuned_model_comparison(results_df)
        self.plot_train_test_f1_comparison(results_df)
        self.plot_roc_curve_comparison()
        self.plot_best_threshold_curve()
        self.plot_best_confusion_matrix()
        self.plot_best_feature_importance()

        self.save_best_model_and_predictions()
        self.create_summary_report(results_df)
        self.print_final_summary(results_df)

        print("Final refined health-risk model tuning completed successfully.")

        return results_df


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

def main() -> None:
    """
    Run final tuning workflow.
    """

    tuner = HealthRiskModelTuner()
    tuner.run()


if __name__ == "__main__":
    main()