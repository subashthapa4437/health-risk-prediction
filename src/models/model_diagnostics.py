"""
Model Diagnostics and Fit Evaluation

Project:
Predicting Health Risk from Digital Lifestyle Behavior using Machine Learning
and Behavioral Analytics

Purpose:
This script checks whether the trained models are overfitting, underfitting,
or generalizing well.

Why this is needed:
The capstone rubric requires model diagnostics, robustness checks, and proper
model evaluation. Accuracy alone is not enough. We must also compare training
and testing performance, cross-validation performance, and learning behavior.

This script evaluates:
1. Health risk classification models
2. Multi-output health outcome models

Diagnostics included:
- Train vs test F1-score comparison
- Train/test performance gap
- Cross-validation mean and standard deviation
- Learning curve for the best health-risk model
- Validation curve for Random Forest max_depth
- Validation curve for Gradient Boosting learning_rate
- Fit status: acceptable fit, possible overfitting, or possible underfitting

Run:
    python -m src.models.model_diagnostics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Use non-GUI backend to avoid Tkinter threading errors on Windows.
# This saves charts as PNG without opening chart windows.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    learning_curve,
    validation_curve,
)
from sklearn.pipeline import Pipeline

from src.config import ROOT_DIR, DEFAULT_RANDOM_STATE
from src.models.health_risk_model import HealthRiskModelBuilder
from src.models.multi_output_model import MultiOutputHealthModelBuilder


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

DIAGNOSTIC_REPORT_DIR = ROOT_DIR / "reports" / "model_diagnostics"
DIAGNOSTIC_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "model_diagnostics"

DIAGNOSTIC_REPORT_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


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


# ============================================================
# DIAGNOSTIC HELPER FUNCTIONS
# ============================================================

def classify_fit_status(
    train_f1: float,
    test_f1: float,
    cv_std: float | None = None,
) -> str:
    """
    Classify model fit condition.

    Interpretation:
    - High train score but much lower test score means possible overfitting.
    - Low train and low test score means possible underfitting.
    - High CV standard deviation may indicate unstable model performance.
    """

    train_test_gap = train_f1 - test_f1

    if train_f1 >= 0.90 and train_test_gap >= 0.10:
        return "Possible overfitting"

    if train_f1 < 0.60 and test_f1 < 0.60:
        return "Possible underfitting"

    if cv_std is not None and cv_std > 0.05:
        return "Potentially unstable across validation folds"

    return "Acceptable fit"


def sample_for_curve(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int = 8000,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Reduce dataset size for learning and validation curves.

    Learning curves repeatedly train models, so using the full dataset may
    take a long time. This keeps diagnostics practical while still reliable.
    """

    if len(X) <= max_rows:
        return X, y

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_rows,
        random_state=random_state,
        stratify=y,
    )

    return X_sample, y_sample


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Convert DataFrame to simple Markdown table without requiring tabulate.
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
# MAIN DIAGNOSTICS CLASS
# ============================================================

@dataclass
class ModelDiagnosticsRunner:
    """
    Runs diagnostics for health risk classification and multi-output models.
    """

    random_state: int = DEFAULT_RANDOM_STATE
    test_size: float = 0.2

    # --------------------------------------------------------
    # HEALTH RISK MODEL DIAGNOSTICS
    # --------------------------------------------------------

    def run_health_risk_diagnostics(self) -> pd.DataFrame:
        """
        Run diagnostics for health risk classification models.

        Models:
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - Gradient Boosting
        """

        print_section("Health Risk Model Diagnostics")

        builder = HealthRiskModelBuilder(
            random_state=self.random_state,
            test_size=self.test_size,
        )

        df = builder.load_dataset_from_mysql()

        X, y, numeric_features, categorical_features, _ = builder.prepare_model_data(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        preprocessor = builder.build_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        models = builder.build_models(preprocessor)

        diagnostic_results = []
        trained_models = {}

        for model_name, model in models.items():
            print(f"Running diagnostics for: {model_name}")

            model.fit(X_train, y_train)
            trained_models[model_name] = model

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

            cv_scores = cross_val_score(
                model,
                X,
                y,
                cv=5,
                scoring="f1",
                n_jobs=-1,
            )

            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

            train_test_gap = train_f1 - test_f1

            fit_status = classify_fit_status(
                train_f1=train_f1,
                test_f1=test_f1,
                cv_std=cv_std,
            )

            diagnostic_results.append({
                "model_name": model_name,
                "train_f1": round(float(train_f1), 4),
                "test_accuracy": round(float(test_accuracy), 4),
                "test_precision": round(float(test_precision), 4),
                "test_recall": round(float(test_recall), 4),
                "test_f1": round(float(test_f1), 4),
                "roc_auc": round(float(roc_auc), 4) if not pd.isna(roc_auc) else np.nan,
                "train_test_f1_gap": round(float(train_test_gap), 4),
                "cv_f1_mean": round(float(cv_mean), 4),
                "cv_f1_std": round(float(cv_std), 4),
                "fit_status": fit_status,
            })

        diagnostics_df = pd.DataFrame(diagnostic_results)

        diagnostics_df = (
            diagnostics_df
            .sort_values("test_f1", ascending=False)
            .reset_index(drop=True)
        )

        diagnostics_df.to_csv(
            DIAGNOSTIC_REPORT_DIR / "health_risk_fit_diagnostics.csv",
            index=False,
        )

        print_table(
            "Health Risk Fit Diagnostics",
            diagnostics_df,
            max_rows=10,
        )

        best_model_name = diagnostics_df.loc[0, "model_name"]
        best_model = trained_models[best_model_name]

        self.plot_health_risk_train_test_f1(diagnostics_df)

        self.plot_learning_curve(
            model=best_model,
            model_name=best_model_name,
            X=X,
            y=y,
        )

        self.plot_random_forest_validation_curve(
            preprocessor=preprocessor,
            X=X,
            y=y,
        )

        self.plot_gradient_boosting_validation_curve(
            preprocessor=preprocessor,
            X=X,
            y=y,
        )

        return diagnostics_df

    def plot_health_risk_train_test_f1(
        self,
        diagnostics_df: pd.DataFrame,
    ) -> None:
        """
        Plot train vs test F1-score for health risk models.

        This helps visually identify overfitting or underfitting.
        """

        x_positions = np.arange(len(diagnostics_df))
        bar_width = 0.35

        plt.figure(figsize=(10, 6))

        plt.bar(
            x_positions - bar_width / 2,
            diagnostics_df["train_f1"],
            width=bar_width,
            label="Train F1",
        )

        plt.bar(
            x_positions + bar_width / 2,
            diagnostics_df["test_f1"],
            width=bar_width,
            label="Test F1",
        )

        plt.xticks(
            x_positions,
            diagnostics_df["model_name"],
            rotation=25,
            ha="right",
        )

        plt.title("Health Risk Model Fit: Train vs Test F1-Score")
        plt.xlabel("Model")
        plt.ylabel("F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            DIAGNOSTIC_FIGURE_DIR / "health_risk_train_test_f1_comparison.png",
            dpi=300,
        )

        plt.close()

    def plot_learning_curve(
        self,
        model: Pipeline,
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Plot learning curve for the best health risk model.

        Learning curve interpretation:
        - High train score and low validation score means overfitting.
        - Both low scores mean underfitting.
        - Close train and validation scores with good performance means good fit.
        """

        print(f"Generating learning curve for best model: {model_name}")

        X_curve, y_curve = sample_for_curve(
            X=X,
            y=y,
            max_rows=8000,
            random_state=self.random_state,
        )

        train_sizes, train_scores, validation_scores = learning_curve(
            estimator=model,
            X=X_curve,
            y=y_curve,
            cv=5,
            scoring="f1",
            train_sizes=np.linspace(0.2, 1.0, 5),
            n_jobs=-1,
        )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)

        validation_mean = validation_scores.mean(axis=1)
        validation_std = validation_scores.std(axis=1)

        plt.figure(figsize=(8, 6))

        plt.plot(
            train_sizes,
            train_mean,
            marker="o",
            label="Training F1",
        )

        plt.plot(
            train_sizes,
            validation_mean,
            marker="o",
            label="Validation F1",
        )

        plt.fill_between(
            train_sizes,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.2,
        )

        plt.fill_between(
            train_sizes,
            validation_mean - validation_std,
            validation_mean + validation_std,
            alpha=0.2,
        )

        plt.title(f"Learning Curve - {model_name}")
        plt.xlabel("Training Set Size")
        plt.ylabel("F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            DIAGNOSTIC_FIGURE_DIR / "health_risk_learning_curve_best_model.png",
            dpi=300,
        )

        plt.close()

        learning_curve_df = pd.DataFrame({
            "train_size": train_sizes,
            "train_f1_mean": train_mean.round(4),
            "train_f1_std": train_std.round(4),
            "validation_f1_mean": validation_mean.round(4),
            "validation_f1_std": validation_std.round(4),
        })

        learning_curve_df.to_csv(
            DIAGNOSTIC_REPORT_DIR / "health_risk_learning_curve_values.csv",
            index=False,
        )

    def plot_random_forest_validation_curve(
        self,
        preprocessor,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Plot validation curve for Random Forest max_depth.

        This checks whether tree depth causes underfitting or overfitting.
        """

        print("Generating validation curve for Random Forest max_depth...")

        X_curve, y_curve = sample_for_curve(
            X=X,
            y=y,
            max_rows=8000,
            random_state=self.random_state,
        )

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        class_weight="balanced",
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        param_range = [3, 5, 8, 12, 16, 20]

        train_scores, validation_scores = validation_curve(
            estimator=model,
            X=X_curve,
            y=y_curve,
            param_name="classifier__max_depth",
            param_range=param_range,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )

        train_mean = train_scores.mean(axis=1)
        validation_mean = validation_scores.mean(axis=1)

        plt.figure(figsize=(8, 6))

        plt.plot(
            param_range,
            train_mean,
            marker="o",
            label="Training F1",
        )

        plt.plot(
            param_range,
            validation_mean,
            marker="o",
            label="Validation F1",
        )

        plt.title("Validation Curve - Random Forest max_depth")
        plt.xlabel("max_depth")
        plt.ylabel("F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            DIAGNOSTIC_FIGURE_DIR / "health_risk_validation_curve_random_forest_depth.png",
            dpi=300,
        )

        plt.close()

        validation_df = pd.DataFrame({
            "max_depth": param_range,
            "train_f1_mean": train_mean.round(4),
            "validation_f1_mean": validation_mean.round(4),
        })

        validation_df.to_csv(
            DIAGNOSTIC_REPORT_DIR / "health_risk_validation_curve_random_forest_depth.csv",
            index=False,
        )

    def plot_gradient_boosting_validation_curve(
        self,
        preprocessor,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Plot validation curve for Gradient Boosting learning_rate.

        This checks whether the boosting model is learning too slowly,
        too aggressively, or with an appropriate learning rate.
        """

        print("Generating validation curve for Gradient Boosting learning_rate...")

        X_curve, y_curve = sample_for_curve(
            X=X,
            y=y,
            max_rows=8000,
            random_state=self.random_state,
        )

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        max_depth=3,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

        param_range = [0.01, 0.03, 0.05, 0.1, 0.2]

        train_scores, validation_scores = validation_curve(
            estimator=model,
            X=X_curve,
            y=y_curve,
            param_name="classifier__learning_rate",
            param_range=param_range,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )

        train_mean = train_scores.mean(axis=1)
        validation_mean = validation_scores.mean(axis=1)

        plt.figure(figsize=(8, 6))

        plt.plot(
            param_range,
            train_mean,
            marker="o",
            label="Training F1",
        )

        plt.plot(
            param_range,
            validation_mean,
            marker="o",
            label="Validation F1",
        )

        plt.title("Validation Curve - Gradient Boosting learning_rate")
        plt.xlabel("learning_rate")
        plt.ylabel("F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            DIAGNOSTIC_FIGURE_DIR / "health_risk_validation_curve_gradient_boosting_learning_rate.png",
            dpi=300,
        )

        plt.close()

        validation_df = pd.DataFrame({
            "learning_rate": param_range,
            "train_f1_mean": train_mean.round(4),
            "validation_f1_mean": validation_mean.round(4),
        })

        validation_df.to_csv(
            DIAGNOSTIC_REPORT_DIR / "health_risk_validation_curve_gradient_boosting_learning_rate.csv",
            index=False,
        )

    # --------------------------------------------------------
    # MULTI-OUTPUT MODEL DIAGNOSTICS
    # --------------------------------------------------------

    def run_multi_output_diagnostics(self) -> pd.DataFrame:
        """
        Run diagnostics for multi-output health outcome models.

        Targets:
        - headache
        - fatigue
        - mild_illness
        """

        print_section("Multi-Output Model Diagnostics")

        builder = MultiOutputHealthModelBuilder(
            random_state=self.random_state,
            test_size=self.test_size,
        )

        df = builder.load_dataset_from_mysql()

        X, y, numeric_features, categorical_features, _ = builder.prepare_model_data(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        preprocessor = builder.build_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        models = builder.build_models(preprocessor)

        overall_results = []
        target_results = []

        for model_name, model in models.items():
            print(f"Running diagnostics for: {model_name}")

            model.fit(X_train, y_train)

            overall_metrics, target_metrics = builder.evaluate_multi_output_model(
                model=model,
                model_name=model_name,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )

            # Reclassify fit status using same project-wide rule.
            overall_metrics["fit_status"] = classify_fit_status(
                train_f1=overall_metrics["train_mean_f1"],
                test_f1=overall_metrics["test_mean_f1"],
            )

            overall_results.append(overall_metrics)
            target_results.append(target_metrics)

        overall_diagnostics = pd.DataFrame(overall_results)

        overall_diagnostics = (
            overall_diagnostics
            .sort_values("test_mean_f1", ascending=False)
            .reset_index(drop=True)
        )

        target_diagnostics = pd.concat(target_results, ignore_index=True)

        overall_diagnostics.to_csv(
            DIAGNOSTIC_REPORT_DIR / "multi_output_fit_diagnostics.csv",
            index=False,
        )

        target_diagnostics.to_csv(
            DIAGNOSTIC_REPORT_DIR / "multi_output_target_fit_metrics.csv",
            index=False,
        )

        print_table(
            "Multi-Output Fit Diagnostics",
            overall_diagnostics,
            max_rows=10,
        )

        print_table(
            "Multi-Output Target Metrics",
            target_diagnostics,
            max_rows=20,
        )

        self.plot_multi_output_train_test_f1(overall_diagnostics)

        return overall_diagnostics

    def plot_multi_output_train_test_f1(
        self,
        diagnostics_df: pd.DataFrame,
    ) -> None:
        """
        Plot train vs test mean F1-score for multi-output models.
        """

        x_positions = np.arange(len(diagnostics_df))
        bar_width = 0.35

        plt.figure(figsize=(10, 6))

        plt.bar(
            x_positions - bar_width / 2,
            diagnostics_df["train_mean_f1"],
            width=bar_width,
            label="Train Mean F1",
        )

        plt.bar(
            x_positions + bar_width / 2,
            diagnostics_df["test_mean_f1"],
            width=bar_width,
            label="Test Mean F1",
        )

        plt.xticks(
            x_positions,
            diagnostics_df["model_name"],
            rotation=25,
            ha="right",
        )

        plt.title("Multi-Output Model Fit: Train vs Test Mean F1")
        plt.xlabel("Model")
        plt.ylabel("Mean F1-Score")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            DIAGNOSTIC_FIGURE_DIR / "multi_output_train_test_mean_f1_comparison.png",
            dpi=300,
        )

        plt.close()

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def save_diagnostics_summary(
        self,
        health_diagnostics: pd.DataFrame,
        multi_output_diagnostics: pd.DataFrame,
    ) -> None:
        """
        Save model diagnostics summary as a Markdown file.

        This can be copied directly into the final report.
        """

        summary_path = DIAGNOSTIC_REPORT_DIR / "model_diagnostics_summary.md"

        best_health_model = (
            health_diagnostics.iloc[0]["model_name"]
            if not health_diagnostics.empty
            else "Not available"
        )

        best_multi_output_model = (
            multi_output_diagnostics.iloc[0]["model_name"]
            if not multi_output_diagnostics.empty
            else "Not available"
        )

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Model Diagnostics and Fit Evaluation Summary\n\n")

            file.write("## Purpose\n\n")
            file.write(
                "Model diagnostics were conducted to evaluate whether the trained "
                "models were overfitting, underfitting, or generalizing well. "
                "This step supports the capstone requirement for diagnostics, "
                "model evaluation, and robustness assessment.\n\n"
            )

            file.write("## Methods Used\n\n")
            file.write("- Train vs test F1-score comparison\n")
            file.write("- Train/test performance gap analysis\n")
            file.write("- Five-fold cross-validation for health risk models\n")
            file.write("- Learning curve for the best health risk model\n")
            file.write("- Validation curve for Random Forest max_depth\n")
            file.write("- Validation curve for Gradient Boosting learning_rate\n")
            file.write("- Multi-output train vs test mean F1 comparison\n\n")

            file.write("## Health Risk Model Diagnostics\n\n")
            file.write(dataframe_to_markdown(health_diagnostics))

            file.write("\n## Multi-Output Model Diagnostics\n\n")
            file.write(dataframe_to_markdown(multi_output_diagnostics))

            file.write("\n## Best Models\n\n")
            file.write(f"- Best health risk model: {best_health_model}\n")
            file.write(f"- Best multi-output model: {best_multi_output_model}\n\n")

            file.write("## Interpretation\n\n")
            file.write(
                "Models with a large gap between training and testing F1-score "
                "may indicate overfitting. Models with low training and testing "
                "scores may indicate underfitting. Cross-validation results help "
                "assess whether model performance is stable across different folds. "
                "Learning curves and validation curves provide additional evidence "
                "about whether model complexity is appropriate.\n\n"
            )

            file.write("## Recommendation\n\n")
            file.write(
                "The final model should be selected not only by the highest test "
                "F1-score, but also by acceptable train/test gap, stable cross-validation "
                "performance, and clear interpretability for the capstone report and "
                "Power BI dashboard.\n"
            )

        print(f"Diagnostics summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN RUNNER
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run all model diagnostics.
        """

        print_section("Starting Model Diagnostics and Fit Evaluation")

        health_diagnostics = self.run_health_risk_diagnostics()

        multi_output_diagnostics = self.run_multi_output_diagnostics()

        self.save_diagnostics_summary(
            health_diagnostics=health_diagnostics,
            multi_output_diagnostics=multi_output_diagnostics,
        )

        print_section("Model Diagnostics Completed Successfully")
        print(f"Diagnostic reports saved to: {DIAGNOSTIC_REPORT_DIR}")
        print(f"Diagnostic figures saved to: {DIAGNOSTIC_FIGURE_DIR}")


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.models.model_diagnostics
    """

    runner = ModelDiagnosticsRunner()
    runner.run()


if __name__ == "__main__":
    main()