"""
Final Health Risk Model Diagnostics
-----------------------------------

This module evaluates model reliability and generalization for the final
health-risk prediction pipeline.

Diagnostics included:
- Cross-validation comparison
- Train vs test F1 gap
- Bootstrap confidence intervals
- Learning curve
- Validation curve
- Calibration curve
- ROC curve
- Confusion matrix
- Feature importance

Run from project root:
    python -m src.models.model_diagnostics
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    make_scorer,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    train_test_split,
    cross_validate,
    learning_curve,
    validation_curve,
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

DIAGNOSTIC_REPORT_DIR = PROJECT_ROOT / "reports" / "model_diagnostics"
DIAGNOSTIC_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "model_diagnostics"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "outputs"

DIAGNOSTIC_REPORT_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PROFESSIONAL CHART COLORS
# ============================================================

MODEL_COLORS = {
    "Gradient Boosting": "#D98C7C",      # dusty coral
    "Logistic Regression": "#6C8EBF",    # slate blue
    "AdaBoost": "#9B86BD",               # muted lavender
    "Random Forest": "#7DAA92",          # sage green
    "Decision Tree": "#D9B26F",          # soft gold
}

METRIC_COLORS = {
    "Accuracy": "#6C8EBF",
    "Precision": "#7DAA92",
    "Recall": "#D9B26F",
    "F1-Score": "#9B86BD",
    "ROC-AUC": "#D98C7C",
    "Train F1": "#6C8EBF",
    "Test F1": "#D98C7C",
    "Training F1": "#6C8EBF",
    "Validation F1": "#D98C7C",
}


def style_axis(ax, grid_axis: str = "y"):
    """
    Apply poster-friendly clean chart style.
    """

    ax.set_facecolor("#FCFCFC")

    if grid_axis == "y":
        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.25, color="#999999")
    elif grid_axis == "x":
        ax.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.25, color="#999999")
    else:
        ax.grid(linestyle="--", linewidth=0.8, alpha=0.25, color="#999999")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")

    ax.tick_params(axis="both", colors="#333333")


# ============================================================
# DIAGNOSTICS CLASS
# ============================================================

class HealthRiskModelDiagnostics:
    """
    Final diagnostic workflow for health-risk models.
    """

    def __init__(self, random_state: int = 42, n_splits: int = 3):
        self.random_state = random_state
        self.n_splits = n_splits

        self.builder = HealthRiskModelBuilder(random_state=random_state)

        self.df = None
        self.X = None
        self.y = None
        self.groups = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.models = {}
        self.trained_models = {}

        self.cv_name = None
        self.cv_results_df = None
        self.train_test_df = None
        self.bootstrap_df = None

        self.best_model_name = None
        self.best_model = None
        self.best_threshold = 0.50

    # ========================================================
    # DATA PREPARATION
    # ========================================================

    def prepare_dataset(self):
        """
        Prepare data using the same final model pipeline:
        - corrected SQL joined data
        - target creation
        - feature engineering
        - leakage-safe feature selection
        """

        print("\nPreparing final diagnostic dataset...")

        raw_df = self.builder.load_data()

        df = self.builder.create_target(raw_df)
        df = self.builder.add_feature_engineering(df)

        feature_columns = self.builder.select_features(df)

        X = df[feature_columns].copy()
        y = df[self.builder.target_column].copy()

        valid_mask = y.notna()

        X = X.loc[valid_mask].copy()
        y = y.loc[valid_mask].copy()
        df_valid = df.loc[valid_mask].copy()

        groups = self.builder.find_group_column(df_valid)

        self.df = df_valid
        self.X = X
        self.y = y
        self.groups = groups

        if groups is not None and groups.nunique(dropna=True) >= 4:
            print(f"\nUsing group-based train/test split by: {self.builder.group_column_used}")

            try:
                splitter = GroupShuffleSplit(
                    n_splits=1,
                    test_size=0.25,
                    random_state=self.random_state,
                )

                train_idx, test_idx = next(splitter.split(X, y, groups))

                self.X_train = X.iloc[train_idx].copy()
                self.X_test = X.iloc[test_idx].copy()
                self.y_train = y.iloc[train_idx].copy()
                self.y_test = y.iloc[test_idx].copy()

                if self.y_train.nunique() < 2 or self.y_test.nunique() < 2:
                    print("Group split created one-class data. Using stratified split.")
                    self.create_stratified_split()

            except Exception as error:
                print(f"Group split failed: {error}")
                print("Using stratified split.")
                self.create_stratified_split()

        else:
            print("\nNo valid group column found. Using stratified split.")
            self.create_stratified_split()

        # Store split in builder so its preprocessor can use correct feature settings
        self.builder.X_train = self.X_train
        self.builder.X_test = self.X_test
        self.builder.y_train = self.y_train
        self.builder.y_test = self.y_test

        # Build diagnostic model pipelines independently.
        # This avoids the old build_models(preprocessor) error.
        self.models = self.build_diagnostic_models()

        print("\nDiagnostic dataset ready.")
        print(f"Total records   : {len(self.X):,}")
        print(f"Training records: {len(self.X_train):,}")
        print(f"Test records    : {len(self.X_test):,}")
        print(f"Total features  : {len(self.builder.feature_columns)}")

        print("\nTarget distribution:")
        print(self.y.value_counts().sort_index())

    def create_stratified_split(self):
        """
        Create stratified train/test split.
        """

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.25,
            random_state=self.random_state,
            stratify=self.y,
        )

    # ========================================================
    # MODEL DEFINITIONS
    # ========================================================

    def build_diagnostic_models(self):
        """
        Build diagnostic model pipelines.

        Important:
        This does NOT call builder.build_models(preprocessor).
        It uses builder.build_preprocessor(X_train), then creates pipelines.
        """

        preprocessor = self.builder.build_preprocessor(self.X_train)

        model_definitions = {
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=20,
                subsample=0.85,
                random_state=self.random_state,
            ),

            "Logistic Regression": LogisticRegression(
                max_iter=4000,
                class_weight="balanced",
                C=1.0,
                random_state=self.random_state,
            ),

            "AdaBoost": AdaBoostClassifier(
                n_estimators=120,
                learning_rate=0.08,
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

            "Decision Tree": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                min_samples_split=40,
                class_weight="balanced",
                random_state=self.random_state,
            ),
        }

        models = {}

        for model_name, estimator in model_definitions.items():
            models[model_name] = Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("model", estimator),
                ]
            )

        return models

    # ========================================================
    # CROSS-VALIDATION SETUP
    # ========================================================

    def get_cv_strategy(self):
        """
        Return cross-validation strategy.
        """

        if self.groups is not None:
            unique_groups = self.groups.nunique(dropna=True)

            if unique_groups >= self.n_splits:
                self.cv_name = "GroupKFold"
                return GroupKFold(n_splits=self.n_splits), self.groups

        self.cv_name = "StratifiedKFold"

        return StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        ), None

    def get_stratified_cv_strategy(self):
        """
        Return stratified fallback.
        """

        self.cv_name = "StratifiedKFold"

        return StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        ), None

    # ========================================================
    # PREDICTION AND SCORING HELPERS
    # ========================================================

    def get_probability(self, model, X):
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

    def evaluate_predictions(self, y_true, y_prob, threshold: float):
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

    def balanced_score(self, result: dict):
        """
        Balanced score aligned with final model selection.
        """

        roc_auc = 0 if np.isnan(result["roc_auc"]) else result["roc_auc"]

        return (
            0.30 * result["accuracy"]
            + 0.30 * result["f1_score"]
            + 0.25 * result["recall"]
            + 0.15 * roc_auc
        )

    def find_best_threshold(self, y_true, y_prob):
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

    # ========================================================
    # CROSS-VALIDATION
    # ========================================================

    def run_cross_validation(self):
        """
        Run cross-validation for all models.
        """

        print("\nRunning cross-validation diagnostics...")

        scoring = {
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0),
            "f1": make_scorer(f1_score, zero_division=0),
            "roc_auc": "roc_auc",
        }

        cv, cv_groups = self.get_cv_strategy()

        rows = []

        for model_name, model in self.models.items():
            print(f"\nCross-validating: {model_name}")

            try:
                if cv_groups is not None:
                    scores = cross_validate(
                        model,
                        self.X,
                        self.y,
                        cv=cv,
                        groups=cv_groups,
                        scoring=scoring,
                        n_jobs=1,
                        error_score=np.nan,
                    )
                else:
                    scores = cross_validate(
                        model,
                        self.X,
                        self.y,
                        cv=cv,
                        scoring=scoring,
                        n_jobs=1,
                        error_score=np.nan,
                    )

            except Exception as error:
                print(f"{model_name} failed with {self.cv_name}: {error}")
                print("Using StratifiedKFold fallback.")

                fallback_cv, _ = self.get_stratified_cv_strategy()

                scores = cross_validate(
                    model,
                    self.X,
                    self.y,
                    cv=fallback_cv,
                    scoring=scoring,
                    n_jobs=1,
                    error_score=np.nan,
                )

            row = {
                "model_name": model_name,
                "cv_method": self.cv_name,

                "accuracy_mean": np.nanmean(scores["test_accuracy"]),
                "accuracy_std": np.nanstd(scores["test_accuracy"]),

                "precision_mean": np.nanmean(scores["test_precision"]),
                "precision_std": np.nanstd(scores["test_precision"]),

                "recall_mean": np.nanmean(scores["test_recall"]),
                "recall_std": np.nanstd(scores["test_recall"]),

                "f1_mean": np.nanmean(scores["test_f1"]),
                "f1_std": np.nanstd(scores["test_f1"]),

                "roc_auc_mean": np.nanmean(scores["test_roc_auc"]),
                "roc_auc_std": np.nanstd(scores["test_roc_auc"]),
            }

            row["diagnostic_score"] = (
                0.30 * row["accuracy_mean"]
                + 0.30 * row["f1_mean"]
                + 0.25 * row["recall_mean"]
                + 0.15 * row["roc_auc_mean"]
            )

            rows.append(row)

            print(
                f"{model_name} | "
                f"Accuracy: {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
                f"F1: {row['f1_mean']:.4f} ± {row['f1_std']:.4f} | "
                f"ROC-AUC: {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}"
            )

        results_df = pd.DataFrame(rows)
        results_df = results_df.sort_values(
            "diagnostic_score",
            ascending=False,
        ).reset_index(drop=True)

        self.cv_results_df = results_df

        output_path = DIAGNOSTIC_REPORT_DIR / "cross_validation_results.csv"
        results_df.to_csv(output_path, index=False)

        print(f"\nSaved cross-validation results: {output_path}")

        return results_df

    # ========================================================
    # TRAIN/TEST DIAGNOSTICS
    # ========================================================

    def run_train_test_diagnostics(self):
        """
        Evaluate train/test gap and select diagnostic best model.
        """

        print("\nRunning train/test diagnostics...")

        rows = []
        trained_models = {}

        for model_name, model in self.models.items():
            print(f"\nTraining diagnostic model: {model_name}")

            X_fit, X_val, y_fit, y_val = train_test_split(
                self.X_train,
                self.y_train,
                test_size=0.20,
                random_state=self.random_state,
                stratify=self.y_train,
            )

            model_for_threshold = clone(model)
            model_for_threshold.fit(X_fit, y_fit)

            val_prob = self.get_probability(model_for_threshold, X_val)
            best_threshold, threshold_df = self.find_best_threshold(y_val, val_prob)

            threshold_path = (
                DIAGNOSTIC_REPORT_DIR
                / f"diagnostic_thresholds_{model_name.lower().replace(' ', '_')}.csv"
            )
            threshold_df.to_csv(threshold_path, index=False)

            final_model = clone(model)
            final_model.fit(self.X_train, self.y_train)

            train_prob = self.get_probability(final_model, self.X_train)
            test_prob = self.get_probability(final_model, self.X_test)

            train_result = self.evaluate_predictions(
                self.y_train,
                train_prob,
                best_threshold,
            )

            test_result = self.evaluate_predictions(
                self.y_test,
                test_prob,
                best_threshold,
            )

            row = {
                "model_name": model_name,
                "threshold": best_threshold,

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

                "f1_gap": train_result["f1_score"] - test_result["f1_score"],
                "accuracy_gap": train_result["accuracy"] - test_result["accuracy"],
            }

            row["diagnostic_score"] = self.balanced_score(
                {
                    "accuracy": row["test_accuracy"],
                    "f1_score": row["test_f1"],
                    "recall": row["test_recall"],
                    "roc_auc": row["test_roc_auc"],
                }
            )

            rows.append(row)
            trained_models[model_name] = final_model

            print(
                f"{model_name} | "
                f"Threshold: {best_threshold:.2f} | "
                f"Test Accuracy: {row['test_accuracy']:.4f} | "
                f"Test F1: {row['test_f1']:.4f} | "
                f"F1 Gap: {row['f1_gap']:.4f}"
            )

        results_df = pd.DataFrame(rows)
        results_df = results_df.sort_values(
            "diagnostic_score",
            ascending=False,
        ).reset_index(drop=True)

        self.train_test_df = results_df

        self.best_model_name = results_df.iloc[0]["model_name"]
        self.best_threshold = float(results_df.iloc[0]["threshold"])
        self.best_model = trained_models[self.best_model_name]
        self.trained_models = trained_models

        output_path = DIAGNOSTIC_REPORT_DIR / "train_test_diagnostic_results.csv"
        results_df.to_csv(output_path, index=False)

        print(f"\nSaved train/test diagnostics: {output_path}")

        return results_df

    # ========================================================
    # BOOTSTRAP CONFIDENCE INTERVALS
    # ========================================================

    def run_bootstrap_confidence_intervals(self, n_bootstrap: int = 500):
        """
        Estimate confidence intervals for best diagnostic model.
        """

        print("\nRunning bootstrap confidence intervals...")

        y_prob = self.get_probability(self.best_model, self.X_test)
        y_true = self.y_test.to_numpy()

        rng = np.random.default_rng(self.random_state)

        rows = []

        for _ in range(n_bootstrap):
            sample_idx = rng.choice(
                np.arange(len(y_true)),
                size=len(y_true),
                replace=True,
            )

            sample_true = y_true[sample_idx]
            sample_prob = y_prob[sample_idx]

            if len(np.unique(sample_true)) < 2:
                continue

            result = self.evaluate_predictions(
                sample_true,
                sample_prob,
                self.best_threshold,
            )

            rows.append(result)

        bootstrap_df = pd.DataFrame(rows)
        self.bootstrap_df = bootstrap_df

        summary_rows = []

        for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            summary_rows.append(
                {
                    "model_name": self.best_model_name,
                    "metric": metric,
                    "mean": bootstrap_df[metric].mean(),
                    "lower_95": bootstrap_df[metric].quantile(0.025),
                    "upper_95": bootstrap_df[metric].quantile(0.975),
                }
            )

        summary_df = pd.DataFrame(summary_rows)

        bootstrap_path = DIAGNOSTIC_REPORT_DIR / "bootstrap_metric_samples.csv"
        summary_path = DIAGNOSTIC_REPORT_DIR / "bootstrap_confidence_intervals.csv"

        bootstrap_df.to_csv(bootstrap_path, index=False)
        summary_df.to_csv(summary_path, index=False)

        print(f"Saved bootstrap samples: {bootstrap_path}")
        print(f"Saved confidence intervals: {summary_path}")

        return summary_df

    # ========================================================
    # PLOTS
    # ========================================================

    def plot_cross_validation_comparison(self):
        """
        Plot cross-validation model comparison.
        """

        df = self.cv_results_df.copy().sort_values("diagnostic_score", ascending=False)

        metrics = [
            "accuracy_mean",
            "precision_mean",
            "recall_mean",
            "f1_mean",
            "roc_auc_mean",
        ]

        labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

        colors = [
            METRIC_COLORS["Accuracy"],
            METRIC_COLORS["Precision"],
            METRIC_COLORS["Recall"],
            METRIC_COLORS["F1-Score"],
            METRIC_COLORS["ROC-AUC"],
        ]

        x = np.arange(len(df))
        width = 0.15

        fig, ax = plt.subplots(figsize=(15, 7.5), facecolor="white")
        style_axis(ax)

        for i, metric in enumerate(metrics):
            bars = ax.bar(
                x + (i - 2) * width,
                df[metric] * 100,
                width,
                label=labels[i],
                color=colors[i],
                edgecolor="#555555",
                linewidth=0.7,
                alpha=0.95,
            )

            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#333333",
                )

        ax.set_title(
            "Cross-Validation Model Comparison",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_ylabel("Score (%)", fontsize=14, fontweight="bold", color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(df["model_name"], rotation=15, ha="right", fontsize=12)
        ax.set_ylim(0, 115)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=5,
            frameon=False,
            fontsize=12,
        )

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "cross_validation_model_comparison.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_cross_validation_model_comparison.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_train_test_f1_gap(self):
        """
        Plot train vs test F1-score.
        """

        df = self.train_test_df.copy().sort_values("diagnostic_score", ascending=False)

        x = np.arange(len(df))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 7), facecolor="white")
        style_axis(ax)

        train_bars = ax.bar(
            x - width / 2,
            df["train_f1"] * 100,
            width,
            label="Train F1",
            color=METRIC_COLORS["Train F1"],
            edgecolor="#555555",
            linewidth=0.7,
            alpha=0.95,
        )

        test_bars = ax.bar(
            x + width / 2,
            df["test_f1"] * 100,
            width,
            label="Test F1",
            color=METRIC_COLORS["Test F1"],
            edgecolor="#555555",
            linewidth=0.7,
            alpha=0.95,
        )

        ax.set_title(
            "Train vs Test F1-Score",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_ylabel("F1-Score (%)", fontsize=14, fontweight="bold", color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(df["model_name"], rotation=15, ha="right", fontsize=12)
        ax.set_ylim(0, 115)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=2,
            frameon=False,
            fontsize=12,
        )

        for bars in [train_bars, test_bars]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#333333",
                )

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "train_test_f1_comparison.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_train_test_f1_comparison.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_learning_curve(self):
        """
        Plot learning curve for best diagnostic model.
        """

        print("\nCreating learning curve...")

        cv, cv_groups = self.get_cv_strategy()
        train_sizes = np.linspace(0.2, 1.0, 5)

        try:
            if cv_groups is not None:
                train_sizes_abs, train_scores, val_scores = learning_curve(
                    self.best_model,
                    self.X,
                    self.y,
                    cv=cv,
                    groups=cv_groups,
                    scoring="f1",
                    train_sizes=train_sizes,
                    n_jobs=1,
                )
            else:
                train_sizes_abs, train_scores, val_scores = learning_curve(
                    self.best_model,
                    self.X,
                    self.y,
                    cv=cv,
                    scoring="f1",
                    train_sizes=train_sizes,
                    n_jobs=1,
                )

        except Exception as error:
            print(f"Learning curve failed with {self.cv_name}: {error}")
            print("Using StratifiedKFold fallback.")

            cv, _ = self.get_stratified_cv_strategy()

            train_sizes_abs, train_scores, val_scores = learning_curve(
                self.best_model,
                self.X,
                self.y,
                cv=cv,
                scoring="f1",
                train_sizes=train_sizes,
                n_jobs=1,
            )

        train_mean = np.nanmean(train_scores, axis=1)
        train_std = np.nanstd(train_scores, axis=1)
        val_mean = np.nanmean(val_scores, axis=1)
        val_std = np.nanstd(val_scores, axis=1)

        learning_df = pd.DataFrame(
            {
                "train_size": train_sizes_abs,
                "train_f1_mean": train_mean,
                "train_f1_std": train_std,
                "validation_f1_mean": val_mean,
                "validation_f1_std": val_std,
            }
        )

        learning_path = DIAGNOSTIC_REPORT_DIR / "learning_curve_results.csv"
        learning_df.to_csv(learning_path, index=False)

        fig, ax = plt.subplots(figsize=(10, 7), facecolor="white")
        style_axis(ax)

        ax.plot(
            train_sizes_abs,
            train_mean * 100,
            marker="o",
            linewidth=2.5,
            color=METRIC_COLORS["Training F1"],
            label="Training F1",
        )

        ax.fill_between(
            train_sizes_abs,
            (train_mean - train_std) * 100,
            (train_mean + train_std) * 100,
            color=METRIC_COLORS["Training F1"],
            alpha=0.15,
        )

        ax.plot(
            train_sizes_abs,
            val_mean * 100,
            marker="o",
            linewidth=2.5,
            color=METRIC_COLORS["Validation F1"],
            label="Validation F1",
        )

        ax.fill_between(
            train_sizes_abs,
            (val_mean - val_std) * 100,
            (val_mean + val_std) * 100,
            color=METRIC_COLORS["Validation F1"],
            alpha=0.15,
        )

        ax.set_title(
            f"Learning Curve - {self.best_model_name}",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_xlabel("Training Records", fontsize=14, fontweight="bold")
        ax.set_ylabel("F1-Score (%)", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 115)

        ax.legend(frameon=False, fontsize=12)

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "learning_curve_best_model.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_learning_curve_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved learning curve data: {learning_path}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_validation_curve(self):
        """
        Plot validation curve for Logistic Regression C.
        """

        print("\nCreating validation curve...")

        model = self.models.get("Logistic Regression")

        if model is None:
            print("Logistic Regression model not available.")
            return

        param_range = np.array(
            [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5, 10, 20]
        )

        cv, cv_groups = self.get_cv_strategy()

        try:
            if cv_groups is not None:
                train_scores, val_scores = validation_curve(
                    model,
                    self.X,
                    self.y,
                    param_name="model__C",
                    param_range=param_range,
                    cv=cv,
                    groups=cv_groups,
                    scoring="f1",
                    n_jobs=1,
                )
            else:
                train_scores, val_scores = validation_curve(
                    model,
                    self.X,
                    self.y,
                    param_name="model__C",
                    param_range=param_range,
                    cv=cv,
                    scoring="f1",
                    n_jobs=1,
                )

        except Exception as error:
            print(f"Validation curve failed with {self.cv_name}: {error}")
            print("Using StratifiedKFold fallback.")

            cv, _ = self.get_stratified_cv_strategy()

            train_scores, val_scores = validation_curve(
                model,
                self.X,
                self.y,
                param_name="model__C",
                param_range=param_range,
                cv=cv,
                scoring="f1",
                n_jobs=1,
            )

        train_mean = np.nanmean(train_scores, axis=1)
        train_std = np.nanstd(train_scores, axis=1)
        val_mean = np.nanmean(val_scores, axis=1)
        val_std = np.nanstd(val_scores, axis=1)

        validation_df = pd.DataFrame(
            {
                "C": param_range,
                "train_f1_mean": train_mean,
                "train_f1_std": train_std,
                "validation_f1_mean": val_mean,
                "validation_f1_std": val_std,
            }
        )

        validation_path = DIAGNOSTIC_REPORT_DIR / "validation_curve_logistic_regression_c.csv"
        validation_df.to_csv(validation_path, index=False)

        fig, ax = plt.subplots(figsize=(10, 7), facecolor="white")
        style_axis(ax)

        ax.semilogx(
            param_range,
            train_mean * 100,
            marker="o",
            linewidth=2.5,
            color=METRIC_COLORS["Training F1"],
            label="Training F1",
        )

        ax.fill_between(
            param_range,
            (train_mean - train_std) * 100,
            (train_mean + train_std) * 100,
            color=METRIC_COLORS["Training F1"],
            alpha=0.15,
        )

        ax.semilogx(
            param_range,
            val_mean * 100,
            marker="o",
            linewidth=2.5,
            color=METRIC_COLORS["Validation F1"],
            label="Validation F1",
        )

        ax.fill_between(
            param_range,
            (val_mean - val_std) * 100,
            (val_mean + val_std) * 100,
            color=METRIC_COLORS["Validation F1"],
            alpha=0.15,
        )

        ax.set_title(
            "Validation Curve - Logistic Regression C",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_xlabel("C Value", fontsize=14, fontweight="bold")
        ax.set_ylabel("F1-Score (%)", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.legend(frameon=False, fontsize=12)

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "validation_curve_logistic_regression_c.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_validation_curve_logistic_regression_c.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved validation curve data: {validation_path}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_calibration_curve(self):
        """
        Plot calibration curve for best diagnostic model.
        """

        print("\nCreating calibration curve...")

        y_prob = self.get_probability(self.best_model, self.X_test)

        prob_true, prob_pred = calibration_curve(
            self.y_test,
            y_prob,
            n_bins=10,
            strategy="quantile",
        )

        calibration_df = pd.DataFrame(
            {
                "mean_predicted_probability": prob_pred,
                "observed_high_risk_rate": prob_true,
            }
        )

        calibration_path = DIAGNOSTIC_REPORT_DIR / "calibration_curve_results.csv"
        calibration_df.to_csv(calibration_path, index=False)

        fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
        style_axis(ax)

        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            linewidth=2.5,
            color=MODEL_COLORS.get(self.best_model_name, "#D98C7C"),
            label=self.best_model_name,
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.5,
            color="#777777",
            label="Perfect calibration",
        )

        ax.set_title(
            f"Calibration Curve - {self.best_model_name}",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_xlabel("Mean Predicted Probability", fontsize=13, fontweight="bold")
        ax.set_ylabel("Observed High-Risk Rate", fontsize=13, fontweight="bold")
        ax.legend(frameon=False, fontsize=12)

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "calibration_curve_best_model.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_calibration_curve_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved calibration data: {calibration_path}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_roc_curve_best_model(self):
        """
        Plot ROC curve for best diagnostic model.
        """

        y_prob = self.get_probability(self.best_model, self.X_test)

        fpr, tpr, thresholds = roc_curve(self.y_test, y_prob)
        auc_value = roc_auc_score(self.y_test, y_prob)

        roc_df = pd.DataFrame(
            {
                "false_positive_rate": fpr,
                "true_positive_rate": tpr,
                "threshold": thresholds,
            }
        )

        roc_path = DIAGNOSTIC_REPORT_DIR / "roc_curve_best_model.csv"
        roc_df.to_csv(roc_path, index=False)

        fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
        style_axis(ax)

        ax.plot(
            fpr,
            tpr,
            linewidth=2.8,
            color=MODEL_COLORS.get(self.best_model_name, "#6C8EBF"),
            label=f"{self.best_model_name} (AUC={auc_value:.3f})",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.5,
            color="#777777",
            label="Random baseline",
        )

        ax.set_title(
            f"ROC Curve - {self.best_model_name}",
            fontsize=22,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")
        ax.legend(frameon=False, fontsize=12, loc="lower right")

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "roc_curve_best_model.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_roc_curve_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved ROC data: {roc_path}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    def plot_confusion_matrix_best_model(self):
        """
        Plot confusion matrix for best diagnostic model.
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

        fig, ax = plt.subplots(figsize=(8.5, 7), facecolor="white")
        ax.set_facecolor("#FCFCFC")

        image = ax.imshow(matrix, cmap="Blues")

        ax.set_title(
            f"Confusion Matrix - {self.best_model_name}\n"
            f"Accuracy: {accuracy * 100:.2f}% | Errors: {wrong:,} / {total:,}",
            fontsize=18,
            fontweight="bold",
            color="#222222",
            pad=20,
        )

        ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold", labelpad=10)
        ax.set_ylabel("Actual Label", fontsize=13, fontweight="bold", labelpad=10)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(labels, fontsize=12, fontweight="bold", color="#333333")
        ax.set_yticklabels(labels, fontsize=12, fontweight="bold", color="#333333")

        threshold_value = matrix.max() / 2

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                cell_value = matrix[row, col]
                cell_percent = percentages[row, col]

                text_color = "white" if cell_value > threshold_value else "#222222"

                ax.text(
                    col,
                    row,
                    f"{cell_value:,}\n({cell_percent:.2f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=16,
                    fontweight="bold",
                )

        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=11, colors="#333333")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#BBBBBB")
        ax.spines["bottom"].set_color("#BBBBBB")

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "confusion_matrix_best_model.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_confusion_matrix_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

        report = classification_report(
            self.y_test,
            y_pred,
            target_names=["Not High Risk", "High Risk"],
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).transpose()
        report_path = DIAGNOSTIC_REPORT_DIR / "classification_report_best_model.csv"
        report_df.to_csv(report_path)

        print(f"Saved classification report: {report_path}")

    def plot_feature_importance_best_model(self):
        """
        Plot feature importance for best diagnostic model.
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
        else:
            coef_values = estimator.coef_

            if coef_values.ndim > 1:
                coef_values = coef_values[0]

            importance_values = np.abs(coef_values)
            importance_label = "Absolute Coefficient Importance"

        length = min(len(feature_names), len(importance_values))

        importance_df = pd.DataFrame(
            {
                "feature": feature_names[:length],
                "importance": importance_values[:length],
            }
        ).sort_values("importance", ascending=False)

        importance_path = DIAGNOSTIC_REPORT_DIR / "feature_importance_best_model.csv"
        importance_df.to_csv(importance_path, index=False)

        top_features = importance_df.head(15).sort_values("importance", ascending=True)

        fig, ax = plt.subplots(figsize=(11, 8.5), facecolor="white")
        style_axis(ax, grid_axis="x")

        bars = ax.barh(
            top_features["feature"],
            top_features["importance"],
            color="#6C8EBF",
            edgecolor="#555555",
            linewidth=0.7,
            alpha=0.95,
        )

        ax.set_title(
            f"Top Health Risk Predictors - {self.best_model_name}",
            fontsize=20,
            fontweight="bold",
            color="#222222",
            pad=18,
        )

        ax.set_xlabel(importance_label, fontsize=13, fontweight="bold")
        ax.set_ylabel("Feature", fontsize=13, fontweight="bold")

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.3f}",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#333333",
            )

        plt.tight_layout()

        output_path = DIAGNOSTIC_FIGURE_DIR / "feature_importance_best_model.png"
        poster_path = DIAGNOSTIC_FIGURE_DIR / "poster_feature_importance_best_model.png"

        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(poster_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Saved feature importance data: {importance_path}")
        print(f"Saved: {output_path}")
        print(f"Saved: {poster_path}")

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    def save_best_model(self):
        """
        Save diagnostic best model.
        """

        model_path = MODEL_OUTPUT_DIR / "diagnostic_best_health_risk_model.joblib"

        joblib.dump(
            {
                "model": self.best_model,
                "threshold": self.best_threshold,
                "model_name": self.best_model_name,
                "feature_columns": self.builder.feature_columns,
                "target_type": "current_health_risk",
                "diagnostic_method": "cross_validation_train_test_gap_bootstrap",
            },
            model_path,
        )

        print(f"Saved diagnostic best model: {model_path}")

    def create_summary_report(self, bootstrap_ci_df: pd.DataFrame):
        """
        Create markdown diagnostic summary.
        """

        cv_best = self.cv_results_df.iloc[0]
        test_best = self.train_test_df.iloc[0]

        ci_lines = []

        for _, row in bootstrap_ci_df.iterrows():
            ci_lines.append(
                f"| {row['metric']} | "
                f"{row['mean'] * 100:.2f}% | "
                f"{row['lower_95'] * 100:.2f}% | "
                f"{row['upper_95'] * 100:.2f}% |"
            )

        ci_table = "\n".join(ci_lines)

        summary = f"""
# Health Risk Model Diagnostics Summary

## Purpose

This diagnostic analysis evaluates whether the health-risk classification model is stable and generalizes beyond one train/test split.

## Cross-Validation Method

Cross-validation method used: **{self.cv_name}**

## Best Cross-Validation Model

Best model by cross-validation: **{cv_best["model_name"]}**

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | {cv_best["accuracy_mean"] * 100:.2f}% | {cv_best["accuracy_std"] * 100:.2f}% |
| Precision | {cv_best["precision_mean"] * 100:.2f}% | {cv_best["precision_std"] * 100:.2f}% |
| Recall | {cv_best["recall_mean"] * 100:.2f}% | {cv_best["recall_std"] * 100:.2f}% |
| F1-Score | {cv_best["f1_mean"] * 100:.2f}% | {cv_best["f1_std"] * 100:.2f}% |
| ROC-AUC | {cv_best["roc_auc_mean"] * 100:.2f}% | {cv_best["roc_auc_std"] * 100:.2f}% |

## Best Train/Test Diagnostic Model

Best diagnostic model: **{test_best["model_name"]}**

| Metric | Score |
|---|---:|
| Threshold | {test_best["threshold"]:.2f} |
| Accuracy | {test_best["test_accuracy"] * 100:.2f}% |
| Precision | {test_best["test_precision"] * 100:.2f}% |
| Recall | {test_best["test_recall"] * 100:.2f}% |
| F1-Score | {test_best["test_f1"] * 100:.2f}% |
| ROC-AUC | {test_best["test_roc_auc"] * 100:.2f}% |
| Train-Test F1 Gap | {test_best["f1_gap"]:.4f} |

## Bootstrap 95% Confidence Intervals

| Metric | Mean | Lower 95% | Upper 95% |
|---|---:|---:|---:|
{ci_table}

## Interpretation

Diagnostics were used to check model reliability, generalization, and overfitting.

A small train-test F1 gap indicates better generalization. A large gap indicates overfitting and should be discussed in the poster/report.

## Diagnostic Outputs

- Cross-validation comparison
- Train vs test F1 comparison
- Bootstrap confidence intervals
- Learning curve
- Validation curve
- Calibration curve
- ROC curve
- Confusion matrix
- Feature importance
"""

        summary_path = DIAGNOSTIC_REPORT_DIR / "model_diagnostics_summary.md"
        summary_path.write_text(summary, encoding="utf-8")

        print(f"Saved diagnostics summary: {summary_path}")

    def print_final_summary(self):
        """
        Print final diagnostics summary.
        """

        test_best = self.train_test_df.iloc[0]
        cv_best = self.cv_results_df.iloc[0]

        print("\n" + "=" * 80)
        print("MODEL DIAGNOSTICS FINAL SUMMARY")
        print("=" * 80)

        print("\nCross-Validation Best Model:")
        print(f"Model    : {cv_best['model_name']}")
        print(f"Method   : {cv_best['cv_method']}")
        print(f"Accuracy : {cv_best['accuracy_mean'] * 100:.2f}% ± {cv_best['accuracy_std'] * 100:.2f}%")
        print(f"F1-Score : {cv_best['f1_mean'] * 100:.2f}% ± {cv_best['f1_std'] * 100:.2f}%")
        print(f"ROC-AUC  : {cv_best['roc_auc_mean'] * 100:.2f}% ± {cv_best['roc_auc_std'] * 100:.2f}%")

        print("\nTrain/Test Best Model:")
        print(f"Model     : {test_best['model_name']}")
        print(f"Threshold : {test_best['threshold']:.2f}")
        print(f"Accuracy  : {test_best['test_accuracy'] * 100:.2f}%")
        print(f"Precision : {test_best['test_precision'] * 100:.2f}%")
        print(f"Recall    : {test_best['test_recall'] * 100:.2f}%")
        print(f"F1-Score  : {test_best['test_f1'] * 100:.2f}%")
        print(f"ROC-AUC   : {test_best['test_roc_auc'] * 100:.2f}%")
        print(f"F1 Gap    : {test_best['f1_gap']:.4f}")

        print("\nFull Train/Test Diagnostic Comparison:")
        print(
            self.train_test_df[
                [
                    "model_name",
                    "threshold",
                    "test_accuracy",
                    "test_precision",
                    "test_recall",
                    "test_f1",
                    "test_roc_auc",
                    "f1_gap",
                ]
            ].to_string(index=False)
        )

        print("=" * 80 + "\n")

    # ========================================================
    # MAIN WORKFLOW
    # ========================================================

    def run(self):
        """
        Run full diagnostics workflow.
        """

        print("\nStarting final health-risk model diagnostics...\n")

        self.prepare_dataset()

        self.run_cross_validation()
        self.run_train_test_diagnostics()

        bootstrap_ci_df = self.run_bootstrap_confidence_intervals(n_bootstrap=500)

        self.plot_cross_validation_comparison()
        self.plot_train_test_f1_gap()
        self.plot_learning_curve()
        self.plot_validation_curve()
        self.plot_calibration_curve()
        self.plot_roc_curve_best_model()
        self.plot_confusion_matrix_best_model()
        self.plot_feature_importance_best_model()

        self.save_best_model()
        self.create_summary_report(bootstrap_ci_df)
        self.print_final_summary()

        print("Final health-risk model diagnostics completed successfully.")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    diagnostics = HealthRiskModelDiagnostics()
    diagnostics.run()