"""
Model Comparison Visuals
------------------------

This file creates poster-style charts for:

1. Main health risk model results
2. Tuned health risk model results
3. Before tuning vs after tuning comparison
4. All metrics in one colorful grouped bar chart

Run from project root:
    python -m src.analysis.model_comparison_visuals
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAIN_MODEL_RESULTS = PROJECT_ROOT / "reports" / "models" / "health_risk_model_comparison.csv"
TUNED_MODEL_RESULTS = PROJECT_ROOT / "reports" / "model_tuning" / "tuned_health_risk_model_comparison.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "model_comparison_visuals"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class ModelComparisonVisuals:
    """
    Builds easy-to-understand model comparison charts.
    """

    def __init__(self):
        self.main_df = None
        self.tuned_df = None

        self.metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]

        self.metric_labels = {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
        }

        self.metric_colors = {
            "accuracy": "#1d3557",
            "precision": "#457b9d",
            "recall": "#2a9d8f",
            "f1_score": "#f4a261",
            "roc_auc": "#d62828",
        }

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_results(self):
        """
        Load main model and tuned model comparison CSV files.
        """

        if not MAIN_MODEL_RESULTS.exists():
            raise FileNotFoundError(
                f"Main model result file not found: {MAIN_MODEL_RESULTS}"
            )

        self.main_df = pd.read_csv(MAIN_MODEL_RESULTS)
        print(f"\nLoaded main model results: {MAIN_MODEL_RESULTS}")

        if TUNED_MODEL_RESULTS.exists():
            self.tuned_df = pd.read_csv(TUNED_MODEL_RESULTS)
            print(f"Loaded tuned model results: {TUNED_MODEL_RESULTS}")
        else:
            print(f"Tuned model result file not found: {TUNED_MODEL_RESULTS}")
            self.tuned_df = None

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def normalize_main_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make main model result columns consistent.
        """

        df = df.copy()

        rename_map = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1_score": "f1_score",
            "roc_auc": "roc_auc",
            "threshold": "threshold",
        }

        df = df.rename(columns=rename_map)
        return df

    def normalize_tuned_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make tuned model result columns consistent with main model results.
        """

        df = df.copy()

        rename_map = {
            "test_accuracy": "accuracy",
            "test_precision": "precision",
            "test_recall": "recall",
            "test_f1": "f1_score",
            "test_roc_auc": "roc_auc",
            "best_threshold": "threshold",
        }

        df = df.rename(columns=rename_map)
        return df

    def get_metric_label(self, metric_col: str) -> str:
        """
        Convert metric column name to display label.
        """

        return self.metric_labels.get(metric_col, metric_col)

    def save_plot(self, filename: str):
        """
        Save current figure.
        """

        output_path = OUTPUT_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {output_path}")

    def prepare_before_after_df(self, metric_col: str) -> pd.DataFrame:
        """
        Prepare merged before-vs-after DataFrame for one metric.
        """

        if self.tuned_df is None:
            raise ValueError("Tuned result file is missing.")

        main_df = self.normalize_main_columns(self.main_df)
        tuned_df = self.normalize_tuned_columns(self.tuned_df)

        needed_cols = ["model_name", metric_col]

        for col in needed_cols:
            if col not in main_df.columns:
                raise ValueError(f"Missing main model column: {col}")
            if col not in tuned_df.columns:
                raise ValueError(f"Missing tuned model column: {col}")

        compare_df = main_df[needed_cols].merge(
            tuned_df[needed_cols],
            on="model_name",
            how="inner",
            suffixes=("_before_tuning", "_after_tuning"),
        )

        if compare_df.empty:
            raise ValueError("No matching models found between main and tuned results.")

        compare_df["difference"] = (
            compare_df[f"{metric_col}_after_tuning"]
            - compare_df[f"{metric_col}_before_tuning"]
        )

        compare_df = compare_df.sort_values(
            f"{metric_col}_after_tuning",
            ascending=False,
        )

        return compare_df

    # ------------------------------------------------------------------
    # Single metric chart
    # ------------------------------------------------------------------

    def plot_single_result_styled(
        self,
        df: pd.DataFrame,
        metric_col: str,
        title: str,
        filename: str,
    ):
        """
        Create one poster-style horizontal bar chart.
        """

        df = df.copy()

        if metric_col not in df.columns:
            print(f"Skipping chart. Missing column: {metric_col}")
            return

        metric_label = self.get_metric_label(metric_col)
        chart_df = df.sort_values(metric_col, ascending=True).copy()

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("white")

        colors = plt.cm.Blues(np.linspace(0.30, 0.90, len(chart_df)))

        bars = ax.barh(
            chart_df["model_name"],
            chart_df[metric_col],
            color=colors,
            edgecolor="none",
            height=0.72,
        )

        ax.set_title(title, fontsize=18, fontweight="bold", pad=15)
        ax.set_xlabel(metric_label, fontsize=13)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=0.25)

        ax.tick_params(axis="y", labelsize=12)
        ax.tick_params(axis="x", labelsize=11)

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.3f}",
                va="center",
                ha="left",
                fontsize=11,
                fontweight="bold",
            )

        plt.tight_layout()
        self.save_plot(filename)

    # ------------------------------------------------------------------
    # Before vs after tuning vertical chart
    # ------------------------------------------------------------------

    def plot_before_after_tuning(
        self,
        metric_col: str,
        title: str,
        filename: str,
    ):
        """
        Create before-vs-after tuning chart for one metric as a vertical bar chart.
        Score labels are horizontal above each bar.
        """

        compare_df = self.prepare_before_after_df(metric_col)
        metric_label = self.get_metric_label(metric_col)

        model_names = compare_df["model_name"].tolist()

        before_values = compare_df[f"{metric_col}_before_tuning"].tolist()
        after_values = compare_df[f"{metric_col}_after_tuning"].tolist()

        x = np.arange(len(model_names))
        width = 0.36

        fig, ax = plt.subplots(figsize=(13, 7))
        fig.patch.set_facecolor("white")

        before_bars = ax.bar(
            x - width / 2,
            before_values,
            width,
            label="Before Tuning",
            color="#a8dadc",
        )

        after_bars = ax.bar(
            x + width / 2,
            after_values,
            width,
            label="After Tuning",
            color="#1d3557",
        )

        ax.set_title(
            title,
            fontsize=22,
            fontweight="bold",
            pad=22,
        )

        ax.set_ylabel(metric_label, fontsize=14)
        ax.set_ylim(0, 1.12)

        ax.set_xticks(x)
        ax.set_xticklabels(
            model_names,
            rotation=20,
            ha="right",
            fontsize=12,
        )

        ax.legend(
            loc="upper left",
            ncol=2,
            fontsize=12,
            frameon=True,
        )

        ax.grid(axis="y", alpha=0.25)

        # Horizontal score labels above bars
        for bars in [before_bars, after_bars]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.015,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                    rotation=0,
                )

        fig.text(
            0.5,
            0.025,
            "This chart compares model performance before and after hyperparameter tuning.",
            ha="center",
            fontsize=11,
            style="italic",
        )

        plt.tight_layout(rect=[0, 0.06, 1, 0.96])
        self.save_plot(filename)

    # ------------------------------------------------------------------
    # All metrics colorful grouped bar chart
    # ------------------------------------------------------------------

    def plot_all_metrics_single_barchart(
        self,
        df: pd.DataFrame,
        title: str,
        filename: str,
    ):
        """
        Create one colorful grouped bar chart comparing all metrics.
        Score labels are horizontal above each bar.
        """

        df = df.copy()

        available_metrics = [
            metric for metric in self.metrics
            if metric in df.columns
        ]

        if not available_metrics:
            print("Skipping all-metrics chart because no metric columns were found.")
            return

        sort_col = "accuracy" if "accuracy" in df.columns else available_metrics[0]
        chart_df = df.sort_values(sort_col, ascending=False).copy()

        model_names = chart_df["model_name"].tolist()

        x = np.arange(len(model_names))
        width = 0.14

        fig, ax = plt.subplots(figsize=(16, 8))
        fig.patch.set_facecolor("white")

        for i, metric in enumerate(available_metrics):
            offset = (i - (len(available_metrics) - 1) / 2) * width

            bars = ax.bar(
                x + offset,
                chart_df[metric],
                width,
                label=self.get_metric_label(metric),
                color=self.metric_colors.get(metric, "#666666"),
            )

            # Horizontal score labels for colorful chart
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.014,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    rotation=0,
                )

        ax.set_title(
            title,
            fontsize=22,
            fontweight="bold",
            pad=22,
        )

        ax.set_ylabel("Score", fontsize=14)

        # Extra top space for labels and legend
        ax.set_ylim(0, 1.25)

        ax.set_xticks(x)
        ax.set_xticklabels(
            model_names,
            rotation=20,
            ha="right",
            fontsize=12,
        )

        ax.legend(
            loc="upper left",
            ncol=len(available_metrics),
            fontsize=11,
            frameon=True,
        )

        ax.grid(axis="y", alpha=0.25)

        fig.text(
            0.5,
            0.02,
            "Each color represents a different evaluation metric. Higher values indicate better model performance.",
            ha="center",
            fontsize=11,
            style="italic",
        )

        plt.tight_layout(rect=[0, 0.05, 1, 0.96])
        self.save_plot(filename)

    # ------------------------------------------------------------------
    # Before vs after for best model all metrics
    # ------------------------------------------------------------------

    def plot_best_model_before_after_all_metrics(self):
        """
        Create one grouped bar chart showing all metrics before and after tuning
        for the best tuned model.
        Score labels are horizontal above bars.
        """

        if self.tuned_df is None:
            print(
                "Skipping best-model before-after all metrics chart because tuned result file is missing."
            )
            return

        main_df = self.normalize_main_columns(self.main_df)
        tuned_df = self.normalize_tuned_columns(self.tuned_df)

        available_metrics = [
            metric
            for metric in self.metrics
            if metric in main_df.columns and metric in tuned_df.columns
        ]

        if not available_metrics:
            print("Skipping best-model chart because no matching metric columns were found.")
            return

        if "model_selection_score" in tuned_df.columns:
            best_tuned_row = tuned_df.sort_values(
                "model_selection_score",
                ascending=False,
            ).iloc[0]
        elif "accuracy" in tuned_df.columns:
            best_tuned_row = tuned_df.sort_values(
                "accuracy",
                ascending=False,
            ).iloc[0]
        else:
            best_tuned_row = tuned_df.iloc[0]

        best_model_name = best_tuned_row["model_name"]

        main_row = main_df[main_df["model_name"] == best_model_name]
        tuned_row = tuned_df[tuned_df["model_name"] == best_model_name]

        if main_row.empty or tuned_row.empty:
            print(f"Skipping best-model chart. Model not found in both files: {best_model_name}")
            return

        main_row = main_row.iloc[0]
        tuned_row = tuned_row.iloc[0]

        metric_labels = [self.get_metric_label(metric) for metric in available_metrics]
        before_values = [main_row[metric] for metric in available_metrics]
        after_values = [tuned_row[metric] for metric in available_metrics]

        x = np.arange(len(available_metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor("white")

        before_bars = ax.bar(
            x - width / 2,
            before_values,
            width,
            label="Before Tuning",
            color="#a8dadc",
        )

        after_bars = ax.bar(
            x + width / 2,
            after_values,
            width,
            label="After Tuning",
            color="#1d3557",
        )

        ax.set_title(
            f"Before vs After Tuning: All Metrics for {best_model_name}",
            fontsize=20,
            fontweight="bold",
            pad=20,
        )

        ax.set_ylabel("Score", fontsize=14)
        ax.set_ylim(0, 1.25)

        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=12)

        ax.legend(
            loc="upper left",
            ncol=2,
            fontsize=11,
            frameon=True,
        )

        ax.grid(axis="y", alpha=0.25)

        for bars in [before_bars, after_bars]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.015,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                    rotation=0,
                )

        fig.text(
            0.5,
            0.02,
            "This chart compares all major metrics before and after tuning for the selected best model.",
            ha="center",
            fontsize=10,
            style="italic",
        )

        plt.tight_layout(rect=[0, 0.06, 1, 0.96])
        self.save_plot("best_model_before_after_all_metrics_barchart.png")

    # ------------------------------------------------------------------
    # Difference summary CSV
    # ------------------------------------------------------------------

    def create_difference_summary_csv(self):
        """
        Save a CSV showing before-vs-after tuning differences.
        """

        if self.tuned_df is None:
            print("Skipping difference summary because tuned result file is missing.")
            return

        main_df = self.normalize_main_columns(self.main_df)
        tuned_df = self.normalize_tuned_columns(self.tuned_df)

        available_metrics = [
            metric
            for metric in self.metrics
            if metric in main_df.columns and metric in tuned_df.columns
        ]

        compare_cols = ["model_name"] + available_metrics

        compare_df = main_df[compare_cols].merge(
            tuned_df[compare_cols],
            on="model_name",
            how="inner",
            suffixes=("_before_tuning", "_after_tuning"),
        )

        for metric in available_metrics:
            compare_df[f"{metric}_change"] = (
                compare_df[f"{metric}_after_tuning"]
                - compare_df[f"{metric}_before_tuning"]
            )

        output_file = OUTPUT_DIR / "before_after_tuning_difference_summary.csv"
        compare_df.to_csv(output_file, index=False)

        print(f"Saved difference summary: {output_file}")

    # ------------------------------------------------------------------
    # Run all visuals
    # ------------------------------------------------------------------

    def run(self):
        """
        Generate all model comparison visuals.
        """

        self.load_results()

        main_df = self.normalize_main_columns(self.main_df)

        # Main model single metric charts
        self.plot_single_result_styled(
            df=main_df,
            metric_col="accuracy",
            title="Main Model Comparison by Accuracy",
            filename="main_model_accuracy_comparison.png",
        )

        self.plot_single_result_styled(
            df=main_df,
            metric_col="f1_score",
            title="Main Model Comparison by F1-Score",
            filename="main_model_f1_comparison.png",
        )

        self.plot_single_result_styled(
            df=main_df,
            metric_col="roc_auc",
            title="Main Model Comparison by ROC-AUC",
            filename="main_model_roc_auc_comparison.png",
        )

        # Main model colorful all-metrics chart
        self.plot_all_metrics_single_barchart(
            df=main_df,
            title="Main Model Comparison: All Metrics",
            filename="main_model_all_metrics_single_barchart.png",
        )

        if self.tuned_df is not None:
            tuned_df = self.normalize_tuned_columns(self.tuned_df)

            # Tuned model colorful all-metrics chart
            self.plot_all_metrics_single_barchart(
                df=tuned_df,
                title="Tuned Model Comparison: All Metrics",
                filename="tuned_model_all_metrics_single_barchart.png",
            )

            # Vertical before-vs-after charts
            self.plot_before_after_tuning(
                metric_col="accuracy",
                title="Before vs After Tuning: Accuracy",
                filename="before_after_tuning_accuracy.png",
            )

            self.plot_before_after_tuning(
                metric_col="precision",
                title="Before vs After Tuning: Precision",
                filename="before_after_tuning_precision.png",
            )

            self.plot_before_after_tuning(
                metric_col="recall",
                title="Before vs After Tuning: Recall",
                filename="before_after_tuning_recall.png",
            )

            self.plot_before_after_tuning(
                metric_col="f1_score",
                title="Before vs After Tuning: F1-Score",
                filename="before_after_tuning_f1_score.png",
            )

            self.plot_before_after_tuning(
                metric_col="roc_auc",
                title="Before vs After Tuning: ROC-AUC",
                filename="before_after_tuning_roc_auc.png",
            )

            # Best model before/after all metrics in one chart
            self.plot_best_model_before_after_all_metrics()

        self.create_difference_summary_csv()

        print("\nModel comparison visuals completed successfully.")


if __name__ == "__main__":
    visuals = ModelComparisonVisuals()
    visuals.run()