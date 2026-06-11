"""
Lifestyle Clustering and User Segmentation

Purpose:
This script applies clustering to group users/user-days based on lifestyle
behavior patterns.

Requirement:
Use clustering algorithms to divide users into groups according to their
lifestyles.

Method Used:
- K-Means clustering
- Silhouette score
- Elbow method
- PCA visualization

Data Source:
- MySQL relational database

Clustering Unit:
- User-day level
  This is better than hourly-level clustering because lifestyle behavior is
  easier to interpret at the daily level.

Outputs:
reports/clustering/
    clustering_model_selection.csv
    lifestyle_cluster_assignments.csv
    lifestyle_cluster_profile_summary.csv
    clustering_interpretation_summary.md

reports/figures/clustering/
    kmeans_elbow_curve.png
    kmeans_silhouette_scores.png
    lifestyle_cluster_pca_scatter.png
    cluster_health_score_profile.png

models/outputs/
    lifestyle_kmeans_model.joblib

Run:
    python -m src.models.clustering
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

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import ROOT_DIR, DEFAULT_RANDOM_STATE
from src.database.mysql_connection import get_database_connection


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

CLUSTER_REPORT_DIR = ROOT_DIR / "reports" / "clustering"
CLUSTER_FIGURE_DIR = ROOT_DIR / "reports" / "figures" / "clustering"
MODEL_OUTPUT_DIR = ROOT_DIR / "models" / "outputs"

CLUSTER_REPORT_DIR.mkdir(parents=True, exist_ok=True)
CLUSTER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
# CLUSTERING CLASS
# ============================================================

@dataclass
class LifestyleClusteringAnalyzer:
    """
    OOP-style lifestyle clustering runner.

    This class:
    - loads behavioral data from MySQL
    - aggregates hourly records into user-day lifestyle records
    - selects clustering features
    - scales features
    - evaluates K values using elbow and silhouette methods
    - applies K-Means clustering
    - creates cluster profiles and interpretation outputs
    """

    random_state: int = DEFAULT_RANDOM_STATE
    min_k: int = 2
    max_k: int = 6
    selected_k: int | None = None

    # --------------------------------------------------------
    # DATA LOADING
    # --------------------------------------------------------

    def load_dataset_from_mysql(self) -> pd.DataFrame:
        """
        Load clustering dataset from MySQL using SQL joins.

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
        Aggregate hourly records into user-day lifestyle records.

        Clustering at user-day level is easier to explain because one record
        represents one user's lifestyle pattern for one day.
        """

        print_section("Creating User-Day Clustering Dataset")

        aggregation = {
            "record_count": ("ActivityHour", "count"),

            # Activity behavior
            "average_hourly_steps": ("StepTotal", "mean"),
            "total_daily_steps_from_hourly": ("StepTotal", "sum"),
            "average_hourly_calories": ("Calories", "mean"),
            "average_total_intensity": ("TotalIntensity", "mean"),
            "active_hour_rate": ("is_active_hour", "mean"),
            "sedentary_hour_rate": ("is_sedentary_hour", "mean"),
            "high_intensity_hour_rate": ("is_high_intensity_hour", "mean"),
            "average_rolling_6hr_steps": ("rolling_6hr_steps", "mean"),
            "average_rolling_6hr_intensity": ("rolling_6hr_intensity", "mean"),

            # Daily context
            "daily_total_steps": ("DailyTotalSteps", "mean"),
            "daily_calories": ("DailyCalories", "mean"),
            "daily_sedentary_minutes": ("DailySedentaryMinutes", "mean"),
            "daily_active_minutes": ("DailyActiveMinutes", "mean"),

            # Lifestyle features
            "sleep_hours": ("sleep_hours", "mean"),
            "sedentary_hours": ("sedentary_hours", "mean"),
            "screen_time_hours": ("screen_time_hours", "mean"),
            "caffeine_intake": ("caffeine_intake", "mean"),
            "stress_level": ("stress_level", "mean"),

            # Symptoms
            "headache_rate": ("headache", "mean"),
            "fatigue_rate": ("fatigue", "mean"),
            "mild_illness_rate": ("mild_illness", "mean"),

            # Weather
            "average_temperature": ("temperature_c", "mean"),
            "average_humidity": ("humidity_percent", "mean"),
            "average_weather_risk": ("weather_risk_score", "mean"),

            # Health outcomes for profiling only
            "average_health_score": ("health_score", "mean"),
            "high_risk_rate": ("health_risk_binary", "mean"),
        }

        user_day_df = (
            df.groupby(["Id", "ActivityDate"], as_index=False)
            .agg(**aggregation)
            .sort_values(["Id", "ActivityDate"])
        )

        numeric_columns = user_day_df.select_dtypes(include="number").columns
        user_day_df[numeric_columns] = user_day_df[numeric_columns].round(4)

        print(f"User-day dataset shape: {user_day_df.shape}")

        return user_day_df

    # --------------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------------

    def get_clustering_features(self, user_day_df: pd.DataFrame) -> list[str]:
        """
        Select lifestyle features for clustering.

        Important:
        Health outcomes are not used to create clusters.
        They are only used later to profile clusters.

        Excluded from clustering:
        - average_health_score
        - high_risk_rate
        - headache_rate
        - fatigue_rate
        - mild_illness_rate

        This prevents clusters from being directly defined by outcomes.
        """

        candidate_features = [
            "average_hourly_steps",
            "total_daily_steps_from_hourly",
            "average_hourly_calories",
            "average_total_intensity",
            "active_hour_rate",
            "sedentary_hour_rate",
            "high_intensity_hour_rate",
            "average_rolling_6hr_steps",
            "average_rolling_6hr_intensity",

            "daily_total_steps",
            "daily_calories",
            "daily_sedentary_minutes",
            "daily_active_minutes",

            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "caffeine_intake",
            "stress_level",

            "average_temperature",
            "average_humidity",
            "average_weather_risk",
        ]

        selected_features = [
            feature for feature in candidate_features
            if feature in user_day_df.columns
        ]

        return selected_features

    def prepare_clustering_data(
        self,
        user_day_df: pd.DataFrame,
    ) -> tuple[np.ndarray, list[str], StandardScaler]:
        """
        Prepare scaled feature matrix for K-Means clustering.

        K-Means is distance-based, so scaling is required.
        """

        feature_columns = self.get_clustering_features(user_day_df)

        if not feature_columns:
            raise ValueError("No clustering features were selected.")

        clustering_df = user_day_df[feature_columns].copy()

        for column in feature_columns:
            clustering_df[column] = pd.to_numeric(
                clustering_df[column],
                errors="coerce",
            )
            clustering_df[column] = clustering_df[column].fillna(
                clustering_df[column].median()
            )

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(clustering_df)

        return scaled_features, feature_columns, scaler

    # --------------------------------------------------------
    # MODEL SELECTION
    # --------------------------------------------------------

    def evaluate_cluster_counts(
        self,
        scaled_features: np.ndarray,
    ) -> pd.DataFrame:
        """
        Evaluate different K values using:
        - inertia for elbow method
        - silhouette score for cluster separation
        """

        print_section("Evaluating K-Means Cluster Counts")

        results = []

        for k in range(self.min_k, self.max_k + 1):
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=10,
            )

            labels = kmeans.fit_predict(scaled_features)

            inertia = kmeans.inertia_

            silhouette = silhouette_score(
                scaled_features,
                labels,
            )

            results.append({
                "k": k,
                "inertia": round(float(inertia), 4),
                "silhouette_score": round(float(silhouette), 4),
            })

        selection_df = pd.DataFrame(results)

        selection_df.to_csv(
            CLUSTER_REPORT_DIR / "clustering_model_selection.csv",
            index=False,
        )

        print_table(
            "K-Means Model Selection Results",
            selection_df,
            max_rows=10,
        )

        return selection_df

    def choose_best_k(self, selection_df: pd.DataFrame) -> int:
        """
        Choose the best K.

        If selected_k is manually set, use it.
        Otherwise, choose the K with the highest silhouette score.
        """

        if self.selected_k is not None:
            return self.selected_k

        best_row = selection_df.loc[
            selection_df["silhouette_score"].idxmax()
        ]

        best_k = int(best_row["k"])

        return best_k

    # --------------------------------------------------------
    # CLUSTERING
    # --------------------------------------------------------

    def fit_final_kmeans(
        self,
        scaled_features: np.ndarray,
        best_k: int,
    ) -> KMeans:
        """
        Fit final K-Means model.
        """

        kmeans = KMeans(
            n_clusters=best_k,
            random_state=self.random_state,
            n_init=10,
        )

        kmeans.fit(scaled_features)

        return kmeans

    def assign_cluster_names(
        self,
        cluster_profile: pd.DataFrame,
    ) -> dict[int, str]:
        """
        Assign human-readable lifestyle segment names based on cluster profile.

        This rule-based naming makes clusters easier to explain in the report.
        """

        cluster_names = {}

        median_stress = cluster_profile["stress_level"].median()
        median_sleep = cluster_profile["sleep_hours"].median()
        median_active = cluster_profile["daily_active_minutes"].median()
        median_sedentary = cluster_profile["sedentary_hours"].median()

        for _, row in cluster_profile.iterrows():
            cluster_id = int(row["cluster_id"])

            stress = row.get("stress_level", 0)
            sleep = row.get("sleep_hours", 0)
            active = row.get("daily_active_minutes", 0)
            sedentary = row.get("sedentary_hours", 0)
            score = row.get("average_health_score", 0)

            if score >= 75 and active >= median_active:
                name = "Active Healthy Lifestyle"

            elif stress >= median_stress and sedentary >= median_sedentary:
                name = "Sedentary High-Stress Lifestyle"

            elif sleep < median_sleep:
                name = "Low-Sleep Lifestyle"

            elif active < median_active:
                name = "Low-Activity Lifestyle"

            else:
                name = "Moderate Lifestyle Pattern"

            cluster_names[cluster_id] = name

        return cluster_names

    def create_cluster_outputs(
        self,
        user_day_df: pd.DataFrame,
        kmeans: KMeans,
        scaled_features: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create cluster assignments and cluster profile summary.
        """

        assignments_df = user_day_df.copy()
        assignments_df["cluster_id"] = kmeans.labels_

        # Create profile summary for interpretation.
        profile_columns = [
            "cluster_id",
            "average_hourly_steps",
            "daily_total_steps",
            "daily_active_minutes",
            "daily_sedentary_minutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "caffeine_intake",
            "stress_level",
            "average_weather_risk",
            "headache_rate",
            "fatigue_rate",
            "mild_illness_rate",
            "average_health_score",
            "high_risk_rate",
        ]

        available_profile_columns = [
            column for column in profile_columns
            if column in assignments_df.columns
        ]

        cluster_profile = (
            assignments_df[available_profile_columns]
            .groupby("cluster_id", as_index=False)
            .mean()
        )

        cluster_profile["record_count"] = (
            assignments_df.groupby("cluster_id").size().values
        )

        numeric_columns = cluster_profile.select_dtypes(include="number").columns
        cluster_profile[numeric_columns] = cluster_profile[numeric_columns].round(4)

        cluster_names = self.assign_cluster_names(cluster_profile)

        assignments_df["cluster_name"] = assignments_df["cluster_id"].map(cluster_names)
        cluster_profile["cluster_name"] = cluster_profile["cluster_id"].map(cluster_names)

        # Reorder key columns for dashboard readiness.
        output_columns = [
            "Id",
            "ActivityDate",
            "cluster_id",
            "cluster_name",
            "average_health_score",
            "high_risk_rate",
            "daily_total_steps",
            "daily_active_minutes",
            "sleep_hours",
            "sedentary_hours",
            "screen_time_hours",
            "stress_level",
            "average_weather_risk",
            "headache_rate",
            "fatigue_rate",
            "mild_illness_rate",
        ]

        output_columns = [
            column for column in output_columns
            if column in assignments_df.columns
        ]

        assignments_output = assignments_df[output_columns].copy()

        assignments_output.to_csv(
            CLUSTER_REPORT_DIR / "lifestyle_cluster_assignments.csv",
            index=False,
        )

        cluster_profile.to_csv(
            CLUSTER_REPORT_DIR / "lifestyle_cluster_profile_summary.csv",
            index=False,
        )

        print_table(
            "Lifestyle Cluster Profile Summary",
            cluster_profile,
            max_rows=10,
        )

        return assignments_output, cluster_profile

    # --------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------

    def plot_elbow_curve(self, selection_df: pd.DataFrame) -> None:
        """
        Plot elbow curve using inertia.
        """

        plt.figure(figsize=(8, 5), facecolor="white")
        plt.plot(
            selection_df["k"],
            selection_df["inertia"],
            marker="o",
            linewidth=2.5,
            color="#2F4B7C",
        )
        plt.title("K-Means Elbow Curve", fontsize=16, fontweight="bold")
        plt.xlabel("Number of Clusters (K)", fontsize=12, fontweight="bold")
        plt.ylabel("Inertia", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.25)
        plt.tight_layout()

        plt.savefig(
            CLUSTER_FIGURE_DIR / "kmeans_elbow_curve.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    def plot_silhouette_scores(self, selection_df: pd.DataFrame) -> None:
        """
        Plot silhouette scores by K.
        """

        plt.figure(figsize=(8, 5), facecolor="white")
        plt.plot(
            selection_df["k"],
            selection_df["silhouette_score"],
            marker="o",
            linewidth=2.5,
            color="#E15759",
        )
        plt.title("K-Means Silhouette Scores", fontsize=16, fontweight="bold")
        plt.xlabel("Number of Clusters (K)", fontsize=12, fontweight="bold")
        plt.ylabel("Silhouette Score", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.25)
        plt.tight_layout()

        plt.savefig(
            CLUSTER_FIGURE_DIR / "kmeans_silhouette_scores.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    def plot_cluster_pca_scatter(
        self,
        scaled_features: np.ndarray,
        labels: np.ndarray,
        cluster_profile: pd.DataFrame,
    ) -> None:
        """
        Plot clusters using PCA two-dimensional projection.

        PCA is only used for visualization, not for clustering itself.

        Poster improvements:
        - no yellow color
        - meaningful cluster labels
        - bold cluster colors
        - centroid X markers
        - explained variance in axis labels
        """

        pca = PCA(n_components=2, random_state=self.random_state)
        pca_features = pca.fit_transform(scaled_features)

        explained_variance = pca.explained_variance_ratio_ * 100

        plot_df = pd.DataFrame({
            "pca_component_1": pca_features[:, 0],
            "pca_component_2": pca_features[:, 1],
            "cluster_id": labels,
        })

        cluster_name_map = (
            cluster_profile[["cluster_id", "cluster_name"]]
            .drop_duplicates()
            .set_index("cluster_id")["cluster_name"]
            .to_dict()
        )

        # Bold poster-friendly colors, no yellow.
        cluster_colors = [
            "#2F4B7C",  # deep blue
            "#E15759",  # coral red
            "#59A14F",  # green
            "#8E7DBE",  # purple
            "#F28E2B",  # orange
            "#4E79A7",  # medium blue
        ]

        fig, ax = plt.subplots(figsize=(12, 8), facecolor="white")

        unique_clusters = sorted(plot_df["cluster_id"].unique())

        for index, cluster_id in enumerate(unique_clusters):
            cluster_data = plot_df[plot_df["cluster_id"] == cluster_id]

            cluster_name = cluster_name_map.get(
                cluster_id,
                f"Cluster {cluster_id}",
            )

            color = cluster_colors[index % len(cluster_colors)]

            # Main points
            ax.scatter(
                cluster_data["pca_component_1"],
                cluster_data["pca_component_2"],
                s=75,
                alpha=0.72,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                label=cluster_name,
            )

            # Centroid
            centroid_x = cluster_data["pca_component_1"].mean()
            centroid_y = cluster_data["pca_component_2"].mean()

            ax.scatter(
                centroid_x,
                centroid_y,
                s=300,
                color=color,
                edgecolor="black",
                linewidth=1.8,
                marker="X",
                zorder=5,
            )

            # Label centroid
            label_text = str(cluster_name).replace(" Lifestyle", "\nLifestyle")

            ax.text(
                centroid_x,
                centroid_y + 0.35,
                label_text,
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color="#222222",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor="#BBBBBB",
                    alpha=0.93,
                ),
                zorder=6,
            )

        ax.set_title(
            "Lifestyle Clusters Visualized with PCA",
            fontsize=23,
            fontweight="bold",
            pad=18,
            color="#222222",
        )

        ax.set_xlabel(
            f"PCA Component 1 ({explained_variance[0]:.1f}% variance)",
            fontsize=14,
            fontweight="bold",
            color="#333333",
        )

        ax.set_ylabel(
            f"PCA Component 2 ({explained_variance[1]:.1f}% variance)",
            fontsize=14,
            fontweight="bold",
            color="#333333",
        )

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.8,
            alpha=0.25,
            color="#999999",
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#BBBBBB")
        ax.spines["bottom"].set_color("#BBBBBB")

        ax.tick_params(axis="both", labelsize=11, colors="#333333")

        ax.legend(
            title="Cluster Groups",
            fontsize=10,
            title_fontsize=11,
            loc="best",
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
        )

        fig.text(
            0.5,
            0.01,
            "Each point represents one user-day lifestyle pattern. PCA is used only to visualize K-Means clusters in two dimensions.",
            ha="center",
            fontsize=10,
            style="italic",
            color="#333333",
        )

        plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.96])

        output_path = CLUSTER_FIGURE_DIR / "lifestyle_cluster_pca_scatter.png"

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

        print(f"Labeled PCA cluster plot saved to: {output_path}")

    def plot_cluster_health_profile(
        self,
        cluster_profile: pd.DataFrame,
    ) -> None:
        """
        Plot average health score by cluster.
        """

        if "average_health_score" not in cluster_profile.columns:
            print("Cluster health profile plot skipped.")
            return

        plot_df = cluster_profile.sort_values("average_health_score", ascending=False)

        colors = ["#2F4B7C", "#59A14F", "#E15759", "#8E7DBE", "#F28E2B"]

        plt.figure(figsize=(10, 6), facecolor="white")

        bars = plt.bar(
            plot_df["cluster_name"],
            plot_df["average_health_score"],
            color=colors[:len(plot_df)],
            edgecolor="#444444",
            linewidth=0.8,
        )

        plt.title(
            "Average Health Score by Lifestyle Cluster",
            fontsize=18,
            fontweight="bold",
            pad=14,
        )
        plt.xlabel("Lifestyle Cluster", fontsize=12, fontweight="bold")
        plt.ylabel("Average Health Score", fontsize=12, fontweight="bold")
        plt.ylim(0, 100)
        plt.xticks(rotation=20, ha="right")
        plt.grid(axis="y", linestyle="--", alpha=0.25)

        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        plt.tight_layout()

        plt.savefig(
            CLUSTER_FIGURE_DIR / "cluster_health_score_profile.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close()

    # --------------------------------------------------------
    # SAVE MODEL AND SUMMARY
    # --------------------------------------------------------

    def save_clustering_model(
        self,
        kmeans: KMeans,
        scaler: StandardScaler,
        feature_columns: list[str],
        best_k: int,
    ) -> None:
        """
        Save clustering model and scaler for reproducibility.
        """

        output_path = MODEL_OUTPUT_DIR / "lifestyle_kmeans_model.joblib"

        joblib.dump(
            {
                "model": kmeans,
                "scaler": scaler,
                "feature_columns": feature_columns,
                "selected_k": best_k,
            },
            output_path,
        )

        print(f"K-Means clustering model saved to: {output_path}")

    def save_interpretation_summary(
        self,
        selection_df: pd.DataFrame,
        cluster_profile: pd.DataFrame,
        best_k: int,
    ) -> None:
        """
        Save a report-ready clustering interpretation summary.
        """

        summary_path = CLUSTER_REPORT_DIR / "clustering_interpretation_summary.md"

        with open(summary_path, "w", encoding="utf-8") as file:
            file.write("# Lifestyle Clustering and User Segmentation Summary\n\n")

            file.write("## Purpose\n\n")
            file.write(
                "This analysis used K-Means clustering to group user-day records "
                "based on lifestyle behavior patterns. The purpose was to identify "
                "behavioral segments such as active healthy lifestyles, sedentary "
                "high-stress lifestyles, low-sleep lifestyles, and moderate lifestyle "
                "patterns.\n\n"
            )

            file.write("## Data Source\n\n")
            file.write(
                "The clustering dataset was loaded from the MySQL relational database "
                "using SQL joins across hourly behavior, date, hour, daily health "
                "context, and weather context tables.\n\n"
            )

            file.write("## Method\n\n")
            file.write(
                "K-Means clustering was used because it is a widely used unsupervised "
                "learning method for segmenting records based on numeric behavioral "
                "features. Features were scaled using StandardScaler because K-Means "
                "is distance-based. The number of clusters was evaluated using inertia "
                "and silhouette score.\n\n"
            )

            file.write("## Model Selection\n\n")
            file.write(f"Selected number of clusters: {best_k}\n\n")
            file.write(dataframe_to_markdown(selection_df))

            file.write("\n## Cluster Profile Summary\n\n")
            file.write(dataframe_to_markdown(cluster_profile))

            file.write("\n## Interpretation\n\n")
            file.write(
                "The resulting clusters provide behavioral segments that can be used "
                "to understand different lifestyle patterns. These segments can support "
                "dashboard filtering, stakeholder interpretation, and targeted health-risk "
                "recommendations.\n\n"
            )

            file.write("## Recommendation\n\n")
            file.write(
                "The cluster labels should be loaded into MySQL and later connected to "
                "the dashboard. This will allow dashboard users to compare health score, "
                "risk rate, activity, sleep, stress, and symptom outcomes by lifestyle "
                "segment.\n"
            )

        print(f"Clustering interpretation summary saved to: {summary_path}")

    # --------------------------------------------------------
    # MAIN WORKFLOW
    # --------------------------------------------------------

    def run(self) -> None:
        """
        Run the complete clustering workflow.
        """

        print_section("Starting Lifestyle Clustering and User Segmentation")

        df = self.load_dataset_from_mysql()

        print("Dataset loaded successfully from MySQL.")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        user_day_df = self.create_user_day_dataset(df)

        scaled_features, feature_columns, scaler = self.prepare_clustering_data(
            user_day_df,
        )

        print_section("Clustering Feature Summary")
        print(f"Number of clustering records: {scaled_features.shape[0]}")
        print(f"Number of clustering features: {len(feature_columns)}")
        print("Features used:")

        for feature in feature_columns:
            print(f"- {feature}")

        selection_df = self.evaluate_cluster_counts(scaled_features)

        best_k = self.choose_best_k(selection_df)

        print_section("Selected Cluster Count")
        print(f"Selected K: {best_k}")

        kmeans = self.fit_final_kmeans(
            scaled_features=scaled_features,
            best_k=best_k,
        )

        assignments_df, cluster_profile = self.create_cluster_outputs(
            user_day_df=user_day_df,
            kmeans=kmeans,
            scaled_features=scaled_features,
        )

        self.plot_elbow_curve(selection_df)
        self.plot_silhouette_scores(selection_df)

        self.plot_cluster_pca_scatter(
            scaled_features=scaled_features,
            labels=kmeans.labels_,
            cluster_profile=cluster_profile,
        )

        self.plot_cluster_health_profile(cluster_profile)

        self.save_clustering_model(
            kmeans=kmeans,
            scaler=scaler,
            feature_columns=feature_columns,
            best_k=best_k,
        )

        self.save_interpretation_summary(
            selection_df=selection_df,
            cluster_profile=cluster_profile,
            best_k=best_k,
        )

        print_section("Lifestyle Clustering Completed Successfully")
        print(f"Reports saved to: {CLUSTER_REPORT_DIR}")
        print(f"Figures saved to: {CLUSTER_FIGURE_DIR}")
        print(f"Model saved to: {MODEL_OUTPUT_DIR}")


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main() -> None:
    """
    Direct execution entry point.

    Run:
        python -m src.models.clustering
    """

    analyzer = LifestyleClusteringAnalyzer()
    analyzer.run()


if __name__ == "__main__":
    main()