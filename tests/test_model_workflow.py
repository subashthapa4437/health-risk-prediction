"""
Tests for Model Workflow

These tests do not connect to MySQL.
Instead, they use small sample DataFrames to test that model preparation,
clustering preparation, and anomaly preparation logic works correctly.

Run:
    python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd

from src.models.health_risk_model import HealthRiskModelBuilder
from src.models.multi_output_model import MultiOutputHealthModelBuilder
from src.models.clustering import LifestyleClusteringAnalyzer
from src.models.anomaly_detection import BehavioralAnomalyDetector


# ============================================================
# SAMPLE DATA HELPERS
# ============================================================

def create_sample_model_dataframe() -> pd.DataFrame:
    """
    Create small sample dataset with the columns needed by model scripts.
    """

    return pd.DataFrame({
        "Id": [1, 1, 2, 2, 3, 3],
        "ActivityHour": pd.date_range("2024-01-01", periods=6, freq="h"),
        "ActivityDate": pd.to_datetime([
            "2024-01-01", "2024-01-01",
            "2024-01-02", "2024-01-02",
            "2024-01-03", "2024-01-03",
        ]),

        "day_of_week": ["Monday", "Monday", "Tuesday", "Tuesday", "Wednesday", "Wednesday"],
        "time_period": ["Morning", "Afternoon", "Morning", "Night", "Evening", "Night"],
        "weather_condition": ["Clear", "Cloudy", "Rain", "Clear", "Cloudy", "Rain"],

        "hour": [8, 14, 9, 22, 18, 23],
        "is_weekend": [0, 0, 0, 0, 0, 0],

        "StepTotal": [500, 1200, 300, 100, 2000, 150],
        "Calories": [50, 120, 40, 20, 180, 25],
        "TotalIntensity": [10, 30, 5, 2, 40, 3],
        "AverageIntensity": [0.2, 0.5, 0.1, 0.05, 0.7, 0.06],

        "is_active_hour": [0, 1, 0, 0, 1, 0],
        "is_sedentary_hour": [1, 0, 1, 1, 0, 1],
        "is_high_intensity_hour": [0, 0, 0, 0, 1, 0],
        "calories_per_step": [0.10, 0.10, 0.13, 0.20, 0.09, 0.16],
        "hourly_behavior_risk": [1, 0, 1, 1, 0, 1],

        "rolling_6hr_steps": [500, 850, 700, 400, 900, 500],
        "rolling_6hr_calories": [50, 85, 70, 45, 90, 50],
        "rolling_6hr_intensity": [10, 20, 15, 8, 25, 9],

        "DailyTotalSteps": [6000, 6000, 3500, 3500, 9000, 9000],
        "DailyCalories": [1800, 1800, 1600, 1600, 2200, 2200],
        "DailySedentaryMinutes": [600, 600, 800, 800, 400, 400],
        "DailyActiveMinutes": [120, 120, 60, 60, 180, 180],
        "VeryActiveMinutes": [20, 20, 5, 5, 40, 40],
        "FairlyActiveMinutes": [30, 30, 10, 10, 50, 50],
        "LightlyActiveMinutes": [70, 70, 45, 45, 90, 90],

        "TotalTimeInBed": [480, 480, 420, 420, 500, 500],
        "TotalMinutesAsleep": [420, 420, 300, 300, 450, 450],
        "SleepEfficiency": [0.88, 0.88, 0.71, 0.71, 0.90, 0.90],
        "sleep_hours": [7.0, 7.0, 5.0, 5.0, 7.5, 7.5],
        "sedentary_hours": [10, 10, 13, 13, 7, 7],

        "screen_time_hours": [4, 4, 8, 8, 3, 3],
        "caffeine_intake": [1, 1, 3, 3, 1, 1],
        "stress_level": [3, 3, 8, 8, 2, 2],

        "fatigue": [0, 0, 1, 1, 0, 0],
        "headache": [0, 0, 1, 1, 0, 0],
        "mild_illness": [0, 0, 0, 1, 0, 0],

        "temperature_c": [20, 20, 25, 25, 18, 18],
        "humidity_percent": [50, 50, 70, 70, 45, 45],
        "pressure_hpa": [1012, 1012, 1008, 1008, 1015, 1015],
        "wind_speed_mps": [2, 2, 5, 5, 1, 1],
        "heat_risk_flag": [0, 0, 1, 1, 0, 0],
        "humidity_risk_flag": [0, 0, 1, 1, 0, 0],
        "wind_risk_flag": [0, 0, 0, 0, 0, 0],
        "rain_flag": [0, 0, 1, 1, 0, 0],
        "weather_risk_score": [0, 0, 2, 2, 0, 0],

        "health_score": [80, 82, 45, 40, 90, 88],
        "health_risk_level": ["Healthy", "Healthy", "High Risk", "High Risk", "Healthy", "Healthy"],
        "health_risk_binary": [0, 0, 1, 1, 0, 0],
    })


# ============================================================
# HEALTH RISK MODEL TESTS
# ============================================================

def test_health_risk_model_prepare_data():
    """
    Test that health risk model prepares X and y correctly.
    """

    df = create_sample_model_dataframe()

    builder = HealthRiskModelBuilder()

    X, y, numeric_features, categorical_features, original_rows = builder.prepare_model_data(df)

    assert not X.empty
    assert not y.empty
    assert len(X) == len(y)

    assert "health_risk_binary" not in X.columns
    assert "health_score" not in X.columns
    assert "health_risk_level" not in X.columns

    assert y.name == "health_risk_binary"

    # Change 6 to 5 to make this test fail intentionally.
    assert len(y) == 6


def test_health_risk_model_preprocessor_runs():
    """
    Test that preprocessing pipeline can fit and transform sample data.
    """

    df = create_sample_model_dataframe()

    builder = HealthRiskModelBuilder()

    X, y, numeric_features, categorical_features, _ = builder.prepare_model_data(df)

    preprocessor = builder.build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == X.shape[0]

    # Change > 0 to == 0 to make this test fail intentionally.
    assert transformed.shape[1] > 0


# ============================================================
# MULTI-OUTPUT MODEL TESTS
# ============================================================

def test_multi_output_model_prepare_data():
    """
    Test that multi-output model prepares three target columns correctly.
    """

    df = create_sample_model_dataframe()

    builder = MultiOutputHealthModelBuilder()

    X, y, numeric_features, categorical_features, original_rows = builder.prepare_model_data(df)

    assert not X.empty
    assert not y.empty
    assert len(X) == len(y)

    assert list(y.columns) == ["headache", "fatigue", "mild_illness"]

    assert "headache" not in X.columns
    assert "fatigue" not in X.columns
    assert "mild_illness" not in X.columns

    # Change 3 to 2 to make this test fail intentionally.
    assert y.shape[1] == 3


def test_multi_output_model_preprocessor_runs():
    """
    Test that multi-output preprocessing works.
    """

    df = create_sample_model_dataframe()

    builder = MultiOutputHealthModelBuilder()

    X, y, numeric_features, categorical_features, _ = builder.prepare_model_data(df)

    preprocessor = builder.build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == X.shape[0]

    # Change True to False to make this test fail intentionally.
    assert transformed.shape[1] > 0


# ============================================================
# CLUSTERING TESTS
# ============================================================

def test_clustering_user_day_dataset_creation():
    """
    Test that clustering creates user-day level dataset.
    """

    df = create_sample_model_dataframe()

    analyzer = LifestyleClusteringAnalyzer()

    user_day_df = analyzer.create_user_day_dataset(df)

    assert not user_day_df.empty
    assert "Id" in user_day_df.columns
    assert "ActivityDate" in user_day_df.columns
    assert "average_health_score" in user_day_df.columns

    # We have 3 unique user-date groups in sample data.
    # Change 3 to 4 to make this test fail intentionally.
    assert user_day_df.shape[0] == 3


def test_clustering_prepare_scaled_features():
    """
    Test that clustering feature scaling works.
    """

    df = create_sample_model_dataframe()

    analyzer = LifestyleClusteringAnalyzer()

    user_day_df = analyzer.create_user_day_dataset(df)

    scaled_features, feature_columns, scaler = analyzer.prepare_clustering_data(user_day_df)

    assert scaled_features.shape[0] == user_day_df.shape[0]
    assert len(feature_columns) > 0

    # Change True to False to make this test fail intentionally.
    assert np.isfinite(scaled_features).all()


# ============================================================
# ANOMALY DETECTION TESTS
# ============================================================

def test_anomaly_user_day_dataset_creation():
    """
    Test that anomaly detection creates user-day level dataset.
    """

    df = create_sample_model_dataframe()

    detector = BehavioralAnomalyDetector()

    user_day_df = detector.create_user_day_dataset(df)

    assert not user_day_df.empty
    assert "Id" in user_day_df.columns
    assert "ActivityDate" in user_day_df.columns
    assert "average_health_score" in user_day_df.columns

    # Change 3 to 2 to make this test fail intentionally.
    assert user_day_df.shape[0] == 3


def test_anomaly_matrix_preparation():
    """
    Test that anomaly detection feature matrix is prepared correctly.
    """

    df = create_sample_model_dataframe()

    detector = BehavioralAnomalyDetector()

    user_day_df = detector.create_user_day_dataset(df)

    scaled_features, feature_columns, scaler, scaled_feature_df = detector.prepare_anomaly_matrix(user_day_df)

    assert scaled_features.shape[0] == user_day_df.shape[0]
    assert len(feature_columns) > 0
    assert scaled_feature_df.shape[1] == len(feature_columns)

    # Change True to False to make this test fail intentionally.
    assert np.isfinite(scaled_features).all()