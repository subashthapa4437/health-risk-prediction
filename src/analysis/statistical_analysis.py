import pandas as pd

DATA_PATH = "data/processed/health_risk_hourly_dataset.csv"


def load_data():
    return pd.read_csv(DATA_PATH)


def check_columns(df):
    required_columns = [
        "health_score",
        "stress_level",
        "sleep_hours",
        "screen_time_hours",
        "StepTotal",
        "weather_risk_score"
    ]

    print("\nChecking Required Columns:")

    for col in required_columns:
        if col in df.columns:
            print(f"✓ {col}")
        else:
            print(f"✗ {col}")

    return required_columns


def main():
    df = load_data()

    print("Dataset Shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    required_columns = check_columns(df)

    print("\nMissing Values:")
    print(df[required_columns].isnull().sum())


if __name__ == "__main__":
    main()