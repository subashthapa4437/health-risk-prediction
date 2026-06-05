import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/processed/health_risk_hourly_dataset.csv"
OUTPUT_DIR = "data/processed/model_data"


def main():
    df = pd.read_csv(DATA_PATH)

    target = "health_risk_binary"

    feature_columns = [
        "stress_level",
        "sleep_hours",
        "screen_time_hours",
        "StepTotal",
        "sedentary_hours",
        "weather_risk_score",
        "temperature_c",
        "humidity_percent",
        "rolling_6hr_steps",
        "rolling_6hr_calories",
        "rolling_6hr_intensity",
        "time_period",
        "day_of_week",
        "weather_condition"
    ]

    required_columns = feature_columns + [target]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        print("Missing columns:")
        print(missing_columns)
        return

    df_model = df[required_columns].copy()

    for col in df_model.columns:
        if df_model[col].dtype == "object":
            df_model[col] = df_model[col].fillna(df_model[col].mode()[0])
        else:
            df_model[col] = df_model[col].fillna(df_model[col].median())

    categorical_columns = [
        col for col in ["time_period", "day_of_week", "weather_condition"]
        if col in df_model.columns
    ]

    df_encoded = pd.get_dummies(
        df_model,
        columns=categorical_columns,
        drop_first=True
    )

    X = df_encoded.drop(columns=[target])
    y = df_encoded[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X_train.to_csv(f"{OUTPUT_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{OUTPUT_DIR}/X_test.csv", index=False)
    pd.DataFrame(y_train).to_csv(f"{OUTPUT_DIR}/y_train.csv", index=False)
    pd.DataFrame(y_test).to_csv(f"{OUTPUT_DIR}/y_test.csv", index=False)

    print("Model data preparation completed successfully.")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)


if __name__ == "__main__":
    main()