
from pathlib import Path
from typing import Iterable
import zipfile

import numpy as np
import pandas as pd


if __name__ == "__main__":

    # -----------------------------------------------------
    # 1. Load CSV Files from ZIP
    # -----------------------------------------------------

    zip_path = Path("fitbit_dataset.zip")

    steps_raw = load_csv_from_zip(
        zip_path,
        "hourlySteps_merged.csv"
    )

    calories_raw = load_csv_from_zip(
        zip_path,
        "hourlyCalories_merged.csv"
    )

    intensity_raw = load_csv_from_zip(
        zip_path,
        "hourlyIntensities_merged.csv"
    )

    daily_activity_raw = load_csv_from_zip(
        zip_path,
        "dailyActivity_merged.csv"
    )

    sleep_raw = load_csv_from_zip(
        zip_path,
        "minuteSleep_merged.csv"
    )

    print("\nRaw datasets loaded successfully!")

    # -----------------------------------------------------
    # 2. Clean Hourly Tables
    # -----------------------------------------------------

    steps_df = clean_hourly_table(
        steps_raw,
        ["StepTotal"],
        "hourlySteps_merged.csv"
    )

    calories_df = clean_hourly_table(
        calories_raw,
        ["Calories"],
        "hourlyCalories_merged.csv"
    )

    intensity_df = clean_hourly_table(
        intensity_raw,
        ["TotalIntensity", "AverageIntensity"],
        "hourlyIntensities_merged.csv"
    )

    print("\nHourly datasets cleaned successfully!")

    # -----------------------------------------------------
    # 3. Clean Daily Activity
    # -----------------------------------------------------

    daily_activity_df = clean_daily_activity(
        daily_activity_raw
    )

    print("\nDaily activity cleaned successfully!")

    # -----------------------------------------------------
    # 4. Convert Minute Sleep to Daily Sleep
    # -----------------------------------------------------

    sleep_daily_df = clean_minute_sleep_to_daily(
        sleep_raw
    )

    print("\nSleep dataset converted successfully!")

    # -----------------------------------------------------
    # 5. Merge Hourly Sources
    # -----------------------------------------------------

    hourly_df = merge_hourly_sources(
        steps_df,
        calories_df,
        intensity_df
    )

    print("\nHourly datasets merged successfully!")

    # -----------------------------------------------------
    # 6. Add Time Features
    # -----------------------------------------------------

    hourly_df = add_hourly_time_features(
        hourly_df
    )

    print("\nTime features added!")

    # -----------------------------------------------------
    # 7. Add Behavioral Features
    # -----------------------------------------------------

    hourly_df = add_hourly_behavior_features(
        hourly_df
    )

    print("\nBehavioral features added!")

    # -----------------------------------------------------
    # 8. Add Rolling Features
    # -----------------------------------------------------

    hourly_df = add_rolling_hourly_features(
        hourly_df
    )

    print("\nRolling features added!")

    # -----------------------------------------------------
    # 9. Print Final Dataset Shapes
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL DATASET SHAPES")
    print("=" * 60)

    print(f"Steps Data Shape: {steps_df.shape}")
    print(f"Calories Data Shape: {calories_df.shape}")
    print(f"Intensity Data Shape: {intensity_df.shape}")
    print(f"Daily Activity Shape: {daily_activity_df.shape}")
    print(f"Sleep Daily Shape: {sleep_daily_df.shape}")
    print(f"Final Hourly Dataset Shape: {hourly_df.shape}")

    # -----------------------------------------------------
    # 10. Print Sample Outputs
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL HOURLY DATASET SAMPLE")
    print("=" * 60)

    print(hourly_df.head())

    print("\n" + "=" * 60)
    print("DAILY ACTIVITY SAMPLE")
    print("=" * 60)

    print(daily_activity_df.head())

    print("\n" + "=" * 60)
    print("SLEEP DATA SAMPLE")
    print("=" * 60)

    print(sleep_daily_df.head())

    print("\nPipeline execution completed successfully!")