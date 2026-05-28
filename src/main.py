"""
Main Entry Point

Run this file to build the official project.

Command:
    python -m src.main
"""

from src.config import (
    HOURLY_DATASET_PATH,
    DEFAULT_MAX_ROWS,
    DEFAULT_RANDOM_STATE,
)

from src.pipeline import build_hourly_dataset


def main() -> None:
    """
    Run the hourly dataset pipeline and save the final CSV.
    """

    dataset = build_hourly_dataset(
        max_rows=DEFAULT_MAX_ROWS,
        random_state=DEFAULT_RANDOM_STATE,
        save_output=True
    )

    print("Final hourly dataset created successfully.")
    print(f"Output file: {HOURLY_DATASET_PATH}")
    print(f"Final shape: {dataset.shape}")
    print(dataset.head())


if __name__ == "__main__":
    main()


#RUN ORDER
#python -m src.main
#python -m src.database.mysql_connection
#python -m src.database.mysql_loader
#python -m pytest tests/ -v
