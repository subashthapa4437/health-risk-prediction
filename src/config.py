"""
Global Project Configuration

This file stores shared project paths and database configuration.

It is used by:
- data pipeline
- MySQL connection
- SQL loader
- future machine learning scripts
- future dashboard/export scripts
"""

from pathlib import Path


# ============================================================
# ROOT PROJECT PATH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]


# ============================================================
# DATA PATHS
# ============================================================

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_ZIP_PATH = RAW_DATA_DIR / "fitbit_raw_data.zip"
HOURLY_DATASET_PATH = PROCESSED_DATA_DIR / "health_risk_hourly_dataset.csv"


# ============================================================
# SQL PATHS
# ============================================================

SQL_SCRIPTS_DIR = ROOT_DIR / "src"/ "database" / "sql"
CREATE_TABLES_MYSQL_PATH = SQL_SCRIPTS_DIR / "create_tables.sql"


# ============================================================
# FUTURE MODEL PATHS
# ============================================================

MODEL_DIR = ROOT_DIR / "models"
MODEL_OUTPUT_DIR = MODEL_DIR / "outputs"


# ============================================================
# DEFAULT PIPELINE SETTINGS
# ============================================================

DEFAULT_RANDOM_STATE = 42
DEFAULT_MAX_ROWS = 30000


# ============================================================
# MYSQL CONFIGURATION
# ============================================================

MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_DATABASE = "health_risk_db"

# Password is stored separately so it is not pushed to GitHub.
try:
    from src.config_private import MYSQL_PASSWORD
except ImportError:
    MYSQL_PASSWORD = ""


MYSQL_SERVER_CONFIG = {
    "host": MYSQL_HOST,
    "port": MYSQL_PORT,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
}


MYSQL_DATABASE_CONFIG = {
    "host": MYSQL_HOST,
    "port": MYSQL_PORT,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
    "database": MYSQL_DATABASE,
}

# ============================================================
# OPENWEATHER API CONFIGURATION
# ============================================================

WEATHER_CITY = "Niagara Falls"
WEATHER_COUNTRY_CODE = "CA"
WEATHER_UNITS = "metric"

# Keep False by default so the project still runs without paid historical API access.
# Change to True when you want to call OpenWeather API.
USE_OPENWEATHER_API = False

WEATHER_CACHE_PATH = PROCESSED_DATA_DIR / "weather_context.csv"

try:
    from src.config_private import OPENWEATHER_API_KEY
except ImportError:
    OPENWEATHER_API_KEY = ""

# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
SQL_SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)