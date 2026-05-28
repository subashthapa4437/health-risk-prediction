# 🏥 Predicting Health Risk from Digital Lifestyle Behavior Using Machine Learning and Behavioral Analytics

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MySQL](https://img.shields.io/badge/Database-MySQL%208.0-orange)
![Pytest](https://img.shields.io/badge/Testing-Pytest-green)
![Status](https://img.shields.io/badge/Status-Capstone%20In%20Progress-yellow)

---

## 📌 Project Overview

This project is a **Master of Data Analytics capstone project** focused on predicting health risk using wearable activity data, lifestyle behavior indicators, environmental factors, and machine learning-ready features.

The project uses the **Fitbit Fitness Tracker Dataset** as the primary data source and enriches it with synthetic lifestyle variables and weather-related environmental features. The final output is a cleaned and structured hourly health-risk dataset that can be used for SQL analysis, machine learning, clustering, anomaly detection, time-series analysis, and Power BI dashboard development.

> [!NOTE]
> The final dataset is generated at the **hourly level** because hourly data provides a strong balance between analytical detail and system performance.

---

## 🎯 Project Goal

The main goal of this project is to build a data-driven health risk prediction system that can analyze digital lifestyle behavior and identify patterns linked to higher health risk.

The system is designed to support:

* Health risk prediction
* Lifestyle behavior analysis
* Sleep and activity pattern analysis
* Weather and environmental risk analysis
* SQL-based data storage and querying
* Future machine learning and dashboard development

---

## ❓ Problem Statement

Wearable devices such as Fitbit collect useful information about physical activity, calories, intensity, and sleep. However, raw wearable data does not provide a complete picture of health risk because it does not directly include lifestyle and environmental factors such as screen time, caffeine intake, stress, fatigue, headache, illness symptoms, temperature, humidity, wind speed, or weather condition.

This project addresses that gap by combining Fitbit data with synthetic lifestyle variables and weather-related features to create a more complete behavioral health risk prediction framework.

> [!IMPORTANT]
> The project does not rely only on raw Fitbit data. It extends the dataset with lifestyle, symptom, and environmental features to make the analysis more realistic and useful for health-risk prediction.

---

## 📊 Dataset Used

The project uses the **Fitbit Fitness Tracker Dataset** as the main data source.

### Main Fitbit Files Used

```text
hourlySteps_merged.csv
hourlyCalories_merged.csv
hourlyIntensities_merged.csv
dailyActivity_merged.csv
minuteSleep_merged.csv
```

### Final Processed Dataset

```text
data/processed/health_risk_hourly_dataset.csv
```

| Dataset Level     | Reason                                             |
| ----------------- | -------------------------------------------------- |
| Daily data        | Too small for strong SQL, dashboard, and ML work   |
| Minute-level data | Too large for early development                    |
| Hourly data       | Best balance between detail, size, and performance |

---

## 🧠 Methodology

The project follows a structured analytics lifecycle:

1. Raw Fitbit data collection
2. Data cleaning and preprocessing
3. Hourly feature engineering
4. Daily sleep and lifestyle context creation
5. Synthetic lifestyle feature generation
6. Weather and environmental feature integration
7. Health score and risk label creation
8. MySQL relational database design
9. Data loading into MySQL
10. Unit testing and validation

---

## 🧩 Key Features Created

### Time-Based Features

* Activity hour
* Activity date
* Hour of day
* Day of week
* Weekend flag
* Time period

### Activity and Behavior Features

* Steps
* Calories
* Total intensity
* Average intensity
* Active hour flag
* Sedentary hour flag
* High intensity hour flag
* Calories per step
* Hourly behavior risk

### Daily Health Context Features

* Daily total steps
* Daily calories
* Daily sedentary minutes
* Daily active minutes
* Sleep duration
* Sleep efficiency
* Sleep hours
* Sedentary hours

### Synthetic Lifestyle Features

* Screen time
* Caffeine intake
* Stress level
* Fatigue
* Headache
* Mild illness

### Weather and Environmental Features

* Temperature
* Humidity
* Pressure
* Wind speed
* Weather condition
* Heat risk flag
* Humidity risk flag
* Wind risk flag
* Rain flag
* Weather risk score

### Target Variables

* Health score
* Health risk level
* Health risk binary

> [!TIP]
> These feature groups are useful later for EDA, machine learning, clustering, anomaly detection, time-series analysis, SQL queries, and Power BI dashboards.

---

## 🌦️ OpenWeather API and Environmental Data

OpenWeather API was included to add environmental context to the health risk prediction system. Since Fitbit data mainly contains wearable activity and sleep information, weather features were added to understand how external conditions may affect physical activity, fatigue, and health risk.

The project supports real OpenWeather API data when an API key is available. It also includes a simulated weather fallback so the pipeline remains reproducible even without API access or historical weather availability.

> [!NOTE]
> If OpenWeather API access is not available, the project automatically uses simulated weather data so that all team members can still run the pipeline successfully.

---

## 🏗️ Project Structure

```text
health-risk-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── development_summary.md
│
├── sql/
│   └── create_tables_mysql.sql
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── config_private.py
│   ├── main.py
│   ├── pipeline.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_cleaning.py
│   │   ├── data_simulation.py
│   │   └── weather_integration.py
│   │
│   └── database/
│       ├── __init__.py
│       ├── mysql_connection.py
│       └── mysql_loader.py
│
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_weather_integration.py
│   └── test_mysql_loader.py
│
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 📁 Main Modules

| File                               | Purpose                                                       |
| ---------------------------------- | ------------------------------------------------------------- |
| `src/config.py`                    | Stores project paths and public configuration                 |
| `src/config_private.py`            | Stores private credentials such as MySQL password and API key |
| `src/main.py`                      | Main entry point to run the data pipeline                     |
| `src/pipeline.py`                  | Builds the final processed hourly dataset                     |
| `src/data/data_cleaning.py`        | Cleans Fitbit activity and sleep data                         |
| `src/data/data_simulation.py`      | Generates synthetic lifestyle and symptom variables           |
| `src/data/weather_integration.py`  | Adds weather and environmental features                       |
| `src/database/mysql_connection.py` | Tests MySQL connection                                        |
| `src/database/mysql_loader.py`     | Loads processed data into MySQL                               |
| `sql/create_tables_mysql.sql`      | Creates MySQL database tables                                 |

---

## 🗄️ MySQL Database Design

The project uses MySQL to store the processed dataset in a relational structure.

### Database Name

```text
health_risk_db
```

### Tables

```text
users
dates
hours
weather_context
daily_health_context
hourly_behavior
```

| Table                  | Description                                                             |
| ---------------------- | ----------------------------------------------------------------------- |
| `users`                | Stores unique Fitbit user IDs                                           |
| `dates`                | Stores activity date, day of week, and weekend information              |
| `hours`                | Stores hour of day and time period                                      |
| `weather_context`      | Stores weather and environmental variables                              |
| `daily_health_context` | Stores sleep, stress, lifestyle, and symptom data                       |
| `hourly_behavior`      | Stores hourly activity, rolling features, health score, and risk labels |

> [!TIP]
> This relational design avoids keeping everything in one flat file and makes the data easier to query, join, analyze, and connect to Power BI.

---

## ⚙️ Requirements

Install the required packages using:

```bash
pip install -r requirements.txt
```

### Main Packages

```text
pandas
numpy
scikit-learn
pytest
requests
mysql-connector-python
```

---

## 🔐 Private Configuration

Create a local private configuration file:

```text
src/config_private.py
```

Add your credentials:

```python
MYSQL_PASSWORD = "your_mysql_password_here"
OPENWEATHER_API_KEY = "your_openweather_api_key_here"
```

> [!WARNING]
> Do not push `src/config_private.py` to GitHub. This file contains private credentials.

---

## 📥 How to Use the Data

Place the original Fitbit ZIP file inside:

```text
data/raw/
```

Expected file name:

```text
mturkfitbit_export_3.12.16-4.11.16.zip
```

The final processed dataset will be created automatically in:

```text
data/processed/
```

> [!IMPORTANT]
> The `data/raw/` and `data/processed/` folders are ignored by GitHub because they may contain large or private data files.

---

## ▶️ How to Run the Data Pipeline

Run the following command from the project root:

```bash
python -m src.main
```

This generates:

```text
data/processed/health_risk_hourly_dataset.csv
```

---

## 🔌 How to Test MySQL Connection

Run:

```bash
python -m src.database.mysql_connection
```

Expected output should confirm:

```text
MySQL connection successful
```

---

## 🗃️ How to Load Data into MySQL

After generating the processed dataset, run:

```bash
python -m src.database.mysql_loader
```

This command will:

* Create the MySQL database if it does not exist
* Execute the SQL schema
* Create all database tables
* Load processed data into MySQL
* Print table row counts

---

## ✅ How to Run Tests

Run all tests using:

```bash
python -m pytest tests/ -v
```

The tests validate:

* Data cleaning logic
* Feature engineering logic
* Synthetic data generation
* Weather integration
* MySQL transformation logic

> [!NOTE]
> The weather and MySQL loader tests are designed to test transformation logic without depending on live API calls or writing directly to the production database.

---

## 🚫 Files Not to Push to GitHub

The following files and folders should not be pushed:

```text
src/config_private.py
data/raw/
data/processed/
.env
__pycache__/
.pytest_cache/
```

These are ignored using `.gitignore`.

---

## 🧪 Current Project Status

### Completed

* Data cleaning pipeline
* Synthetic lifestyle feature generation
* Weather feature integration
* Health score creation
* Final hourly dataset generation
* MySQL connection setup
* MySQL schema design
* MySQL data loading pipeline
* Unit testing

### Upcoming Work

* Exploratory data analysis
* Statistical analysis
* Machine learning modeling
* Clustering and segmentation
* Anomaly detection
* Time-series analysis
* Power BI dashboard development
* Final report and presentation

---

## 👥 Team Workflow

Recommended development workflow:

```bash
git checkout main
git pull origin main
git checkout -b feature/your-task-name
python -m pytest tests/ -v
```

After completing work:

```bash
git add .
git commit -m "Your commit message"
git push origin feature/your-task-name
```

Create a pull request and request peer review before merging into `main`.

> [!IMPORTANT]
> Always run tests before pushing code or creating a pull request.

---

## 📌 Summary

This project builds a complete data engineering foundation for digital lifestyle-based health risk prediction. It transforms raw Fitbit data into a cleaned, enriched, and SQL-ready dataset by adding synthetic lifestyle variables, environmental weather features, rolling time-series features, and health risk labels. The project is now ready for advanced analytics, machine learning, dashboard development, and final capstone reporting.
