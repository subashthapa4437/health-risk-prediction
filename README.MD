# 🏥 Predicting Health Risk from Digital Lifestyle Behavior Using Machine Learning and Behavioral Analytics

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MySQL](https://img.shields.io/badge/Database-MySQL%208.0-orange)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-purple)
![Pytest](https://img.shields.io/badge/Testing-Pytest-green)
![Power BI](https://img.shields.io/badge/Dashboard-Power%20BI-yellow)
![Status](https://img.shields.io/badge/Status-Capstone%20In%20Progress-yellow)

---

## 📌 Project Overview

This project is a **Master of Data Analytics capstone project** focused on predicting health risk using wearable activity data, lifestyle behavior indicators, environmental factors, statistical analysis, and machine learning models.

The project uses the **Fitbit Fitness Tracker Dataset** as the primary data source and enriches it with synthetic lifestyle variables and weather-related environmental features. The final system creates a cleaned and structured hourly health-risk dataset, stores it in MySQL, performs analysis and modeling, and prepares output tables for Power BI dashboard development.

> [!NOTE]
> The final dataset is generated at the **hourly level** because hourly data provides a strong balance between analytical detail, model usefulness, SQL performance, and dashboard usability.

---

## 🎯 Project Goal

The main goal of this project is to build a data-driven health risk prediction system that can analyze digital lifestyle behavior and identify patterns linked to higher health risk.

The system is designed to support:

* Health risk prediction
* Lifestyle behavior analysis
* Sleep and activity pattern analysis
* Stress and screen-time analysis
* Weather and environmental risk analysis
* Statistical hypothesis testing
* Machine learning classification
* Multi-output health outcome prediction
* Time-series health behavior monitoring
* Lifestyle clustering and segmentation
* Behavioral anomaly detection
* SQL-based storage and querying
* Power BI dashboard development

---

## ❓ Problem Statement

Wearable devices such as Fitbit collect useful information about physical activity, calories, intensity, and sleep. However, raw wearable data does not provide a complete picture of health risk because it does not directly include lifestyle and environmental factors such as screen time, caffeine intake, stress, fatigue, headache, illness symptoms, temperature, humidity, wind speed, or weather condition.

This project addresses that gap by combining Fitbit data with synthetic lifestyle variables and weather-related features to create a more complete behavioral health-risk prediction framework.

> [!IMPORTANT]
> The project does not rely only on raw Fitbit data. It extends the dataset with lifestyle, symptom, time-based, and environmental features to make the analysis more useful for statistical testing, machine learning, clustering, anomaly detection, and Power BI reporting.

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
| Minute-level data | Too large for early development and dashboard use  |
| Hourly data       | Best balance between detail, size, and performance |

---

## 🧠 Methodology

The project follows a structured analytics lifecycle:

```text
Raw Fitbit Data
      ↓
Data Cleaning and Preprocessing
      ↓
Hourly Feature Engineering
      ↓
Synthetic Lifestyle Feature Generation
      ↓
Weather and Environmental Feature Integration
      ↓
Health Score and Risk Label Creation
      ↓
MySQL Relational Database Loading
      ↓
EDA and Statistical Analysis
      ↓
Machine Learning and Multi-Output Prediction
      ↓
Model Diagnostics and Fit Evaluation
      ↓
Time-Series Analysis
      ↓
Lifestyle Clustering
      ↓
Behavioral Anomaly Detection
      ↓
Output Tables Loaded Back into MySQL
      ↓
Power BI Dashboard Development
```

---

## 🧪 Proposal Hypotheses

The statistical analysis is based on the three hypotheses stated in the project proposal.

### Hypothesis 1: Sleep and Health Risk

* **H₀:** Sleep length does not significantly affect the chances of headaches or fatigue.
* **H₁:** A shorter amount of sleep significantly raises the chances of headaches and fatigue.

### Hypothesis 2: Stress and Health Risk

* **H₀:** Stress level does not correlate with heightened health risk.
* **H₁:** Higher stress levels are significantly correlated with elevated health risk.

### Hypothesis 3: Screen Time and Tiredness

* **H₀:** There is no correlation between screen time and fatigue or mild illness.
* **H₁:** More time spent in front of a screen is linked to more tiredness and mild illness.

> [!TIP]
> Hypothesis testing is used to check whether the proposed lifestyle-health relationships are statistically meaningful. Machine learning is then used to evaluate whether these variables can jointly predict health risk and symptom outcomes.

---

## 🧠 Analytical Methods Used

| Analytical Requirement       | Project Implementation                                               |
| ---------------------------- | -------------------------------------------------------------------- |
| 📊 Statistical inference     | Correlation analysis, chi-square tests, odds ratio                   |
| 🤖 Predictive modeling       | Health risk classification model                                     |
| 🧮 Classification algorithms | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| 🎯 Multi-output prediction   | Predicts headache, fatigue, and mild illness together                |
| ⏱️ Time-series analysis      | Daily trends and rolling health behavior trends                      |
| 👥 Clustering / segmentation | K-Means lifestyle clustering                                         |
| 🚨 Anomaly detection         | Isolation Forest and Z-score anomaly detection                       |
| 🌦️ Environmental analysis   | Weather risk score and weather context                               |
| 🧪 Simulation                | Synthetic lifestyle and symptom variables                            |
| 📈 Dashboard preparation     | MySQL output tables for Power BI                                     |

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
* Rolling 6-hour steps
* Rolling 6-hour calories
* Rolling 6-hour intensity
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

> [!NOTE]
> These feature groups are used for EDA, statistical analysis, machine learning, clustering, anomaly detection, time-series analysis, SQL queries, and Power BI dashboard development.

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
├── models/
│   └── outputs/
│
├── reports/
│   ├── anomalies/
│   ├── clustering/
│   ├── figures/
│   ├── model_diagnostics/
│   ├── models/
│   ├── statistics/
│   └── time_series/
│
├── sql/
│   └── create_tables_mysql.sql
│
├── src/
│   ├── __init__.py
│   ├── app_runner.py
│   ├── config.py
│   ├── main.py
│   ├── pipeline.py
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── eda.py
│   │   ├── statistical_analysis.py
│   │   └── time_series_analysis.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_cleaning.py
│   │   ├── data_simulation.py
│   │   └── weather_integration.py
│   │
│   ├── database/
│   │   ├── __init__.py
│   │   ├── mysql_connection.py
│   │   ├── mysql_loader.py
│   │   └── model_output_loader.py
│   │
│   └── models/
│       ├── __init__.py
│       ├── health_risk_model.py
│       ├── multi_output_model.py
│       ├── model_diagnostics.py
│       ├── clustering.py
│       └── anomaly_detection.py
│
├── tests/
│   ├── conftest.py
│   ├── test_data_pipeline.py
│   ├── test_weather_integration.py
│   ├── test_mysql_loader.py
│   └── test_model_workflow.py
│
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 📁 Main Modules

| File                                   | Purpose                                                           |
| -------------------------------------- | ----------------------------------------------------------------- |
| `src/config.py`                        | Stores project paths, database settings, and public configuration |
| `src/main.py`                          | Main entry point to build the processed dataset                   |
| `src/pipeline.py`                      | Builds the final processed hourly health-risk dataset             |
| `src/app_runner.py`                    | Tkinter GUI runner for executing the full pipeline with buttons   |
| `src/data/data_cleaning.py`            | Cleans Fitbit activity and sleep data                             |
| `src/data/data_simulation.py`          | Generates synthetic lifestyle and symptom variables               |
| `src/data/weather_integration.py`      | Adds weather and environmental features                           |
| `src/database/mysql_connection.py`     | Tests MySQL connection                                            |
| `src/database/mysql_loader.py`         | Loads processed data into MySQL                                   |
| `src/database/model_output_loader.py`  | Loads model and analysis outputs into MySQL for Power BI          |
| `src/analysis/eda.py`                  | Performs exploratory data analysis                                |
| `src/analysis/statistical_analysis.py` | Tests proposal hypotheses and statistical relationships           |
| `src/analysis/time_series_analysis.py` | Creates daily and rolling health behavior trends                  |
| `src/models/health_risk_model.py`      | Builds health risk classification models                          |
| `src/models/multi_output_model.py`     | Predicts headache, fatigue, and mild illness together             |
| `src/models/model_diagnostics.py`      | Evaluates overfitting, underfitting, and model robustness         |
| `src/models/clustering.py`             | Performs K-Means lifestyle segmentation                           |
| `src/models/anomaly_detection.py`      | Detects unusual behavioral patterns                               |

---

## 🗄️ MySQL Database Design

The project uses MySQL to store the processed dataset in a relational structure.

### Database Name

```text
health_risk_db
```

### Core Tables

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
> This relational design avoids keeping everything in one flat file and makes the data easier to query, join, analyze, model, and connect to Power BI.

---

## 📈 Power BI Output Tables

After analysis and modeling, important output files are loaded back into MySQL so that Power BI can use them directly.

### Output Tables

```text
health_risk_model_predictions
multi_output_predictions
model_comparison
multi_output_target_metrics
time_series_daily_summary
time_series_rolling_summary
time_series_hourly_summary
lifestyle_cluster_assignments
lifestyle_cluster_profile
behavioral_anomaly_records
anomaly_detection_summary
anomaly_feature_profile
zscore_anomaly_summary
```

| Table                           | Purpose                                                       |
| ------------------------------- | ------------------------------------------------------------- |
| `health_risk_model_predictions` | Stores actual vs predicted health risk results                |
| `multi_output_predictions`      | Stores predicted headache, fatigue, and mild illness outcomes |
| `model_comparison`              | Stores model performance comparison                           |
| `multi_output_target_metrics`   | Stores per-target multi-output model performance              |
| `time_series_daily_summary`     | Stores daily health behavior trends                           |
| `time_series_rolling_summary`   | Stores 7-day rolling trend values                             |
| `time_series_hourly_summary`    | Stores hourly and time-period summaries                       |
| `lifestyle_cluster_assignments` | Stores lifestyle segment labels for user-day records          |
| `lifestyle_cluster_profile`     | Stores average feature profile for each cluster               |
| `behavioral_anomaly_records`    | Stores anomaly flags and anomaly scores                       |
| `anomaly_detection_summary`     | Stores overall anomaly summary                                |
| `anomaly_feature_profile`       | Compares normal and anomalous behavior                        |
| `zscore_anomaly_summary`        | Stores feature-level Z-score anomaly results                  |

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
matplotlib
scikit-learn
scipy
joblib
pytest
requests
mysql-connector-python
```

---

## 🔐 Configuration

Database settings are stored in:

```text
src/config.py
```

Example:

```python
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "your_mysql_password_here"
MYSQL_DATABASE = "health_risk_db"
```

> [!WARNING]
> Do not push real passwords, API keys, `.env` files, or private credentials to GitHub.

---

## 📥 How to Use the Data

Place the original Fitbit ZIP file inside:

```text
data/raw/
```

Expected file name:

```text
fitbit_raw_data.zip
```

The final processed dataset will be created automatically in:

```text
data/processed/
```

> [!IMPORTANT]
> The `data/raw/` and `data/processed/` folders are ignored by GitHub because they may contain large or private data files.

---

## ▶️ Option 1: Run the Project Using GUI

The easiest way to run the project is through the Tkinter GUI runner.

```bash
python -m src.app_runner
```

The GUI includes buttons for:

* Test Database Connection
* Build Dataset
* Load Dataset into MySQL
* Run EDA
* Run Statistical Analysis
* Run Health Risk Model
* Run Multi-Output Model
* Run Model Diagnostics
* Run Time-Series Analysis
* Run Lifestyle Clustering
* Run Anomaly Detection
* Load Outputs into MySQL
* Run Tests
* Run Full Pipeline

> [!TIP]
> Use **Run Full Pipeline** when you want to execute the complete project workflow in order.

---

## ▶️ Option 2: Run the Project Step by Step

### 1. Test MySQL Connection

```bash
python -m src.database.mysql_connection
```

Expected output:

```text
MySQL connection successful
```

### 2. Build Final Processed Dataset

```bash
python -m src.main
```

This generates:

```text
data/processed/health_risk_hourly_dataset.csv
```

### 3. Load Data into MySQL

```bash
python -m src.database.mysql_loader
```

### 4. Run EDA

```bash
python -m src.analysis.eda
```

### 5. Run Statistical Analysis

```bash
python -m src.analysis.statistical_analysis
```

### 6. Run Health Risk Prediction Model

```bash
python -m src.models.health_risk_model
```

### 7. Run Multi-Output Health Outcome Model

```bash
python -m src.models.multi_output_model
```

### 8. Run Model Diagnostics

```bash
python -m src.models.model_diagnostics
```

### 9. Run Time-Series Analysis

```bash
python -m src.analysis.time_series_analysis
```

### 10. Run Lifestyle Clustering

```bash
python -m src.models.clustering
```

### 11. Run Anomaly Detection

```bash
python -m src.models.anomaly_detection
```

### 12. Load Analysis and Model Outputs into MySQL

```bash
python -m src.database.model_output_loader
```

---

## 📊 Generated Reports and Outputs

Generated outputs are saved in the `reports/` folder.

```text
reports/statistics/
reports/models/
reports/model_diagnostics/
reports/time_series/
reports/clustering/
reports/anomalies/
reports/figures/
```

Saved machine learning model files are stored in:

```text
models/outputs/
```

### Main Outputs

| Output Folder                | Description                                                      |
| ---------------------------- | ---------------------------------------------------------------- |
| `reports/statistics/`        | Hypothesis test results, correlations, statistical summaries     |
| `reports/models/`            | Model comparison, predictions, classification reports            |
| `reports/model_diagnostics/` | Train/test comparison, learning curve values, validation results |
| `reports/time_series/`       | Daily trends, rolling trends, hourly summaries                   |
| `reports/clustering/`        | Cluster assignments, cluster profile summaries                   |
| `reports/anomalies/`         | Anomaly records, anomaly summaries, Z-score results              |
| `reports/figures/`           | Saved charts for report and dashboard evidence                   |

---

## ✅ How to Run Tests

Run all tests using:

```bash
python -m pytest tests/ -v
```

The tests validate:

* Data pipeline logic
* Weather integration logic
* MySQL transformation logic
* Model preprocessing workflow
* Multi-output model preparation
* Clustering preparation
* Anomaly detection preparation

Expected output:

```text
8 passed
```

> [!NOTE]
> Some tests use sample DataFrames and do not require live API calls or direct production database writes.

---

## 📊 Power BI Dashboard Preparation

The final dashboard should connect Power BI to the MySQL database and use both core database tables and generated output tables.

Recommended dashboard sections:

* Health risk overview
* Health score and risk distribution
* Activity and sedentary behavior
* Sleep, stress, and screen time
* Weather and environmental risk
* Health risk prediction results
* Multi-output symptom prediction
* Model performance comparison
* Lifestyle clusters
* Behavioral anomalies
* Time-series health trends

> [!IMPORTANT]
> Run `python -m src.database.model_output_loader` before connecting Power BI if you want model predictions, clustering labels, time-series summaries, and anomaly results available in MySQL.

---

## 🚫 Files Not to Push to GitHub

The following files and folders should not be pushed:

```text
data/raw/
data/processed/
models/outputs/
.env
__pycache__/
.pytest_cache/
*.pyc
```

These should be ignored using `.gitignore`.

> [!WARNING]
> Do not push private credentials, API keys, database passwords, or raw private data to GitHub.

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
* Exploratory data analysis
* Statistical hypothesis testing
* Health risk prediction model
* Multi-output health outcome model
* Model diagnostics and fit evaluation
* Time-series analysis
* Lifestyle clustering
* Behavioral anomaly detection
* Output loader for Power BI tables
* Tkinter GUI project runner
* Simple model workflow tests

### Upcoming Work

* Final Power BI dashboard development
* Dashboard screenshots and report integration
* Final capstone report
* Final presentation preparation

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

This project builds a complete analytics pipeline for digital lifestyle-based health risk prediction. It transforms raw Fitbit data into a cleaned, enriched, SQL-ready, and model-ready dataset by adding synthetic lifestyle variables, environmental weather features, rolling time-series features, and health risk labels.

The project now supports exploratory analysis, statistical hypothesis testing, machine learning prediction, multi-output symptom prediction, model diagnostics, time-series analysis, clustering, anomaly detection, MySQL output loading, GUI-based execution, and future Power BI dashboard development.
