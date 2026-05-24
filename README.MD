# Health Risk Prediction

## Project Overview

Health Risk Prediction is a machine learning and behavioral analytics system designed to analyze wearable health data collected from Fitbit devices along with simulated health-related behavioral data. The project aims to identify behavioral patterns, predict potential health risks, and provide data-driven insights through predictive analytics and visualization dashboards.

The system integrates data engineering, SQL database management, machine learning, anomaly detection, behavioral analytics, and Power BI visualization into a unified analytics framework.

---

# Problem Statement

Wearable devices continuously generate large amounts of behavioral and physiological data such as physical activity, sleep duration, calorie expenditure, sedentary behavior, and heart rate measurements. However, extracting meaningful health insights from these datasets remains a major challenge.

This project focuses on building a predictive analytics framework capable of:
- identifying behavioral health patterns
- detecting abnormal activity trends
- predicting potential health risks
- supporting proactive health monitoring

---

# Project Objectives

- Prepare and preprocess Fitbit wearable datasets
- Generate simulated behavioral health data
- Store structured datasets in MySQL database
- Perform exploratory data analysis (EDA)
- Build predictive machine learning models
- Detect anomalies in wearable behavior
- Analyze behavioral trends over time
- Visualize insights using Power BI dashboards
- Implement an end-to-end analytics pipeline

---

# Scope of the Project

The project includes:
- Data cleaning and preprocessing
- SQL database integration
- Simulated data generation
- Machine learning model development
- Behavioral clustering
- Health risk prediction
- Dashboard development
- Agile Scrum project management

The project does not include:
- Real-time IoT streaming
- Live wearable device integration
- Clinical diagnosis systems

---

# Dataset Information

## Fitbit Dataset

The project uses Fitbit wearable device datasets containing:
- Daily activity data
- Sleep tracking data
- Heart rate measurements
- Calories burned
- Sedentary activity
- Step counts
- Physical activity metrics

## Simulated Dataset

Additional synthetic behavioral health data is generated to:
- increase dataset diversity
- improve machine learning training
- simulate additional health-risk scenarios
- support predictive analytics experiments

---

# System Architecture

```text
Raw CSV/Excel Files
        ↓
Python Data Cleaning & Preprocessing
        ↓
Simulated Data Generation
        ↓
Merged Clean Dataset
        ↓
MySQL Database Storage
        ↓
Machine Learning & Analytics
        ↓
Power BI Dashboard Visualization

---
