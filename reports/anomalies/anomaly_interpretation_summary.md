# Behavioral Anomaly Detection Summary

## Purpose

This analysis detected unusual lifestyle and health-behavior patterns using Isolation Forest and Z-score anomaly detection. The purpose was to identify significant behavioral shifts that may indicate higher health risk.

## Data Source

The anomaly detection dataset was loaded from the MySQL relational database using SQL joins across hourly behavior, date, hour, daily health context, and weather context tables.

## Methods Used

- Isolation Forest was used to detect multivariate behavioral anomalies.
- Z-score analysis was used to detect feature-level unusual values.
- Analysis was performed at user-day level for clear interpretation.

## Overall Anomaly Summary

| total_user_day_records | isolation_forest_anomaly_count | isolation_forest_anomaly_rate | zscore_anomaly_count | zscore_anomaly_rate | average_health_score_normal | average_health_score_anomaly | high_risk_rate_normal | high_risk_rate_anomaly | average_stress_normal | average_stress_anomaly | average_sleep_normal | average_sleep_anomaly |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1021.0 | 51.0 | 0.05 | 52.0 | 0.0509 | 73.2944 | 80.1849 | 0.2103 | 0.1405 | 5.5024 | 4.8882 | 6.2171 | 6.1243 |

## Normal vs Anomaly Feature Profile

| is_anomaly | average_health_score | high_risk_rate | daily_total_steps | daily_active_minutes | daily_sedentary_minutes | sleep_hours | sedentary_hours | screen_time_hours | caffeine_intake | stress_level | headache_rate | fatigue_rate | mild_illness_rate | average_weather_risk | record_type |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 73.2944 | 0.2103 | 6410.567 | 514.4423 | 819.4753 | 6.2171 | 13.6579 | 5.94 | 2.0093 | 5.5024 | 0.2546 | 0.4237 | 0.0588 | 0.183 | Normal |
| 1 | 80.1849 | 0.1405 | 14821.2157 | 670.2157 | 646.7843 | 6.1243 | 10.7797 | 6.0033 | 2.2549 | 4.8882 | 0.2941 | 0.3922 | 0.0588 | 0.5196 | Anomaly |

## Z-Score Anomaly Summary

| feature | zscore_threshold | anomaly_count | anomaly_rate | max_absolute_zscore |
| --- | --- | --- | --- | --- |
| average_weather_risk | 3.0 | 32 | 0.0313 | 3.0361 |
| daily_total_steps | 3.0 | 8 | 0.0078 | 5.4815 |
| total_daily_steps_from_hourly | 3.0 | 8 | 0.0078 | 5.456 |
| average_hourly_steps | 3.0 | 7 | 0.0069 | 5.4449 |
| average_hourly_calories | 3.0 | 7 | 0.0069 | 3.558 |
| average_rolling_6hr_steps | 3.0 | 7 | 0.0069 | 4.4926 |
| average_total_intensity | 3.0 | 5 | 0.0049 | 3.9295 |
| daily_calories | 3.0 | 5 | 0.0049 | 3.3795 |
| screen_time_hours | 3.0 | 3 | 0.0029 | 3.0994 |
| sleep_hours | 3.0 | 3 | 0.0029 | 4.054 |

## Interpretation

Anomaly records represent unusual daily lifestyle patterns compared with the rest of the dataset. These may include abnormal combinations of low activity, high sedentary time, poor sleep, high screen time, or high stress. The anomaly output can support dashboard alerts and future decision-support monitoring.

## Recommendation

Anomaly labels should be loaded into MySQL and connected to Power BI. The dashboard can then show anomaly rate over time, high-risk anomaly records, and lifestyle factors most associated with unusual behavior.
