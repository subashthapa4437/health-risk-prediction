# Lifestyle Clustering and User Segmentation Summary

## Purpose

This analysis used K-Means clustering to group user-day records based on lifestyle behavior patterns. The purpose was to identify behavioral segments such as active healthy lifestyles, sedentary high-stress lifestyles, low-sleep lifestyles, and moderate lifestyle patterns.

## Data Source

The clustering dataset was loaded from the MySQL relational database using SQL joins across hourly behavior, date, hour, daily health context, and weather context tables.

## Method

K-Means clustering was used because it is a widely used unsupervised learning method for segmenting records based on numeric behavioral features. Features were scaled using StandardScaler because K-Means is distance-based. The number of clusters was evaluated using inertia and silhouette score.

## Model Selection

Selected number of clusters: 2

| k | inertia | silhouette_score |
| --- | --- | --- |
| 2.0 | 14126.2115 | 0.294 |
| 3.0 | 12108.4868 | 0.2047 |
| 4.0 | 11074.5146 | 0.1771 |
| 5.0 | 10344.0234 | 0.1679 |
| 6.0 | 9948.0974 | 0.1496 |

## Cluster Profile Summary

| cluster_id | average_hourly_steps | daily_total_steps | daily_active_minutes | daily_sedentary_minutes | sleep_hours | sedentary_hours | screen_time_hours | caffeine_intake | stress_level | average_weather_risk | headache_rate | fatigue_rate | mild_illness_rate | average_health_score | high_risk_rate | record_count | cluster_name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 410.1191 | 9785.878 | 731.5518 | 600.1707 | 6.3215 | 10.0028 | 6.0412 | 2.0808 | 4.9027 | 0.2043 | 0.2378 | 0.4101 | 0.0015 | 82.0522 | 0.0413 | 656 | Active Healthy Lifestyle |
| 1 | 58.3711 | 1519.4411 | 146.0055 | 1189.4932 | 6.0165 | 19.8249 | 5.7669 | 1.9151 | 6.4942 | 0.1918 | 0.2904 | 0.4438 | 0.1616 | 58.5171 | 0.5043 | 365 | Sedentary High-Stress Lifestyle |

## Interpretation

The resulting clusters provide behavioral segments that can be used to understand different lifestyle patterns. These segments can support dashboard filtering, stakeholder interpretation, and targeted health-risk recommendations.

## Recommendation

The cluster labels should be loaded into MySQL and later connected to Power BI. This will allow dashboard users to compare health score, risk rate, activity, sleep, stress, and symptom outcomes by lifestyle segment.
