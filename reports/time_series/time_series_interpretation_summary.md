# Time-Series Health and Behavior Analysis Summary

## Purpose

This analysis examined how health score, high-risk rate, activity, sleep, stress, screen time, symptoms, and weather risk changed over time. The purpose was to monitor behavioral health trends and support the project requirement for time-series analysis.

## Data Source

The time-series dataset was loaded from the MySQL relational database using SQL joins across hourly behavior, date, hour, daily health context, and weather context tables.

## Date Range

- Start date: 2016-03-12
- End date: 2016-04-12
- Number of daily records: 32

## Key Time-Series Findings

- Highest average health score occurred on 2016-03-17 with an average score of 78.2833.
- Lowest average health score occurred on 2016-04-10 with an average score of 67.9952.
- Highest high-risk rate occurred on 2016-03-20 with a rate of 0.3194.
- Best health score time period was hour 12 (Afternoon) with an average score of 75.093.
- Highest risk time period was hour 5 (Morning) with a high-risk rate of 0.297.

## Interpretation

The time-series results show that health behavior and health risk change over time. Daily and rolling averages help identify broader patterns that may not be visible from individual hourly records. These outputs can support Power BI trend dashboards and later anomaly detection.

## Recommendation

The project should use daily trend metrics, rolling average health score, high-risk rate, stress trend, sleep trend, and activity trend in the final dashboard. These indicators can help stakeholders monitor changes in lifestyle behavior and identify days or time periods with higher health risk.
