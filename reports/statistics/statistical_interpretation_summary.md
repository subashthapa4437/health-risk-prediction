# Statistical Analysis Summary

## Data Source

The statistical analysis was performed using data loaded from the MySQL relational database. The analysis dataset was created using SQL joins across hourly behavior, dates, hours, daily health context, and weather context tables.

## Purpose

This statistical analysis tested the three formal hypotheses defined in the project proposal. The analysis examined whether sleep, stress, and screen time are associated with health risk and symptom outcomes such as headache, fatigue, and mild illness.

## Proposal Hypotheses

### Hypothesis 1: Sleep and Health Risk

- H0: Sleep length does not significantly affect headache or fatigue.
- H1: Shorter sleep increases the chances of headache and fatigue.

### Hypothesis 2: Stress and Health Risk

- H0: Stress level does not correlate with heightened health risk.
- H1: Higher stress levels are significantly correlated with elevated health risk.

### Hypothesis 3: Screen Time and Tiredness

- H0: Screen time has no correlation with fatigue or mild illness.
- H1: More screen time is linked to more fatigue and mild illness.

## Methods Used

- Chi-square tests were used for binary symptom outcomes.
- Odds ratios were used to compare likelihood of symptoms between groups.
- Pearson and Spearman correlations were used for stress and health-risk relationships.
- Group summaries were used to support practical interpretation.

## Strongest Positive Correlations with Health Score

| feature | pearson_correlation | pearson_p_value | spearman_correlation | spearman_p_value | sample_size |
| --- | --- | --- | --- | --- | --- |
| DailyActiveMinutes | 0.7422 | 0.0 | 0.7712 | 0.0 | 24084 |
| is_active_hour | 0.5641 | 0.0 | 0.5646 | 0.0 | 24084 |
| DailyTotalSteps | 0.5423 | 0.0 | 0.5749 | 0.0 | 24084 |
| DailyCalories | 0.4512 | 0.0 | 0.4527 | 0.0 | 24084 |
| rolling_6hr_intensity | 0.4509 | 0.0 | 0.5798 | 0.0 | 24084 |

## Strongest Negative Correlations with Health Score

| feature | pearson_correlation | pearson_p_value | spearman_correlation | spearman_p_value | sample_size |
| --- | --- | --- | --- | --- | --- |
| sedentary_hours | -0.8122 | 0.0 | -0.8295 | 0.0 | 24084 |
| DailySedentaryMinutes | -0.8122 | 0.0 | -0.8295 | 0.0 | 24084 |
| stress_level | -0.7767 | 0.0 | -0.7794 | 0.0 | 24084 |
| is_sedentary_hour | -0.5641 | 0.0 | -0.5646 | 0.0 | 24084 |
| hourly_behavior_risk | -0.5307 | 0.0 | -0.5197 | 0.0 | 24084 |

## Proposal Hypothesis Test Results

| hypothesis | test_type | outcome | p_value | odds_ratio | significant_at_0_05 | decision | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hypothesis 1A: Sleep and Headache | Chi-square test | headache | 0.0 | 2.7126 | True | Reject H0 | Statistically significant association found. Low Sleep has an outcome rate of 42.40% for headache, compared with 21.34% for Normal Sleep. Odds ratio = 2.7126, which indicates higher odds in exposed group. |
| Hypothesis 1B: Sleep and Fatigue | Chi-square test | fatigue | 0.0 | 53552.3526 | True | Reject H0 | Statistically significant association found. Low Sleep has an outcome rate of 100.00% for fatigue, compared with 20.17% for Normal Sleep. Odds ratio = 53552.3526, which indicates higher odds in exposed group. |
| Hypothesis 2: Stress and Health Risk | Pearson and Spearman correlation | health_score / health_risk_binary | nan | nan | True | Reject H0 | Statistically significant relationship found between stress level and health risk indicators. This supports the alternative hypothesis that stress is associated with elevated health risk. |
| Hypothesis 3A: Screen Time and Fatigue | Chi-square test | fatigue | 0.0 | 3.5814 | True | Reject H0 | Statistically significant association found. High Screen Time has an outcome rate of 66.08% for fatigue, compared with 35.22% for Low Screen Time. Odds ratio = 3.5814, which indicates higher odds in exposed group. |
| Hypothesis 3B: Screen Time and Mild Illness | Chi-square test | mild_illness | 0.098738 | 0.865 | False | Fail to reject H0 | No statistically significant association found between screen_time_group and mild_illness at the 0.05 significance level. |

## Significant Findings

| hypothesis | null_hypothesis | alternative_hypothesis | test_type | group_column | exposed_group | reference_group | outcome | exposed_group_size | reference_group_size | exposed_outcome_rate | reference_outcome_rate | chi_square_statistic | p_value | odds_ratio | significant_at_0_05 | decision | interpretation | feature | sample_size | pearson_corr_stress_health_score | pearson_p_value_health_score | spearman_corr_stress_health_score | spearman_p_value_health_score | spearman_corr_stress_binary_risk | spearman_p_value_binary_risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hypothesis 1A: Sleep and Headache | Sleep length does not significantly affect the chances of headaches. | Shorter sleep significantly increases the chances of headaches. | Chi-square test | sleep_group | Low Sleep | Normal Sleep | headache | 6767.0 | 7020.0 | 0.424 | 0.2134 | 705.0179 | 0.0 | 2.7126 | True | Reject H0 | Statistically significant association found. Low Sleep has an outcome rate of 42.40% for headache, compared with 21.34% for Normal Sleep. Odds ratio = 2.7126, which indicates higher odds in exposed group. | nan | nan | nan | nan | nan | nan | nan | nan |
| Hypothesis 1B: Sleep and Fatigue | Sleep length does not significantly affect the chances of fatigue. | Shorter sleep significantly increases the chances of fatigue. | Chi-square test | sleep_group | Low Sleep | Normal Sleep | fatigue | 6767.0 | 7020.0 | 1.0 | 0.2017 | 9098.2216 | 0.0 | 53552.3526 | True | Reject H0 | Statistically significant association found. Low Sleep has an outcome rate of 100.00% for fatigue, compared with 20.17% for Normal Sleep. Odds ratio = 53552.3526, which indicates higher odds in exposed group. | nan | nan | nan | nan | nan | nan | nan | nan |
| Hypothesis 2: Stress and Health Risk | Stress level does not correlate with heightened health risk. | Higher stress levels are significantly correlated with elevated health risk. | Pearson and Spearman correlation | nan | nan | nan | health_score / health_risk_binary | nan | nan | nan | nan | nan | nan | nan | True | Reject H0 | Statistically significant relationship found between stress level and health risk indicators. This supports the alternative hypothesis that stress is associated with elevated health risk. | stress_level | 24084.0 | -0.7767 | 0.0 | -0.7794 | 0.0 | 0.5199 | 0.0 |
| Hypothesis 3A: Screen Time and Fatigue | There is no association between screen time and fatigue. | Higher screen time is associated with greater fatigue. | Chi-square test | screen_time_group | High Screen Time | Low Screen Time | fatigue | 6609.0 | 4131.0 | 0.6608 | 0.3522 | 973.7189 | 0.0 | 3.5814 | True | Reject H0 | Statistically significant association found. High Screen Time has an outcome rate of 66.08% for fatigue, compared with 35.22% for Low Screen Time. Odds ratio = 3.5814, which indicates higher odds in exposed group. | nan | nan | nan | nan | nan | nan | nan | nan |

## Interpretation

The statistical findings help determine whether key lifestyle variables are meaningfully associated with health risk and symptom outcomes. These results support the next modeling phase by helping justify the inclusion of sleep, stress, screen time, activity, and weather-related variables as candidate predictors.

## Recommendation

The machine learning phase should include sleep hours, stress level, screen time, sedentary behavior, activity intensity, rolling activity features, and weather-risk features. These variables align with the proposal hypotheses and support the goal of predicting health risk from digital lifestyle behavior.

## Limitations

Some lifestyle and symptom variables were synthetically generated because the original Fitbit dataset does not include screen time, stress, fatigue, headache, or mild illness. Therefore, statistical results should be interpreted as analytical simulation findings, not clinical conclusions.
