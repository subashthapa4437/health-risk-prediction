
# Health Risk Model Diagnostics Summary

## Purpose

This diagnostic analysis evaluates whether the health-risk classification model is stable and generalizes beyond one train/test split.

## Cross-Validation Method

Cross-validation method used: **GroupKFold**

## Best Cross-Validation Model

Best model by cross-validation: **Logistic Regression**

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | 81.61% | 3.49% |
| Precision | 54.66% | 9.75% |
| Recall | 79.11% | 5.41% |
| F1-Score | 63.88% | 6.74% |
| ROC-AUC | 86.71% | 0.27% |

## Best Train/Test Diagnostic Model

Best diagnostic model: **Logistic Regression**

| Metric | Score |
|---|---:|
| Threshold | 0.60 |
| Accuracy | 85.33% |
| Precision | 61.52% |
| Recall | 76.15% |
| F1-Score | 68.06% |
| ROC-AUC | 88.45% |
| Train-Test F1 Gap | -1.16% |

## Bootstrap 95% Confidence Intervals

| Metric | Mean | Lower 95% | Upper 95% |
|---|---:|---:|---:|
| accuracy | 85.34% | 84.40% | 86.20% |
| precision | 61.56% | 59.26% | 63.62% |
| recall | 76.13% | 73.76% | 78.29% |
| f1_score | 68.07% | 66.08% | 69.83% |
| roc_auc | 88.46% | 87.40% | 89.51% |

## Interpretation

Hyperparameter tuning produced only marginal improvement, so diagnostics were used to confirm model stability. The results help show whether the model is reliable, whether overfitting is present, and whether the selected model generalizes beyond a single split.

## Diagnostic Outputs

- Cross-validation comparison
- Train vs test F1 comparison
- Bootstrap confidence intervals
- Learning curve
- Validation curve
- Calibration curve
- ROC curve
- Confusion matrix
- Feature importance
