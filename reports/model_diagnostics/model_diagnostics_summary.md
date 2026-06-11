
# Health Risk Model Diagnostics Summary

## Purpose

This diagnostic analysis evaluates whether the health-risk classification model is stable and generalizes beyond one train/test split.

## Cross-Validation Method

Cross-validation method used: **GroupKFold**

## Best Cross-Validation Model

Best model by cross-validation: **Random Forest**

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | 95.92% | 0.50% |
| Precision | 90.38% | 2.43% |
| Recall | 88.90% | 2.92% |
| F1-Score | 89.63% | 2.67% |
| ROC-AUC | 99.03% | 0.17% |

## Best Train/Test Diagnostic Model

Best diagnostic model: **Gradient Boosting**

| Metric | Score |
|---|---:|
| Threshold | 0.25 |
| Accuracy | 94.94% |
| Precision | 88.58% |
| Recall | 86.48% |
| F1-Score | 87.52% |
| ROC-AUC | 98.69% |
| Train-Test F1 Gap | 0.0256 |

## Bootstrap 95% Confidence Intervals

| Metric | Mean | Lower 95% | Upper 95% |
|---|---:|---:|---:|
| accuracy | 94.95% | 94.37% | 95.42% |
| precision | 88.64% | 86.86% | 90.30% |
| recall | 86.47% | 84.60% | 88.29% |
| f1_score | 87.54% | 86.06% | 88.78% |
| roc_auc | 98.69% | 98.48% | 98.87% |

## Interpretation

Diagnostics were used to check model reliability, generalization, and overfitting.

A small train-test F1 gap indicates better generalization. A large gap indicates overfitting and should be discussed in the poster/report.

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
