# Model Diagnostics and Fit Evaluation Summary

## Purpose

Model diagnostics were conducted to evaluate whether the trained models were overfitting, underfitting, or generalizing well. This step supports the capstone requirement for diagnostics, model evaluation, and robustness assessment.

## Methods Used

- Train vs test F1-score comparison
- Train/test performance gap analysis
- Five-fold cross-validation for health risk models
- Learning curve for the best health risk model
- Validation curve for Random Forest max_depth
- Validation curve for Gradient Boosting learning_rate
- Multi-output train vs test mean F1 comparison

## Health Risk Model Diagnostics

| model_name | train_f1 | test_accuracy | test_precision | test_recall | test_f1 | roc_auc | train_test_f1_gap | cv_f1_mean | cv_f1_std | fit_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9944 | 0.994 | 0.9785 | 0.993 | 0.9857 | 0.9998 | 0.0087 | 0.8952 | 0.0657 | Potentially unstable across validation folds |
| Gradient Boosting | 0.9802 | 0.9919 | 0.9909 | 0.9702 | 0.9804 | 0.9995 | -0.0002 | 0.9244 | 0.0294 | Acceptable fit |
| Logistic Regression | 0.9825 | 0.9896 | 0.9535 | 0.999 | 0.9757 | 0.9999 | 0.0068 | 0.9695 | 0.0135 | Acceptable fit |
| Decision Tree | 0.9568 | 0.9755 | 0.9073 | 0.9831 | 0.9437 | 0.9913 | 0.013 | 0.8306 | 0.0549 | Potentially unstable across validation folds |

## Multi-Output Model Diagnostics

| model_name | subset_accuracy | hamming_loss | train_mean_f1 | test_mean_f1 | train_test_f1_gap | fit_status |
| --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | Acceptable fit |
| Random Forest | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | Acceptable fit |
| Gradient Boosting | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | Acceptable fit |
| Logistic Regression | 0.7451 | 0.0983 | 0.8093 | 0.7958 | 0.0136 | Acceptable fit |

## Best Models

- Best health risk model: Random Forest
- Best multi-output model: Decision Tree

## Interpretation

Models with a large gap between training and testing F1-score may indicate overfitting. Models with low training and testing scores may indicate underfitting. Cross-validation results help assess whether model performance is stable across different folds. Learning curves and validation curves provide additional evidence about whether model complexity is appropriate.

## Recommendation

The final model should be selected not only by the highest test F1-score, but also by acceptable train/test gap, stable cross-validation performance, and clear interpretability for the capstone report and Power BI dashboard.
