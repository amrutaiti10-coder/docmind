# Evaluation Metrics for Classification

Accuracy is the fraction of correct predictions, but it is misleading on imbalanced data: a model that always predicts the majority class can score ninety-nine percent when only one percent of cases are positive. Precision measures how many predicted positives are truly positive, while recall measures how many actual positives were found. The F1 score is the harmonic mean of precision and recall.

The ROC curve plots the true positive rate against the false positive rate across all decision thresholds, and the area under it, called ROC-AUC, summarizes ranking quality. On highly imbalanced problems the precision-recall curve is usually more informative than ROC. Calibration describes whether predicted probabilities match observed frequencies, and the Brier score measures it as the mean squared error of the probabilities. Cross-validation repeats training on different splits to give a more stable estimate of generalization performance.
