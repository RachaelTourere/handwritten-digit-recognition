# Linear Classifier — Learning Rate Sensitivity Analysis

## 1. Objective

The objective of this experiment is to evaluate the effect of learning rate on classification performance, convergence behavior, and computational efficiency.

The experiment builds upon the previous epoch sensitivity analysis, which demonstrated that increasing training duration improved classification accuracy but introduced additional computational costs.

## 2. Hypothesis

Increasing the learning rate may allow the Linear classifier to achieve comparable classification performance in fewer training epochs.

Excessively large learning rates may introduce optimization instability or prevent convergence.

## 3. Experimental Configuration

| Parameter | Value |
|---|---|
| Training samples | 5,000 |
| Validation samples | 1,000 |
| Dataset split seed | 42 |
| Model initialization seed | 42 |
| Epochs | 50 |
| Optimization method | Full-batch gradient descent |
| Loss function | Squared-error loss |
| Independent variable | Learning rate |
| Evaluation dataset | Validation set |

All other experimental parameters were held constant to isolate the effect of learning rate.

## 4. Experimental Results

| Learning rate | Validation accuracy | Macro F1-score | Training time (s) |
|---:|---:|---:|---:|
| 0.0001 | 13.60% | 11.97% | 1.9605 |
| 0.0005 | 30.10% | 28.30% | 1.6078 |
| 0.001 | 48.60% | 46.95% | 1.5908 |
| 0.005 | 75.50% | 74.47% | 1.6065 |
| 0.01 | 79.60% | 79.10% | 1.5594 |

The original baseline accuracy and macro F1-score were successfully reproduced.

All five experimental configurations completed successfully.

## 5. Accuracy Analysis

![Learning rate versus validation accuracy](accuracy_comparison.png)

Validation accuracy increased across all evaluated learning rates.

Increasing the learning rate from 0.001 to 0.01 improved validation accuracy by 31.00 percentage points without increasing the number of training epochs.

The number of incorrect validation predictions decreased from 514 to 204, representing an approximately 60.31% reduction.

## 6. Macro F1-score Analysis

![Learning rate versus macro F1-score](f1_score_comparison.png)

Macro F1-score increased from 46.95% to 79.10% when the learning rate increased from 0.001 to 0.01.

The improvement demonstrates increased aggregate classification performance when each digit class is weighted equally.

Individual class improvements require further investigation.

## 7. Computational Cost

![Learning rate versus training time](training_time_comparison.png)

Training times remained relatively consistent across the evaluated configurations.

Increasing the learning rate does not fundamentally alter the computational operations performed during each training epoch.

Repeated measurements are required to determine whether the observed timing differences are meaningful.

## 8. Prediction Efficiency

![Learning rate versus prediction time](prediction_time_comparison.png)

Prediction times remained within a narrow range across all configurations.

Changing the learning rate modifies the learned parameter values without changing the classifier architecture or number of prediction operations.

## 9. Convergence Analysis

![Validation accuracy across configurations](convergence_comparison.png)

Larger learning rates produced faster improvements in validation accuracy.

The smallest evaluated learning rate demonstrated limited learning progress, while a learning rate of 0.01 produced the fastest observed improvement.

No evaluated configuration demonstrated obvious divergence in its validation accuracy curve. However, additional loss analysis and experiments are necessary to establish learning rate stability limits.

## 10. Cross-Experiment Comparison

Results from the epoch sensitivity experiment were compared against the learning rate sensitivity experiment.

| Epochs | Learning rate | Accuracy | Macro F1-score | Training time (s) |
|---:|---:|---:|---:|---:|
| 250 | 0.001 | 75.50% | 74.47% | 7.9129 |
| 50 | 0.005 | 75.50% | 74.47% | 1.6065 |
| 500 | 0.001 | 79.60% | 79.10% | 15.8618 |
| 50 | 0.01 | 79.60% | 79.10% | 1.5594 |

A learning rate of 0.005 achieved the same reported accuracy and macro F1-score as the 250-epoch baseline configuration while producing an observed training speedup of approximately 4.93 times.

A learning rate of 0.01 achieved the same reported accuracy and macro F1-score as the 500-epoch baseline configuration while producing an observed training speedup of approximately 10.17 times.

These results demonstrate that hyperparameter tuning can improve training efficiency without modifying the underlying classifier architecture.

## 11. Learning Rate and Training Duration Relationship

An approximate relationship was observed between the product of learning rate and training duration and the resulting classification performance.

| Epochs | Learning rate | Epochs × learning rate | Accuracy |
|---:|---:|---:|---:|
| 250 | 0.001 | 0.25 | 75.50% |
| 50 | 0.005 | 0.25 | 75.50% |
| 500 | 0.001 | 0.50 | 79.60% |
| 50 | 0.01 | 0.50 | 79.60% |
| 1,000 | 0.001 | 1.00 | 82.00% |

Configurations with equal products achieved identical reported validation accuracy in these observed comparisons.

This relationship is an empirical observation rather than a general mathematical equivalence. Additional experiments are required to determine its applicability to other configurations.

## 12. Best Observed Learning Rate Configuration

| Parameter | Value |
|---|---:|
| Epochs | 50 |
| Learning rate | 0.01 |
| Validation accuracy | 79.60% |
| Macro F1-score | 79.10% |
| Training time | 1.5594 seconds |

This configuration achieved the highest final validation accuracy among the learning rates evaluated in this experiment.

## 13. Reproduction

From the project root, execute:

```bash
python src/hyperparameter_tuning.py --experiment linear_learning_rate --run-id run_002
```

A unique run identifier must be provided to preserve existing experimental results.

## 14. Limitations

- Experiments were conducted using the quick-mode development dataset.
- Only one model initialization seed was evaluated.
- Timing measurements were collected from individual runs.
- Training time includes validation performed during training.
- Identical reported accuracy and F1-scores do not necessarily indicate identical predictions or model parameters.
- Learning rates greater than 0.01 were not evaluated.
- The globally optimal learning rate has not been established.
- The official MNIST test dataset was not used for evaluation.
- Combined learning rate and epoch optimization remains necessary.

## 15. Conclusion

Increasing the learning rate substantially improved the Linear classifier's training efficiency.

The best evaluated learning rate achieved 79.60% validation accuracy in 50 epochs, matching the reported performance of the original 500-epoch configuration while requiring substantially less training time.

These findings motivate additional experiments combining learning rate and training duration to identify an efficient and accurate Linear classifier configuration.