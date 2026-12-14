# Linear Classifier — Epoch Sensitivity Analysis

## 1. Objective

The objective of this experiment is to evaluate the effect of training duration on the classification performance, convergence behavior, and computational cost of the Linear classifier.

## 2. Hypothesis

The original training convergence analysis indicated that the Linear classifier continued improving at its final training epoch. Increasing the number of epochs was therefore expected to improve validation accuracy, with diminishing returns as training progressed.

## 3. Experimental Configuration

| Parameter | Value |
|---|---|
| Training samples | 5,000 |
| Validation samples | 1,000 |
| Dataset split seed | 42 |
| Model initialization seed | 42 |
| Learning rate | 0.001 |
| Optimization method | Full-batch gradient descent |
| Loss function | Squared-error loss |
| Independent variable | Number of epochs |
| Evaluation dataset | Validation set |

All other model and dataset configurations were held constant to isolate the effect of training duration.

## 4. Experimental Results

| Epochs | Validation accuracy | Macro F1-score | Training time (s) |
|---:|---:|---:|---:|
| 50 | 48.60% | 46.95% | 1.6855 |
| 100 | 63.70% | 62.33% | 3.1732 |
| 250 | 75.50% | 74.47% | 7.9129 |
| 500 | 79.60% | 79.10% | 15.8618 |
| 1,000 | 82.00% | 81.72% | 31.8584 |

The original baseline accuracy and macro F1-score were successfully reproduced using the new hyperparameter experimentation framework.

## 5. Accuracy Analysis

![Epochs versus validation accuracy](accuracy_comparison.png)

Increasing the training duration from 50 to 1,000 epochs improved validation accuracy by 33.40 percentage points.

The number of incorrect validation predictions decreased from 514 to 180, representing an approximately 65% reduction.

However, improvements became progressively smaller as training duration increased.

## 6. Macro F1-score Analysis

![Epochs versus macro F1-score](f1_score_comparison.png)

Macro F1-score increased from 46.95% to 81.72%, demonstrating improved aggregate classification performance when each digit class is weighted equally.

Additional per-class analysis is required to determine how individual digit classes benefited from extended training.

## 7. Computational Cost

![Epochs versus training time](training_time_comparison.png)

Training time increased approximately proportionally to the number of epochs.

Increasing training duration from 500 to 1,000 epochs approximately doubled training time while improving validation accuracy by 2.40 percentage points.

This demonstrates a trade-off between computational cost and classification performance.

## 8. Prediction Efficiency

![Epochs versus prediction time](prediction_time_comparison.png)

Prediction time remained approximately consistent across configurations.

The number of trainable parameters remained unchanged at 7,850, since increasing training duration does not modify the classifier architecture.

Observed prediction time fluctuations require repeated benchmarking before meaningful timing differences can be established.

## 9. Convergence Analysis

![Validation accuracy across configurations](convergence_comparison.png)

The learning trajectories visually overlap across their shared training epochs because each configuration uses identical initialization, data, and optimization settings.

Validation accuracy improves rapidly during the earlier training stages before gradually flattening.

The observed convergence behavior suggests that alternative learning rates may improve training efficiency.

## 10. Best Observed Configuration

| Parameter | Value |
|---|---:|
| Epochs | 1,000 |
| Learning rate | 0.001 |
| Validation accuracy | 82.00% |
| Macro F1-score | 81.72% |
| Training time | 31.8584 seconds |

This configuration achieved the highest final validation accuracy among the evaluated configurations.

## 11. Reproduction

From the project root, execute:

```bash
python src/hyperparameter_tuning.py --experiment linear_epochs --run-id run_002
```

A unique run identifier must be provided to avoid overwriting existing experimental results.

## 12. Limitations

- Experiments were conducted using the quick-mode development dataset.
- Only one initialization seed was evaluated.
- Timing measurements were collected from individual runs.
- Training time includes validation performed during training.
- The experiment does not establish the globally optimal number of epochs.
- The official MNIST test dataset was not used for evaluation.
- Additional learning rate experiments are required to investigate training efficiency.

## 13. Conclusion

Increasing the number of training epochs substantially improved the Linear classifier without modifying its architecture, loss function, or optimization algorithm.

The results support the original hypothesis that the baseline classifier was undertrained.

However, diminishing accuracy improvements and increasing computational costs motivate further investigation into learning rate sensitivity.