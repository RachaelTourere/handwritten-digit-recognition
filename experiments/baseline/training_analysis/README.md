# Training Convergence Analysis

## 1. Objective

The objective of this experiment is to analyze the learning behavior, convergence characteristics, and training stability of the Linear, Multilayer Perceptron (MLP), and Convolutional Neural Network (CNN) classifiers.

This analysis uses archived training histories from the original development baseline. No classifiers were retrained or modified during this experiment.

## 2. Methodology

Training histories were processed using a reusable analysis module implemented in `src/training_analysis.py`.

The following metrics were evaluated:

- Training accuracy
- Validation accuracy
- Training loss
- Validation loss
- Best-performing epoch
- Lowest validation loss
- Peak-to-final validation accuracy reduction
- Final training-validation accuracy gap
- Frequency of validation accuracy decreases
- Frequency of validation loss increases

## 3. Convergence Results

| Metric | Linear | MLP | CNN |
|---|---:|---:|---:|
| Total epochs | 50 | 5 | 5 |
| Initial validation accuracy | 12.10% | 38.10% | 23.20% |
| Final validation accuracy | 48.60% | 74.10% | 53.90% |
| Best validation accuracy | 48.60% | 74.10% | 72.20% |
| Best accuracy epoch | 50 | 5 | 4 |
| Best loss epoch | 50 | 5 | 4 |
| Accuracy improvement (pp) | 36.50 | 36.00 | 30.70 |
| Peak-to-final accuracy drop (pp) | 0.00 | 0.00 | 18.30 |
| Final generalization gap (pp) | 1.74 | 1.72 | -2.54 |
| Validation accuracy decreases | 1 | 0 | 1 |
| Validation loss increases | 0 | 0 | 1 |

All accuracy differences are expressed in percentage points (pp).

## 4. Linear Classifier Analysis

The linear classifier demonstrated generally stable learning behavior throughout all 50 epochs. Training and validation accuracy increased while both loss curves consistently decreased.

![Linear accuracy curves](linear_accuracy_curves.png)

![Linear loss curves](linear_loss_curves.png)

The classifier achieved its highest validation accuracy during the final epoch. Continued improvement suggests that the model may benefit from additional training.

### Proposed Investigations

- Increased training duration
- Alternative learning rates
- Convergence thresholds
- Computational cost of additional training

## 5. Multilayer Perceptron Analysis

The MLP demonstrated stable learning behavior across all five epochs. Both training and validation accuracy consistently improved while their corresponding loss values decreased.

![MLP accuracy curves](mlp_accuracy_curves.png)

![MLP loss curves](mlp_loss_curves.png)

The highest validation accuracy was achieved during the final epoch. The observed training behavior suggests that additional training may improve classification performance.

### Proposed Investigations

- Increased training duration
- Alternative learning rates
- Alternative optimizers
- Hidden layer configurations
- Batch size optimization

## 6. Convolutional Neural Network Analysis

The CNN demonstrated rapid initial improvement followed by a substantial decline during its final epoch.

![CNN accuracy curves](cnn_accuracy_curves.png)

![CNN loss curves](cnn_loss_curves.png)

Validation accuracy reached 72.20% during epoch 4 before decreasing to 53.90% during epoch 5. This represents an 18.30 percentage-point reduction.

Both training and validation loss increased during the final epoch, suggesting potential optimization instability rather than the conventional pattern associated with overfitting.

Additional experiments are required to determine the underlying cause.

### Proposed Investigations

- Learning rate sensitivity
- Alternative optimizers
- Batch size optimization
- Initialization sensitivity
- Best-model checkpoint selection
- Early stopping

## 7. Comparative Analysis

![Validation accuracy comparison](validation_accuracy_comparison.png)

The classifiers demonstrate different learning characteristics. The linear classifier improves gradually, the MLP demonstrates consistent improvement, and the CNN demonstrates rapid improvement followed by instability.

![Best versus final validation accuracy](best_vs_final_accuracy.png)

The comparison between peak and final validation accuracy highlights the importance of monitoring model performance throughout training rather than relying exclusively on final-epoch results.

## 8. Reproduction

From the project root, execute:

```bash
python src/training_analysis.py
```

The analysis module also supports custom input and output directories:

```bash
python src/training_analysis.py --input-dir PATH_TO_HISTORY --output-dir PATH_TO_OUTPUT
```

## 9. Limitations

- The analysis uses the quick-mode development dataset.
- Only one baseline training run is available for each classifier.
- Classifiers were trained for different numbers of epochs.
- An epoch does not necessarily represent equivalent computational effort across classifiers.
- Different loss functions prevent direct comparison of absolute loss values across all classifiers.
- Identifying the best-performing epoch does not recover its trained model weights.
- The cause of CNN instability has not yet been experimentally established.
- Final generalization gaps describe observed training and validation accuracy differences and do not independently establish generalization performance.

## 10. Conclusion

The training convergence analysis identifies distinct optimization opportunities for each iterative classifier.

The linear classifier and MLP demonstrate continued learning at the end of their respective training periods, while the CNN demonstrates instability during its final epoch.

These findings establish the experimental motivation for subsequent hyperparameter tuning and neural network optimization.