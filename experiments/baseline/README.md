# Development Baseline

## 1. Objective

The objective of this experiment is to establish an initial performance baseline for five machine learning classifiers using the official MNIST dataset.

This experiment verifies the functionality of the unified evaluation pipeline and identifies opportunities for future model optimization, computational improvements, and advanced performance analysis.

## 2. Dataset Configuration

The official MNIST dataset contains 70,000 grayscale images of handwritten digits from 0 to 9. Each image has a resolution of 28 × 28 pixels.

| Configuration | Value |
|---|---|
| Evaluation mode | Quick |
| Official training dataset | 60,000 images |
| Official testing dataset | 10,000 images |
| Available training split | 51,000 images |
| Available validation split | 9,000 images |
| Training images used | 5,000 |
| Validation images used | 1,000 |
| Evaluation split | Validation |
| Pixel normalization | 0–1 |
| Computing device | CPU |

The official test dataset was not used to calculate the performance metrics in this experiment.

## 3. Classifier Configuration

| Classifier | Configuration |
|---|---|
| K-Nearest Neighbors | Euclidean distance, k = 1, 3, 5 |
| Bernoulli Naive Bayes | Binary pixel features, Laplace smoothing |
| Linear Classifier | L2 loss, gradient descent, learning rate = 0.001, 50 epochs |
| Multilayer Perceptron | ReLU, cross-entropy loss, SGD, learning rate = 0.01, 5 epochs |
| Convolutional Neural Network | Two convolutional layers, ReLU, max pooling, cross-entropy loss, SGD, learning rate = 0.01, 5 epochs |

## 4. Classification Results

Precision, recall, and F1-score are calculated using macro averaging.

| Classifier | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| KNN (k=1) | 93.80% | 93.76% | 93.98% | 93.78% |
| KNN (k=3) | 94.20% | 94.31% | 94.36% | 94.23% |
| KNN (k=5) | 93.60% | 93.65% | 93.70% | 93.57% |
| Naive Bayes | 81.70% | 82.31% | 81.85% | 81.81% |
| Linear | 48.60% | 48.24% | 48.38% | 46.95% |
| MLP | 74.10% | 76.50% | 72.88% | 71.65% |
| CNN | 53.90% | 83.29% | 51.76% | 52.62% |

## 5. Computational Performance

| Classifier | Training Time (s) | Prediction Time (s) |
|---|---:|---:|
| KNN (shared evaluation) | N/A | 0.5733 |
| Naive Bayes | 0.0067 | 0.0657 |
| Linear | 1.5787 | 0.0013 |
| MLP | 0.3981 | 0.0008 |
| CNN | 1.5972 | 0.0116 |

KNN uses a shared neighbor search for all three values of k. Therefore, its recorded prediction time represents the combined evaluation rather than an independent measurement for each configuration.

## 6. Initial Observations

### K-Nearest Neighbors

KNN achieved the highest validation accuracy among the evaluated classifiers. The configuration with k=3 achieved 94.20% accuracy.

### Naive Bayes

Naive Bayes achieved 81.70% accuracy while requiring minimal training time. Its classification metrics were consistent across the individual and combined evaluation runs.

### Linear Classifier

The linear classifier demonstrated continued improvement throughout training. However, its final validation accuracy of 48.60% suggests that additional training and hyperparameter optimization should be investigated.

### Multilayer Perceptron

The MLP demonstrated consistent improvement in validation accuracy and loss across all five epochs. Additional training and alternative optimization techniques may improve its performance.

### Convolutional Neural Network

The CNN demonstrated unstable training behavior. Validation accuracy reached 72.20% during epoch 4 before decreasing to 53.90% during epoch 5.

Future experiments will investigate learning rates, optimizers, batch sizes, and checkpoint selection to improve training stability.

## 7. Experiment Artifacts

This directory preserves the following experimental outputs:

- Classifier accuracy comparison chart
- Seven confusion matrices
- Actual validation labels
- Classifier predictions
- Linear, MLP, and CNN training histories
- JSON evaluation results
- Text evaluation results

## 8. Reproduction

The original baseline was generated using the following command from the project root:

```bash
python src/final_evaluation.py --mode quick --model all
```

Reproducing this baseline requires the original Stage 1 classifier implementations and evaluation configuration.

Original implementation commit: `3f2ce2f19bd6a85f4dba727888856b1a9e521f30`

## 9. Limitations

- Only 5,000 training images and 1,000 validation images were used.
- Classifier hyperparameters have not been optimized.
- Computational timings represent a single evaluation run.
- Classifiers were not necessarily trained to convergence.
- Prediction confidence has not been evaluated for calibration.
- Model robustness has not been evaluated.
- Trained model weights are not included in this baseline archive.
- These results do not represent final performance on the official MNIST test dataset.

## 10. Future Experiments

Subsequent experiments will investigate:

- Training curves and convergence
- Hyperparameter optimization
- Neural network architecture improvements
- KNN computational optimization
- Per-digit performance and misclassification analysis
- Computational efficiency and model size
- Prediction confidence and calibration
- Robustness to image transformations
- Final full-dataset evaluation