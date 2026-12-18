# PatternLab | Machine Learning Lab

**Draw. Predict. Explore.**

An interactive machine learning research platform for handwritten
digit recognition, classifier comparison, experimental analysis,
and performance evaluation using the MNIST dataset.

**[Explore the Live Application](https://patternlab-gamma.vercel.app/)** |
**[Read the Research Report](frontend/public/PatternLab_Research_Report.pdf)**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2B?logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?logo=vercel&logoColor=white)
![Render](https://img.shields.io/badge/Render-46E3B7?logo=render&logoColor=black)

## Project Overview

PatternLab began as a handwritten digit recognition project for
CSC 4444 — Artificial Intelligence at Louisiana State University.

After completing the original academic project, I independently
expanded it into a more comprehensive machine learning research
platform to better understand how different classification
algorithms learn, recognize patterns, and perform under different
experimental conditions.

Rather than focusing exclusively on classification accuracy,
this project explores training behavior, computational efficiency,
hyperparameter optimization, classification errors, and
experimental reproducibility.

The research is presented through an interactive web application
that allows users to experiment with trained classifiers and
explore the findings through interactive visualizations.

PatternLab is publicly deployed, allowing users to access the
application directly through a web browser without installing
software or configuring a local development environment.

## Research Highlights

| Metric | Result |
|---|---:|
| Classifier families | 5 |
| Classifier variants | 7 |
| MNIST images | 70,000 |
| Development training images | 51,000 |
| Development validation images | 9,000 |
| Highest development validation accuracy | 97.51% |
| Optimized CNN quick validation accuracy | 97.60% |
| CNN optimization accuracy gain | +43.70 percentage points |
| CNN net classification errors removed | 437 |
| CNN relative error reduction | 94.79% |
| Dataset fingerprint unit tests passed | 18/18 |

## Interactive Application

### Recognition Studio

- Draw handwritten digits using an interactive canvas.
- Upload images containing individual handwritten digits.
- View the preprocessed 28 × 28 grayscale input.
- Generate predictions using individual classifiers.
- Compare predictions across all seven classifier variants.
- Explore classification scores and inference times.

### Models

- Explore classifier architectures and learning approaches.
- Compare baseline and optimized configurations.
- View interactive performance rankings.
- Compare accuracy, precision, recall, and F1 scores.
- Explore individual classifier strengths and trade-offs.

### Research Analysis

The research dashboard includes seven analytical sections:

- Hyperparameter optimization
- Classification error analysis
- Confusion matrices
- Training convergence
- Computational benchmarking
- Pareto analysis
- Dataset integrity and reproducibility

### Research Report

The application includes a comprehensive research overview
and a downloadable report documenting the methodology,
experimental findings, and application development.

[Read the complete PatternLab Research Report](frontend/public/PatternLab_Research_Report.pdf)

## Machine Learning Classifiers

| Classifier | Implementation |
|---|---|
| K-Nearest Neighbors | Euclidean distance with k = 1, 3, and 5 |
| Naive Bayes | Bernoulli model with Laplace smoothing |
| Linear Classifier | Mean squared error and gradient descent |
| Multilayer Perceptron | Fully connected neural network |
| Convolutional Neural Network | Convolutional layers and spatial feature extraction |

The classical classifiers were implemented using NumPy,
while the neural network classifiers were developed using PyTorch.

## Dataset

The project uses the MNIST handwritten digit dataset, containing
70,000 grayscale images representing digits 0 through 9.

Each image has a resolution of 28 × 28 pixels.

The original 60,000-image training partition was divided using
a reproducible random seed.

| Partition | Images |
|---|---:|
| Development training | 51,000 |
| Development validation | 9,000 |
| Official MNIST test partition | 10,000 |

Quick experiments use a smaller subset of 5,000 training
images and 1,000 validation images.

Reported classification results represent validation
performance.

## Experimental Results

### Development Baseline

The development experiments evaluated classifiers using
51,000 training images and 9,000 validation images.

| Classifier | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| KNN (k=1) | 97.51% | 97.51% | 97.47% | 97.48% |
| KNN (k=3) | 97.43% | 97.45% | 97.40% | 97.41% |
| KNN (k=5) | 97.22% | 97.24% | 97.19% | 97.20% |
| Naive Bayes | 83.39% | 83.48% | 83.10% | 83.18% |
| Linear Classifier | 80.14% | 81.08% | 79.54% | 79.40% |
| MLP | 92.02% | 91.95% | 91.94% | 91.92% |
| CNN | 96.81% | 96.86% | 96.78% | 96.80% |

Precision, recall, and F1 scores use macro averaging.

### Quick Optimization Experiments

| Classifier | Baseline | Optimized | Accuracy Gain |
|---|---:|---:|---:|
| KNN (k=1) | 93.80% | 93.80% | 0.00 pp |
| KNN (k=3) | 94.20% | 94.20% | 0.00 pp |
| KNN (k=5) | 93.60% | 93.60% | 0.00 pp |
| Naive Bayes | 81.70% | 81.70% | 0.00 pp |
| Linear Classifier | 48.60% | 84.50% | +35.90 pp |
| MLP | 74.10% | 94.10% | +20.00 pp |
| CNN | 53.90% | 97.60% | +43.70 pp |

The optimization experiments explored learning rates,
training epochs, and batch sizes.

KNN and Naive Bayes retained their original configurations
for these comparisons.

### Classification Error Analysis

| Classifier | Baseline Errors | Optimized Errors | Net Errors Removed |
|---|---:|---:|---:|
| Linear Classifier | 514 | 155 | 359 |
| MLP | 259 | 59 | 200 |
| CNN | 461 | 24 | 437 |

The optimized CNN corrected 442 previously incorrect
predictions while introducing five new errors, resulting
in a net reduction of 437 classification errors.

### Computational Benchmarking

Computational experiments evaluated:

- Model training time
- Batch prediction time
- Individual prediction latency
- Prediction throughput
- Measurement variability
- Accuracy and computational efficiency trade-offs

Five-trial quick benchmarks were used to compare
baseline and optimized configurations.

Pareto analysis was used to identify classifiers offering
competitive combinations of accuracy and computational
performance.

## Experimental Reproducibility

PatternLab incorporates several mechanisms to support
consistent and reproducible experiments:

- Deterministic dataset partitioning
- Fixed random seeds
- Standardized preprocessing
- Structured experimental configurations
- Saved classification predictions
- Training histories
- Repeated computational benchmarks
- SHA-256 dataset fingerprints
- Automated dataset fingerprint validation tests

The development fingerprint comparison verified all six
recorded dataset fingerprints. Earlier quick benchmarks
predate fingerprint verification.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming languages | Python, JavaScript |
| Machine learning | NumPy, PyTorch, Torchvision |
| Data analysis | NumPy, scikit-learn |
| Image processing | Pillow |
| Research visualization | Matplotlib |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Interface | CSS, Framer Motion, Lucide |
| Version control | Git, GitHub |
| Frontend hosting | Vercel |
| Backend hosting | Render |
| Deployment | GitHub-integrated deployment |

## Application Architecture

```text
User Input
    |
    v
React Recognition Studio
    |
    v
FastAPI Backend
    |
    v
Image Preprocessing
    |
    v
Machine Learning Classifiers
    |
    v
Predictions and Inference Measurements
    |
    v
Interactive Results
```

Research dashboards use curated experimental data exported
from the Python research pipeline.

## Cloud Deployment

PatternLab is publicly accessible through a cloud-hosted
application, allowing users to explore the research and
experiment with handwritten digit recognition without
running the application locally.

**Live application:**
https://patternlab-gamma.vercel.app/

### Deployment Architecture

```text
                  User's Web Browser
                          |
                          v
                 Vercel (Frontend)
                   React and Vite
                          |
                          v
                  Render (Backend)
                  FastAPI and Python
                          |
                          v
            Machine Learning Classifiers
```

| Service | Purpose |
|---|---|
| Vercel | Frontend application hosting |
| Render | Backend API and classifier inference |
| GitHub | Source code management and deployment integration |

The frontend communicates with the hosted FastAPI backend,
which processes handwritten digit images and returns
classification predictions and inference measurements.

The deployed application uses the development baseline
classifier configurations and a training partition of
51,000 MNIST images.

The Convolutional Neural Network is the default classifier
in the Recognition Studio, offering a strong balance
between classification accuracy and computational efficiency.

Both hosting services are integrated with GitHub,
supporting automatic deployment of application updates.

The backend is hosted on Render's free tier and may require
additional startup time following periods of inactivity.
Research dashboards and documentation remain accessible
while the backend initializes.

## Repository Structure

```text
handwritten-digit-recognition/
|
|-- backend/
|   |-- main.py
|   |-- model_service.py
|   `-- preprocessing.py
|
|-- frontend/
|   |-- public/
|   |   `-- PatternLab_Research_Report.pdf
|   |-- src/
|   |   |-- components/
|   |   |-- data/
|   |   |-- pages/
|   |   |-- services/
|   |   `-- styles/
|   |-- vercel.json
|   `-- package.json
|
|-- models/
|   `-- development/
|       `-- baseline/
|           `-- all/
|               |-- cnn_model.pth
|               |-- mlp_model.pth
|               |-- linear_model.npz
|               `-- naive_bayes_model.npz
|
|-- experiments/
|   |-- baseline/
|   `-- hyperparameter_tuning/
|
|-- src/
|   |-- data_loader.py
|   |-- knn.py
|   |-- naive_bayes.py
|   |-- linear_classifier.py
|   |-- mlp.py
|   |-- cnn.py
|   |-- final_evaluation.py
|   |-- computational_benchmark.py
|   |-- error_analysis.py
|   |-- convergence_analysis.py
|   `-- ...
|
|-- tests/
|-- .gitattributes
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Local Installation

The deployed application can be accessed directly through
the live website. The following instructions are intended
for users who wish to run the application locally or
reproduce the research experiments.

### Prerequisites

- Python 3.13
- Node.js and npm
- Git

### Clone the Repository

```powershell
git clone https://github.com/RachaelTourere/handwritten-digit-recognition.git
```

```powershell
cd handwritten-digit-recognition
```

### Python Environment

From the repository root:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Prepare the Classifiers

Pretrained development baseline model artifacts for Naive Bayes,
the Linear Classifier, MLP, and CNN are included in the repository.

The MNIST dataset is automatically downloaded when needed
to initialize the K-Nearest Neighbors classifiers.

Retraining is not required to run the application.

To reproduce the development baseline training and
validation experiments, run:

```powershell
python -m src.final_evaluation --mode development --model all --config baseline
```

This command downloads or loads MNIST and performs
model training and validation.

The raw dataset and additional generated experimental
artifacts are excluded from version control.

### Start the Backend

From the repository root with the Python environment activated:

```powershell
python -m uvicorn backend.main:app --reload
```

Backend:

http://localhost:8000

Interactive API documentation:

http://localhost:8000/docs

### Start the Frontend

Open a separate terminal from the repository root:

```powershell
cd frontend
```

```powershell
npm install
```

```powershell
npm run dev
```

Frontend:

http://localhost:5173

The research dashboards use bundled experimental data,
while interactive digit recognition requires the backend
and the associated classifier artifacts.

### Environment Configuration

The frontend uses the following environment variable
to configure the backend API address:

| Variable | Purpose |
|---|---|
| `VITE_API_BASE_URL` | Backend API base URL |

For local development, the frontend defaults to:

```text
http://127.0.0.1:8000
```

The backend supports the following environment variable
for configuring additional permitted frontend origins:

| Variable | Purpose |
|---|---|
| `ALLOWED_ORIGINS` | Comma-separated list of permitted browser origins |

Production environment variables are configured through
the respective hosting services.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Backend health |
| GET | /api/models | Available classifiers |
| POST | /api/predict | Individual classifier prediction |
| POST | /api/compare | Multi-classifier comparison |

## Running Experiments

### Quick Baseline Evaluation

```powershell
python -m src.final_evaluation --mode quick --model all --config baseline
```

### Quick Optimized Evaluation

```powershell
python -m src.final_evaluation --mode quick --model all --config optimized
```

### Development Baseline Evaluation

```powershell
python -m src.final_evaluation --mode development --model all --config baseline
```

### Computational Benchmarking

```powershell
python -m src.computational_benchmark --mode quick --config optimized --model all --trials 5 --latency-samples 100 --warmup-count 10 --threads 6
```

### Dataset Integrity Tests

```powershell
python -m unittest discover -s tests
```

### Frontend Verification

From the repository root:

```powershell
cd frontend
```

```powershell
npm run lint
```

```powershell
npm run build
```

## Understanding Predictions

PatternLab recognizes handwritten digits by identifying
patterns learned from examples in the MNIST dataset.

When a user draws or uploads a digit, the application
processes the image and generates a prediction based on
the selected classifier.

Different classifiers may produce different predictions
because they use different approaches to pattern recognition.

Classification scores also have different interpretations
depending on the selected classifier. A high classification
score does not guarantee a correct prediction.

Handwriting styles, unusual digit shapes, and image quality
can influence classification performance.

These differences provide an opportunity to explore how
machine learning algorithms interpret unfamiliar inputs
and why classification errors occur.

## Research Report

For a detailed explanation of the classifier implementations,
experimental methodology, performance results, error analysis,
training convergence, computational benchmarking, and
research findings, see the full report.

**[PatternLab Research Report (PDF)](frontend/public/PatternLab_Research_Report.pdf)**

The research report is also accessible through the
[Research Report page](https://patternlab-gamma.vercel.app/report)
of the deployed application.

## Project Background

This project originated in CSC 4444 — Artificial Intelligence
at Louisiana State University and was independently expanded
into a personal machine learning research and software
development project.

Developing PatternLab provided an opportunity to explore
the relationship between mathematical foundations,
experimental analysis, machine learning implementation,
and practical software development.

The project brings these concepts together through a
publicly accessible application that demonstrates how
machine learning research can be translated into an
interactive user experience.

## Acknowledgments

- MNIST handwritten digit dataset
- PyTorch and Torchvision
- NumPy
- scikit-learn
- FastAPI
- React and Vite
- Vercel
- Render

---

**PatternLab — Draw. Predict. Explore.**