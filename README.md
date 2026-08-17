# CENG 484 — Data Mining Assignments

A collection of data mining and machine learning assignments completed for **CENG 484 — Data Mining** at İzmir Institute of Technology.

The repository covers several core machine learning topics, including:

- classification
- data preprocessing
- missing-value handling
- feature engineering
- hyperparameter optimization
- clustering
- ensemble learning
- model evaluation

The assignments use Python and common machine learning libraries to explore different datasets and experimental settings.

---

## Overview

The repository contains three assignments:

| Assignment | Main Topic | Main Methods |
|---|---|---|
| Assignment 1 | Diabetes Classification | KNN, Random Forest, SVM, MLP, Decision Tree |
| Assignment 2 | Missing Data & Clustering | Imputation, KNN, GridSearchCV, K-Means |
| Assignment 3 | Chronic Kidney Disease Classification | Logistic Regression, Decision Tree, SVM, Bagging, Optuna |

Together, the assignments explore both supervised and unsupervised machine learning techniques.

---

# Assignment 1 — Diabetes Classification

The first assignment investigates **diabetes prediction using machine learning classification algorithms**.

The experiments use the Pima Indians Diabetes dataset and compare several classification models under different preprocessing and feature configurations.

## Models

The following classifiers are evaluated:

```text
K-Nearest Neighbors
Random Forest
Support Vector Machine
Artificial Neural Network / MLP
Decision Tree
```

---

## Data Configurations

Three versions of the feature set are evaluated.

### Original

The original feature set after preprocessing.

### Modified

Additional engineered features are introduced, including indicators based on relationships between blood pressure and glucose.

### Dropped

Selected features are removed to investigate whether a smaller feature set changes classification performance.

The models are evaluated independently on each configuration.

---

## Preprocessing

The assignment includes preprocessing steps for medical measurements where zero values may represent missing or invalid observations.

Features investigated include:

```text
Glucose
BloodPressure
SkinThickness
Insulin
BMI
```

The repository also contains several later notebook variants exploring alternative preprocessing strategies.

These include:

```text
CENG484_Ass1_without_leakage.ipynb
CENG484_Ass1__without_leakage_with_median.ipynb
CENG484_Ass1_with_median.ipynb
CENG484_Ass1_without_leakage_with_grid_search.ipynb
```

These experiments document different approaches to preprocessing, imputation, and model tuning.

---

## Feature Engineering

Two additional features are explored:

```text
HighBloodPressure
HighBloodPressureAndGlucose
```

These features are derived from thresholds involving blood pressure and glucose measurements.

The purpose is to investigate whether domain-inspired feature engineering can improve classification performance.

---

## Evaluation

Models are evaluated using:

```text
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Classification Report
```

Confusion matrices for the different classifiers and dataset configurations are stored in the assignment directory.

---

## Assignment 1 Structure

```text
1/
│
├── Codes/
│   ├── CENG484_Ass1.ipynb
│   ├── CENG484_Ass1.py
│   ├── CENG484_Ass1_without_leakage.ipynb
│   ├── CENG484_Ass1__without_leakage_with_median.ipynb
│   ├── CENG484_Ass1_with_median.ipynb
│   ├── CENG484_Ass1_without_leakage_with_grid_search.ipynb
│   ├── dataset_analysis.py
│   ├── diabetes.csv
│   └── confusion matrices/
│
├── Presentation/
└── Statistics/
```

---

# Assignment 2 — Missing Data Imputation & Clustering

The second assignment investigates how different **missing-data handling strategies** affect machine learning results.

The assignment contains two main parts.

---

## Part 1 — Missing-Value Imputation

The first part uses the Pima Indians Diabetes dataset.

Several strategies are compared:

```text
Row Deletion
Mean Imputation
Median Imputation
```

The preprocessing and classifier are combined using Scikit-learn pipelines.

The general pipeline is:

```text
Missing Data
     │
     ▼
Imputation Strategy
     │
     ▼
StandardScaler
     │
     ▼
K-Nearest Neighbors
     │
     ▼
Cross-Validation
```

---

## Hyperparameter Search

KNN hyperparameters are optimized using:

```text
GridSearchCV
```

The search explores:

- number of neighbors
- weighting strategy
- distance metric

Evaluation uses **10-fold cross-validation**.

### Results

| Missing-Data Strategy | Best CV Accuracy |
|---|---:|
| Row Deletion | 76.91% |
| Mean Imputation | 77.09% |
| Median Imputation | **77.48%** |

Among these evaluated strategies, median imputation produced the strongest cross-validated KNN accuracy.

The best median-imputation configuration used:

```text
n_neighbors = 15
metric = manhattan
weights = uniform
```

---

## Part 2 — K-Means Clustering

The second part investigates the effect of missing-data strategies on **unsupervised clustering**.

K-Means clustering is applied to several datasets, including:

```text
Breast Cancer
Hepatitis
Pima Indians Diabetes
```

Different missing-data treatments are compared using the **Silhouette Score**.

The strategies include:

```text
Deletion
Mean Imputation
Median Imputation
Zero Imputation
```

### Example Results

| Dataset | Strategy | Silhouette Score |
|---|---|---:|
| Breast Cancer | Deletion | **0.593** |
| Breast Cancer | Mean | 0.588 |
| Breast Cancer | Median | 0.589 |
| Hepatitis | Deletion | **0.172** |
| Hepatitis | Median | 0.160 |
| Pima Indians | Deletion | **0.217** |
| Pima Indians | Mean | 0.194 |
| Pima Indians | Median | 0.193 |

These experiments demonstrate that missing-value treatment can affect not only supervised classification but also the geometry of the feature space used for clustering.

---

## Assignment 2 Structure

```text
2/
│
├── Assignment2.ipynb
│
├── Datasets/
│
└── Presentation/
```

---

# Assignment 3 — Chronic Kidney Disease Classification

The third assignment investigates **chronic kidney disease prediction** using several supervised machine learning techniques.

The project includes data preprocessing, model tuning, base classifier evaluation, and ensemble learning.

---

## Dataset

The dataset contains both numerical and categorical medical attributes related to chronic kidney disease.

Example attributes include:

```text
age
blood pressure
specific gravity
albumin
sugar
blood glucose
hemoglobin
hypertension
diabetes mellitus
anemia
classification
```

The target represents whether the patient is classified as having chronic kidney disease.

---

## Preprocessing

The workflow includes:

- missing-value handling
- categorical encoding
- numerical preprocessing
- train/test splitting
- model evaluation

---

## Base Models

Three main classifiers are evaluated:

```text
Logistic Regression
Decision Tree
Support Vector Machine
```

Hyperparameters are optimized before the final comparison.

---

## Optuna Hyperparameter Optimization

The assignment uses **Optuna** to search for model hyperparameters.

Examples of tuned parameters include:

### Logistic Regression

```text
C
solver
```

### Decision Tree

```text
max_depth
min_samples_split
criterion
```

### Support Vector Machine

```text
C
kernel
```

This provides experience with automated hyperparameter optimization beyond traditional grid search.

---

## Ensemble Learning

The assignment also evaluates **Bagging Classifiers** built around the base models.

The experiments compare:

```text
Logistic Regression
Decision Tree
SVM

vs.

Bagged Logistic Regression
Bagged Decision Tree
Bagged SVM
```

---

## Experimental Results

The recorded holdout results include:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 98.75% | 0.99 | 0.99 | 0.99 |
| Decision Tree | **100.00%** | 1.00 | 1.00 | 1.00 |
| SVM | 96.25% | 0.97 | 0.96 | 0.96 |
| Bagged Logistic Regression | 97.50% | 0.98 | 0.98 | 0.98 |
| Bagged Decision Tree | 98.75% | 0.99 | 0.99 | 0.99 |
| Bagged SVM | 96.25% | 0.97 | 0.96 | 0.96 |

In this particular train/test split, the Decision Tree achieved the strongest recorded result.

Because the dataset is relatively small, these results should be interpreted as assignment-level experimental results rather than as evidence of clinical generalization.

---

## Assignment 3 Structure

```text
3/
│
├── CENG484_Assignment3_300201123.ipynb
└── CENG484_Assignment3_300201123.pptx
```

---

# Methods Across the Repository

The assignments collectively use a range of machine learning techniques.

## Classification

```text
K-Nearest Neighbors
Random Forest
Support Vector Machine
Artificial Neural Network
Decision Tree
Logistic Regression
Bagging
```

## Preprocessing

```text
Missing-Value Handling
Mean Imputation
Median Imputation
Feature Removal
Feature Engineering
Feature Scaling
Categorical Encoding
```

## Model Selection

```text
Train/Test Splitting
Cross-Validation
GridSearchCV
Optuna
```

## Unsupervised Learning

```text
K-Means Clustering
Silhouette Analysis
```

---

# Technologies

## Language

- Python

## Machine Learning

- Scikit-learn
- Optuna

## Data Analysis

- Pandas
- NumPy

## Visualization

- Matplotlib

## Development

- Jupyter Notebook

---

# Repository Structure

```text
ceng484-data-mining-assignments/
│
├── 1/
│   ├── Codes/
│   ├── Presentation/
│   └── Statistics/
│
├── 2/
│   ├── Assignment2.ipynb
│   ├── Datasets/
│   └── Presentation/
│
├── 3/
│   ├── CENG484_Assignment3_300201123.ipynb
│   └── CENG484_Assignment3_300201123.pptx
│
└── README.md
```

---

# Learning Outcomes

These assignments provided practical experience with:

- translating data mining problems into machine learning workflows
- comparing multiple classification algorithms
- evaluating alternative preprocessing strategies
- avoiding preprocessing-related data leakage
- handling missing values
- constructing Scikit-learn pipelines
- applying cross-validation
- performing hyperparameter optimization
- using ensemble learning
- evaluating clustering quality
- interpreting model performance using multiple metrics

The repository reflects progression from basic classifier comparison toward more structured machine learning pipelines and automated optimization.

---

# Academic Context

These assignments were completed for **CENG 484 — Data Mining** at **İzmir Institute of Technology**.

The repository is maintained as an academic portfolio and record of practical experience with data mining and machine learning techniques.

The results should be interpreted in the context of coursework experiments rather than production or clinical machine learning systems.

---

# Author

**Behice Kadıoğlu**

Computer Engineering  
İzmir Institute of Technology

GitHub: [@behicekadioglu](https://github.com/behicekadioglu)

---

# Disclaimer

Some assignments use healthcare-related datasets for educational machine learning experiments.

The models in this repository are not intended for clinical use, diagnosis, or medical decision-making.
