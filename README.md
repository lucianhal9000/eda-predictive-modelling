# Exploratory Data Analysis & Predictive Modelling
### Breast Cancer Wisconsin Dataset

An end-to-end data science pipeline covering data cleaning, EDA, 
feature engineering, and binary classification.

## Dataset
- Source: sklearn.datasets.load_breast_cancer() (UCI Breast Cancer Wisconsin)
- 569 samples, 30 numeric features
- Task: Classify tumours as Malignant (0) or Benign (1)

## Pipeline
- data_loader.py  — load dataset, inject missing values
- cleaning.py     — median imputation, IQR outlier removal
- eda.py          — 4 visualisation outputs
- model.py        — feature engineering, Logistic Regression + Random Forest

## Results
| Model               | CV AUC (5-fold)   | Test Accuracy |
|---------------------|-------------------|---------------|
| Logistic Regression | 0.9909 ± 0.0082   | 98%           |
| Random Forest       | 0.9898 ± 0.0084   | 95%           |

## Setup
pip install pandas numpy matplotlib seaborn scikit-learn
python main.py
