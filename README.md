# Customer Churn Prediction System

An end-to-end binary classification machine learning pipeline engineered to predict customer attrition, minimize costly false negatives, and identify key drivers of churn for retention teams.

## Overview
Customer acquisition costs significantly more than retention. This project builds a robust classification pipeline using **Python, Scikit-Learn, and XGBoost** that handles real-world data imperfections (missing values, outliers, and severe class imbalance) to accurately flag at-risk customers before they leave.

### Key Highlights & Impact
* **Recall Optimization (48% → 84%):** Boosted churn recall from a 48% baseline to **84%** through strategic feature engineering, SMOTE class rebalancing, and hyperparameter tuning—substantially reducing false negatives.
* **Data Preprocessing Pipeline:** Automated median/mode imputation, IQR-based outlier clipping, and feature scaling/encoding using `ColumnTransformer` to prevent data leakage.
* **Model Benchmarking:** Evaluated baseline Logistic Regression against ensemble classifiers (**Random Forest** and **XGBoost**) using stratified cross-validation.
* **Actionable Interpretability:** Extracted and visualized feature importance scores via **Matplotlib** to pinpoint top attrition drivers (e.g., contract type, tenure, and support call frequency).

## Tech Stack
* **Language:** Python 3.10+
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, XGBoost, Imbalanced-Learn (SMOTE)
* **Visualization:** Matplotlib

## Project Structure

customer-churn-prediction-xgboost/
├── data/                   
# Raw/processed datasets 
├── outputs/                
# Generated evaluation charts 
├── train_churn_model.py    
# End-to-end preprocessing, training & evaluation script
├── requirements.txt        
# Project dependencies
└── README.md              
# Project documentation