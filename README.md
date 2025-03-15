# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions.

## Overview

This project uses Python and scikit-learn to build classification models
for identifying fraud in credit card transaction data.

The dataset is highly imbalanced — only ~0.17% of transactions are fraudulent.

## Dataset

Using the credit card fraud dataset from Kaggle (mlg-ulb/creditcardfraud).
Contains 284,807 transactions with 492 confirmed fraud cases.

Features are PCA-transformed (V1–V28) + Time and Amount.

## Progress

- [x] Data loading and exploration
- [x] Preprocessing and feature scaling (StandardScaler on Amount and Time)
- [x] Handle class imbalance (SMOTE oversampling + NearMiss undersampling)
- [x] Model training (Logistic Regression, Decision Tree, SVC, KNN, Random Forest)
- [x] Evaluation and metrics (precision, recall, F1, ROC-AUC, cross-validation)
