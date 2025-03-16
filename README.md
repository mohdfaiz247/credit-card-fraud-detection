# 💳 Credit Card Fraud Detection Analysis

A **Python-based machine learning project** to identify fraudulent credit card transactions using classification algorithms and robust techniques for handling highly imbalanced data.

The project uses a dataset from **Kaggle** (`mlg-ulb/creditcardfraud`) and demonstrates an end-to-end ML workflow in a **Jupyter Notebook**.

---

## 🚀 Features

- **Data Exploration:** Analyze features — `Time`, `Amount`, anonymized PCA components (`V1`–`V28`), and the `Class` label (0 = non-fraud, 1 = fraud)
- **Data Preprocessing:** Feature scaling with `StandardScaler`, train/test split
- **Imbalanced Data Handling:** `SMOTE` (oversampling) and `NearMiss` (undersampling) to balance classes
- **Model Training:** Logistic Regression, SVC, KNN, Decision Tree, Random Forest
- **Evaluation:** Precision, Recall, F1-score, ROC-AUC, KFold / StratifiedKFold cross-validation
- **Visualization:** Correlation heatmaps, scatter plots, confusion matrices, ROC curves, PCA/t-SNE/TruncatedSVD dimensionality reduction

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Processing | `pandas`, `numpy` |
| Machine Learning | `scikit-learn`, `imbalanced-learn` |
| Deep Learning | `tensorflow` |
| Visualization | `matplotlib`, `seaborn` |
| Dimensionality Reduction | PCA, t-SNE, TruncatedSVD |

---

## 📂 Dataset

- **Kaggle:** [mlg-ulb/creditcardfraud](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- 284,807 transactions | 492 fraudulent (~0.17%)
- Features V1–V28 are PCA-transformed for confidentiality

---

## ✅ Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab
- Kaggle account & API token

---

## ⚙️ Setup

```bash
# Clone the repository
git clone https://github.com/mohdfaiz247/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# Install dependencies
pip install -r requirements.txt

# Download dataset via Kaggle API
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip

# Launch notebook
jupyter notebook credit_card_fraud_detection.ipynb
```

---

## 📊 Results Summary

| Model | ROC-AUC (SMOTE) | Recall |
|---|---|---|
| Logistic Regression | ~0.97 | High |
| Random Forest | ~0.96 | High |
| Decision Tree | ~0.93 | Moderate |
| KNN | ~0.94 | Moderate |
| SVC | ~0.96 | High |

> **Note:** Recall is prioritized over accuracy due to the cost of false negatives (missed fraud).

---

## 📁 Project Structure

```
credit-card-fraud-detection/
├── credit_card_fraud_detection.ipynb   # Main analysis notebook
├── requirements.txt                    # Python dependencies
├── README.md                          # Project documentation
└── .gitignore
```

---

## 📄 License

This project is for educational purposes.
