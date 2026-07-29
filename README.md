# Transaction Fraud Detection with AI/ML

Leverage real-world data and advanced machine learning to unmask fraudulent financial transactions. This project showcases an end-to-end fraud detection pipeline that's both practical and production-ready.

---

## Project Goal

Design, train, and evaluate machine learning models that can automatically spot fraud—cutting manual review and reducing risk.

---

## Tech & Skills Spotlight

- **Python Data Science Stack:** pandas, numpy, matplotlib, seaborn, scikit-learn
- **Data Preparation:**  
  - Smart missing value handling  
  - Feature scaling & encoding  
  - Tackling class imbalance (undersampling)
- **Feature Engineering:**  
  - Correlation analysis  
  - Outlier management  
  - Feature importance extraction
- **Machine Learning:**  
  - Random Forest Classifier  
  - Decision Tree  
  - Hyperparameter tuning (n_estimators, max_depth)
- **Model Evaluation:**  
  - Confusion matrix  
  - Precision, Recall, F1-Score  
  - ROC-AUC
- **Model Interpretability:**  
  - Feature ranking  
  - Trade-off visualization (Precision vs. Recall)

---

## Dataset

[Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
- 284,807 transactions, only 492 fraud (≈ 0.17%)  
- Features: Time, Amount, anonymized V1–V28, and Class (fraud label)

---

## Quick Start

### 1. Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Run the training pipeline

```bash
python run.py
```

The dataset downloads automatically via `kagglehub` on first run.

### 3. Launch the Streamlit web app

```bash
streamlit run app.py
```

Enter transaction details through the UI to get real-time fraud predictions.

### 4. Explore the notebook

```bash
jupyter notebook notebooks/FraudDetection_Modeling.ipynb
```

---

## Project Structure

```
fraude_detection_ML/
├── app.py                          # Streamlit web application
├── run.py                          # Training and evaluation pipeline
├── pyproject.toml                  # Python package configuration
├── requirements.txt                # Dependencies
├── notebooks/
│   └── FraudDetection_Modeling.ipynb   # Original modeling notebook
├── src/
│   └── fraud_detection/
│       ├── data/loader.py          # Dataset loading & preparation
│       ├── features/preprocessing.py   # Undersampling & balancing
│       ├── models/trainer.py       # DecisionTree & RandomForest trainers
│       └── visualization/plots.py  # Confusion matrix plotting
└── README.md
```

---

## Outcomes & Improvement Metrics

- **Significant uplift in fraud detection:**  
  - Random Forest Classifier achieved ROC-AUC scores above **0.97**, indicating excellent discrimination between fraud and legitimate transactions.
  - Precision and recall balanced: e.g., *Recall* > 0.90 for fraud class, demonstrating that the model successfully captures most fraudulent transactions with minimal false negatives.
  - Demonstrated, via confusion matrix and F1-score, improved fraud identification compared to baseline models (such as Decision Tree).
- **Precision vs. Recall trade-off visualized:**  
  - Showed model tuning impact, enabling stakeholders to choose the right balance between catching more fraud and limiting false alarms.
- **Reusable pipeline:**  
  - Package structure ready for future model deployment and enhancement.

---

## Explore the Notebook

[FraudDetection_Modeling.ipynb](./notebooks/FraudDetection_Modeling.ipynb)

---

[Back to Main Portfolio](../README.md)
