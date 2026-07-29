import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

from fraud_detection.data.loader import load_data, prepare_features, split_data
from fraud_detection.features.preprocessing import balance_undersample
from fraud_detection.models.trainer import train_random_forest, evaluate_model

MODEL_PATH = "model.joblib"

FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


@st.cache_resource
def get_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    with st.spinner("Training model on creditcard.csv…"):
        df = load_data("creditcard.csv")
        X, y = prepare_features(df)
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        X_bal, y_bal = balance_undersample(X_train, y_train)
        model = train_random_forest(X_bal, y_bal, n_estimators=100, max_depth=3)
        joblib.dump(model, MODEL_PATH)
        return model


st.set_page_config(page_title="Fraud Detection", layout="centered")
st.title("Credit Card Fraud Detection")
st.markdown("Enter transaction details to check if it's likely fraudulent.")

model = get_model()

with st.form("input_form"):
    cols = st.columns(3)
    inputs = {}
    for i, name in enumerate(FEATURE_NAMES):
        col = cols[i % 3]
        if name == "Amount":
            inputs[name] = col.number_input("Amount", min_value=0.0, value=50.0, step=0.01, format="%.2f")
        else:
            inputs[name] = col.number_input(name, value=0.0, step=0.01, format="%.6f")

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    input_df = pd.DataFrame([inputs])[FEATURE_NAMES]
    proba = model.predict_proba(input_df)[0, 1]
    pred = model.predict(input_df)[0]

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if pred == 1:
            st.error("### Fraudulent Transaction Detected")
        else:
            st.success("### Legitimate Transaction")
    with col2:
        st.metric("Fraud Probability", f"{proba:.2%}")

    st.progress(int(proba * 100))
