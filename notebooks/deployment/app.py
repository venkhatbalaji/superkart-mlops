import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

HF_MODEL_REPO = "Venkhat/superkart-sales-model"

st.title("SuperKart Sales Forecast")
st.caption("Predict Product_Store_Sales_Total")

model_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename="model.joblib")
model = joblib.load(model_path)

st.write("Enter feature values (columns must match training data).")

# Minimal UI: user uploads a single-row CSV matching the training columns
uploaded = st.file_uploader("Upload a 1-row CSV with the same feature columns", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    pred = model.predict(df)[0]
    st.success(f"Predicted Product_Store_Sales_Total: {pred:,.2f}")
