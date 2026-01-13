import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib
from huggingface_hub import hf_hub_download


st.set_page_config(page_title="SuperKart Sales Forecast", layout="centered")

# ---- Load config from file in the Space repo ----
CONFIG_PATH = Path(__file__).parent / "configs.json"
if not CONFIG_PATH.exists():
    st.error(
        "configs.json not found in Space repo. Please add it under space/configs.json"
    )
    st.stop()

cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

# Allow env override, else use config
MODEL_REPO = os.environ.get("MODEL_REPO") or cfg.get("model_repo")
if not MODEL_REPO:
    st.error("model_repo missing in configs.json (and MODEL_REPO env not set).")
    st.stop()


@st.cache_resource
def load_model():
    # Cache the model so repeated predictions are fast.
    try:
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename="model.joblib")
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Failed to load model from {MODEL_REPO}: {e}")
        st.stop()


model = load_model()

st.title("SuperKart Sales Forecast")
st.caption("Enter product + store details → get predicted total sales.")
st.sidebar.header("Model Source (from configs.json)")
st.sidebar.code(MODEL_REPO)

with st.form("input_form"):
    # Mirror training feature names for compatibility with the pipeline.
    product_weight = st.number_input(
        "Product_Weight", min_value=0.0, value=10.0, step=0.1
    )
    product_sugar = st.selectbox(
        "Product_Sugar_Content", ["Low Sugar", "No Sugar", "Regular", "High"]
    )
    product_alloc = st.number_input(
        "Product_Allocated_Area", min_value=0.0, value=0.05, step=0.001, format="%.3f"
    )
    product_type = st.selectbox(
        "Product_Type",
        [
            "Baking Goods",
            "Breads",
            "Breakfast",
            "Canned",
            "Dairy",
            "Frozen Foods",
            "Fruits and Vegetables",
            "Hard Drinks",
            "Health and Hygiene",
            "Household",
            "Meat",
            "Others",
            "Seafood",
            "Snack Foods",
            "Soft Drinks",
            "Starchy Foods",
        ],
    )
    product_mrp = st.number_input("Product_MRP", min_value=0.0, value=150.0, step=0.5)
    store_id = st.selectbox("Store_Id", ["OUT001", "OUT002", "OUT003", "OUT004"])
    store_year = st.number_input(
        "Store_Establishment_Year", min_value=1960, max_value=2030, value=2000, step=1
    )
    store_size = st.selectbox("Store_Size", ["High", "Medium", "Low"])
    city_tier = st.selectbox("Store_Location_City_Type", ["Tier 1", "Tier 2", "Tier 3"])
    store_type = st.selectbox(
        "Store_Type",
        ["Departmental Store", "Food Mart", "Supermarket Type1", "Supermarket Type2"],
    )

    submit = st.form_submit_button("Predict")

if submit:
    # Build a single-row dataframe to feed the pipeline.
    row = {
        "Product_Weight": product_weight,
        "Product_Sugar_Content": product_sugar,
        "Product_Allocated_Area": product_alloc,
        "Product_Type": product_type,
        "Product_MRP": product_mrp,
        "Store_Id": store_id,
        "Store_Establishment_Year": store_year,
        "Store_Size": store_size,
        "Store_Location_City_Type": city_tier,
        "Store_Type": store_type,
    }

    X = pd.DataFrame([row])

    try:
        pred = float(model.predict(X)[0])
        st.success(f"Predicted Product_Store_Sales_Total: **{pred:,.2f}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info(
            "Likely causes: model.joblib is not a full preprocessing Pipeline OR input columns mismatch training."
        )
