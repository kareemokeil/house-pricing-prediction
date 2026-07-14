import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ==========================
# Load trained model
# ==========================
model = load_model("house_pricing.keras")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Enter the house information below to estimate its price.")

# ==========================
# Input Fields
# ==========================

st.subheader("House Features")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "Area (sq ft)",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        value=3
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        value=2
    )

with col2:
    stories = st.number_input(
        "Stories",
        min_value=1,
        value=2
    )

    parking = st.number_input(
        "Parking Spaces",
        min_value=0,
        value=1
    )

# ==========================
# Prediction
# ==========================

if st.button("Predict Price", use_container_width=True):

    X = np.array([[area, bedrooms, bathrooms, stories, parking]])

    X = scaler.transform(X)

    prediction = model.predict(X, verbose=0)

    st.success(
        f"### 💰 Estimated House Price: ${prediction[0][0]:,.2f}"
    )