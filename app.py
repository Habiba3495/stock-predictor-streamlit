import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Stock Prediction App", layout="centered")
st.title("📈 predict stock movement (Up / Down)")

# the model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.markdown("Enter the properties of the current day to predict the next move:")

features = ['volatility_20','volatility_50','SMA_20','SMA_50','RSI_14', 'day_of_week', 'is_month_end', 'is_quarter_end', 'daily_return']  # عدلي حسب بياناتك

inputs = []
for f in features:
    val = st.number_input(f"Enter value {f}:", value=0.0)
    inputs.append(val)

if st.button("predict"):
    X = np.array([inputs])
    pred = model.predict(X)[0]
    st.success(f"prediction : {'↗️ Up' if pred == 1 else '↘️ Down'}")
