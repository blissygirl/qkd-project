# Main Application
import streamlit as st
import pandas as pd
import joblib
from optimization_engine import optimize_parameters


st.title("AI-Based QKD Monitoring System")


df = pd.read_csv("qkd_dataset.csv")
st.line_chart(df[["QBER", "SKR"]])


anomaly_model = joblib.load("anomaly_model.pkl")
root_model = joblib.load("root_cause_model.pkl")


latest = df.iloc[-1:]
features = latest[["temperature","humidity","vibration","photon_count"]]


anomaly_pred = anomaly_model.predict(features)

# Handle both string and integer predictions
if isinstance(anomaly_pred[0], str):
    anomaly_status = anomaly_pred[0]
else:
    anomaly_status = "Anomaly" if anomaly_pred[0] == -1 else "Normal"

fault = root_model.predict(features)


st.write("Anomaly Status:", anomaly_status)
st.write("Root Cause:", fault[0])


action = optimize_parameters(latest["QBER"].values[0], 
                             latest["SKR"].values[0])


st.write("Optimization Action:", action)
