# Root Cause Model Module
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib


def train_root_cause():
    df = pd.read_csv("qkd_with_anomaly.csv")

    # Simulated labels
    conditions = [
        df["temperature"] > 30,
        df["vibration"] > 0.7,
        df["photon_count"] < 9000
    ]

    choices = ["Temperature Drift", "Detector Degradation", "Laser Instability"]
    df["fault"] = np.select(conditions, choices, default="Normal")

    X = df[["temperature", "humidity", "vibration", "photon_count"]]
    y = df["fault"]

    model = RandomForestClassifier()
    model.fit(X, y)

    joblib.dump(model, "root_cause_model.pkl")


if __name__ == "__main__":
    train_root_cause()
