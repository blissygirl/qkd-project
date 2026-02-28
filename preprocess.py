# Preprocessing Module
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


def preprocess_data():
    df = pd.read_csv("qkd_dataset.csv")

    scaler = StandardScaler()
    features = df.drop(["QBER", "SKR"], axis=1)
    scaled_features = scaler.fit_transform(features)

    joblib.dump(scaler, "scaler.pkl")

    return scaled_features, df


if __name__ == "__main__":
    preprocess_data()
