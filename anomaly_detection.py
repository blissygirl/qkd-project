# Anomaly Detection Module
from sklearn.ensemble import IsolationForest
import joblib
from preprocess import preprocess_data


def train_anomaly_model():
    X, df = preprocess_data()

    model = IsolationForest(contamination=0.05)
    model.fit(X)

    joblib.dump(model, "anomaly_model.pkl")

    # Convert anomaly predictions to readable labels
    anomaly_preds = model.predict(X)
    df["anomaly"] = ["Anomaly" if x == -1 else "Normal" for x in anomaly_preds]
    df.to_csv("qkd_with_anomaly.csv", index=False)


if __name__ == "__main__":
    train_anomaly_model()
