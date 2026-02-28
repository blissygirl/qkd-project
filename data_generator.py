# Data Generator Module
import numpy as np
import pandas as pd


def generate_qkd_data(samples=5000):
    np.random.seed(42)

    temperature = np.random.normal(25, 2, samples)
    humidity = np.random.normal(50, 5, samples)
    vibration = np.random.normal(0.5, 0.1, samples)
    photon_count = np.random.normal(10000, 500, samples)

    qber = 0.02 + 0.001*temperature + 0.002*vibration
    skr = 1000 - (qber * 10000)

    # Introduce anomalies
    anomaly_indices = np.random.choice(samples, 200)
    qber[anomaly_indices] += np.random.uniform(0.05, 0.1, 200)

    df = pd.DataFrame({
        "temperature": temperature,
        "humidity": humidity,
        "vibration": vibration,
        "photon_count": photon_count,
        "QBER": qber,
        "SKR": skr
    })

    return df


if __name__ == "__main__":
    df = generate_qkd_data()
    df.to_csv("qkd_dataset.csv", index=False)
