# Failure Prediction Module
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler


def train_lstm():
    df = pd.read_csv("qkd_dataset.csv")

    scaler = MinMaxScaler()
    qber_scaled = scaler.fit_transform(df[["QBER"]])

    X = []
    y = []

    for i in range(10, len(qber_scaled)):
        X.append(qber_scaled[i-10:i])
        y.append(qber_scaled[i])

    X, y = np.array(X), np.array(y)

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(10,1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    model.fit(X, y, epochs=5, batch_size=32)

    model.save("lstm_model.h5")


if __name__ == "__main__":
    train_lstm()
