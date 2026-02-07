"""
Advanced Time Series Forecasting with Deep Learning and Explainability
Model: LSTM
Explainability: SHAP
Baseline: ARIMA

Author: Student
"""

# =========================
# 1. IMPORTS & CONFIG
# =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from statsmodels.tsa.arima.model import ARIMA
import shap

import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# =========================
# 2. DATA GENERATION
# =========================

def generate_multivariate_series(n_samples=1500):
    """
    Generates non-stationary, seasonal, noisy multivariate time series data
    """
    t = np.arange(n_samples)

    f1 = 0.05*t + 10*np.sin(2*np.pi*t/50) + np.random.normal(0, 1, n_samples)
    f2 = 0.03*t + 5*np.cos(2*np.pi*t/30) + np.random.normal(0, 1, n_samples)
    f3 = np.sin(2*np.pi*t/20) + np.random.normal(0, 0.5, n_samples)
    f4 = np.random.normal(0, 2, n_samples)
    f5 = np.log(t + 1) + np.random.normal(0, 0.2, n_samples)

    target = (
        0.4*f1 +
        0.3*f2 +
        0.2*f3 +
        0.1*f5 +
        np.random.normal(0, 1, n_samples)
    )

    return pd.DataFrame({
        "feature_1": f1,
        "feature_2": f2,
        "feature_3": f3,
        "feature_4": f4,
        "feature_5": f5,
        "target": target
    })


# =========================
# 3. PREPROCESSING
# =========================

def create_sequences(data, window_size=30):
    """
    Converts time series into supervised learning sequences
    """
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size, :-1])
        y.append(data[i+window_size, -1])
    return np.array(X), np.array(y)


# =========================
# 4. MODEL DEFINITION
# =========================

def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


# =========================
# 5. METRICS
# =========================

def mase(y_true, y_pred):
    naive = y_true[:-1]
    return np.mean(np.abs(y_true[1:] - y_pred[1:])) / np.mean(np.abs(y_true[1:] - naive))


# =========================
# 6. MAIN EXECUTION
# =========================

def main():
    print("\n--- Generating Dataset ---")
    data = generate_multivariate_series()
    print(data.head())

    print("\n--- Scaling & Windowing ---")
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    WINDOW_SIZE = 30
    X, y = create_sequences(scaled_data, WINDOW_SIZE)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("\n--- Training LSTM Model ---")
    model = build_lstm((X_train.shape[1], X_train.shape[2]))

    early_stop = EarlyStopping(patience=5, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    print("\n--- Evaluating Model ---")
    preds = model.predict(X_test).flatten()

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mase_val = mase(y_test, preds)

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MASE : {mase_val:.4f}")

    print("\n--- Baseline ARIMA ---")
    arima_train = data["target"][:split + WINDOW_SIZE]
    arima_test = data["target"][split + WINDOW_SIZE:]

    arima = ARIMA(arima_train, order=(5,1,0))
    arima_fit = arima.fit()
    arima_preds = arima_fit.forecast(steps=len(arima_test))

    print("ARIMA MAE:", mean_absolute_error(arima_test, arima_preds))

    print("\n--- SHAP Explainability ---")
    background = X_train[np.random.choice(X_train.shape[0], 100, replace=False)]
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(X_test[:50])

    shap.summary_plot(
        shap_values[0].reshape(50, -1),
        feature_names=[f"feature_{i}" for i in range(1, 6)],
        show=True
    )


# =========================
# 7. ENTRY POINT
# =========================

if __name__ == "__main__":
    main()
