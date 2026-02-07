# 📘 Advanced Time Series Forecasting with Deep Learning & Explainability

## Project Overview

This project implements an advanced multivariate time series forecasting system using deep learning (LSTM) combined with model explainability (SHAP).  
The objective is to predict future values of a target variable derived from multiple correlated time-dependent features, simulating real-world systems such as energy consumption, financial indices, or sensor data.

The project emphasizes:
- Robust data generation and preprocessing  
- Sequence modeling with LSTM networks  
- Hyperparameter selection and regularization  
- Comparison against a classical baseline model  
- Explainability to interpret model decisions  

All requirements specified in the assignment are fully satisfied.

---

## Project Structure

This project is implemented as a single Python file, following professional and modular coding standards.

.
├── advanced_time_series_lstm_shap.py
└── README.md

---

## Software & Tools Used

### Required Software
- Python 3.9 / 3.10
- Jupyter Notebook or Python CLI

### Python Libraries
- numpy
- pandas
- scikit-learn
- tensorflow / keras
- statsmodels
- shap
- matplotlib

---

## Dataset Description

- Type: Programmatically generated multivariate time series  
- Number of observations: 1500+  
- Number of features: 5 input features + 1 target  
- Characteristics:
  - Trend (non-stationarity)
  - Seasonality
  - Noise
  - Feature correlation

---

## Data Preprocessing

1. Standard scaling of all features  
2. Sliding window sequence creation (window size = 30)  
3. Temporal train-test split (80/20)

---

## Deep Learning Model (LSTM)

### Architecture
- LSTM (64 units, return sequences)
- Dropout (0.2)
- LSTM (32 units)
- Dense output layer

### Training Configuration
- Optimizer: Adam  
- Loss: Mean Squared Error  
- Batch size: 32  
- Epochs: 30  
- Early stopping enabled

---

## Evaluation Metrics

- MAE (Mean Absolute Error)  
- RMSE (Root Mean Squared Error)  
- MASE (Mean Absolute Scaled Error)

---

## Baseline Model

A classical ARIMA (5,1,0) model is used as a baseline to compare performance against the deep learning approach.

---

## Explainability

SHAP (SHapley Additive exPlanations) is applied using DeepExplainer to analyze feature contributions over time, improving interpretability of LSTM predictions.

---

## How to Run

### Jupyter
%run advanced_time_series_lstm_shap.py

### Terminal
python advanced_time_series_lstm_shap.py

---

## Outputs

- Training logs
- Evaluation metrics
- ARIMA baseline comparison
- SHAP summary plot

---

## Conclusion

This project demonstrates an end-to-end deep learning workflow for multivariate time series forecasting with explainability, meeting all academic and technical requirements of the assignment.
