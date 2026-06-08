import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title(
    "Apple Stock Price Forecasting"
)

model = st.selectbox(

    "Select Model",

    [
        "ARIMA",
        "SARIMA",
        "XGBoost",
        "LSTM",
        "Prophet"
    ]
)

if model == "ARIMA":

    forecast_df = pd.read_csv(
        "arima_forecast.csv"
    )

elif model == "SARIMA":

    forecast_df = pd.read_csv(
        "sarima_forecast.csv"
    )

elif model == "XGBoost":

    forecast_df = pd.read_csv(
        "xgb_forecast.csv"
    )

elif model == "LSTM":

    forecast_df = pd.read_csv(
        "lstm_forecast.csv"
    )

else:

    forecast_df = pd.read_csv(
        "prophet_forecast.csv"
    )

st.subheader(
    "Next 30 Day Forecast"
)

st.dataframe(
    forecast_df
)

fig, ax = plt.subplots(
    figsize=(12,5)
)

ax.plot(
    forecast_df['Date'],
    forecast_df['Forecast']
)

ax.set_title(
    f"{model} Forecast"
)

plt.xticks(rotation=45)

st.pyplot(fig)

metrics = pd.read_csv(
    "model_metrics.csv"
)

st.subheader(
    "Model Comparison"
)

st.dataframe(
    metrics.sort_values(
        by='RMSE'
    )
)