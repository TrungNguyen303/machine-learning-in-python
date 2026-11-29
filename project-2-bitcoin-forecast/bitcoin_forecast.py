# ============================================================
# Project 2 – Bitcoin Price Forecast
# ============================================================

# Team Nickname:
# Mukbang

# Team Members:
# Trung Nguyen Van
# Harsh Sanghai

# ------------------------------------------------------------
# Forecast
# ------------------------------------------------------------
# Forecasted Bitcoin closing price on 26 January 2026 (USD):
# 89,459.74 USD

# ------------------------------------------------------------
# Data Source
# ------------------------------------------------------------
# Daily Bitcoin (BTC-USD) closing prices obtained from:
# https://coinmarketcap.com/currencies/bitcoin/historical-data/
#
# The dataset contains daily Bitcoin prices since its listing on
# CoinMarketCap. The daily closing price in USD is used.

# ------------------------------------------------------------
# Method Description
# ------------------------------------------------------------
# A univariate time series forecasting approach is applied.
#
# Variables used:
# - Daily Bitcoin closing price in USD (target variable)
# - Time index: daily calendar dates (UTC)
#
# The model is fitted to historical daily closing prices.
# First-order differencing is applied to handle non-stationarity.
# The fitted model is then used to forecast the Bitcoin closing
# price on 26 January 2026.

# ------------------------------------------------------------
# Model Choice Justification
# ------------------------------------------------------------
# ARIMA was chosen because Bitcoin prices form a non-stationary
# time series observed at regular daily intervals.
#
# The ARIMA(1,1,1) model handles trends through differencing and
# captures short-term dependencies in the data.
#
# For short-horizon forecasts, ARIMA provides a transparent,
# well-established baseline that is easy to interpret and
# reproducible.

from pathlib import Path

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

# Load historical Bitcoin price data
df = pd.read_csv(
    Path(__file__).parent / "data" / "bitcoinPrice.csv",
    sep=";",                # CoinMarketCap exports are semicolon-separated
    encoding="utf-8-sig",   # strip the byte-order mark on the first header
    parse_dates=["timeOpen", "timeClose"],
)

# Ensure UTC timezone consistency
df["timeOpen"] = df["timeOpen"].dt.tz_convert("UTC")
df["timeClose"] = df["timeClose"].dt.tz_convert("UTC")

# Use only finalized daily observations
now_utc = pd.Timestamp.now(tz="UTC")
df_model = df[df["timeClose"] < now_utc]

# Prepare daily time series of closing prices
y = (
    df_model
    .sort_values("timeOpen")
    .set_index("timeOpen")["close"]
    .asfreq("D")
    .ffill()
)

# Fit ARIMA(1,1,1) model
model = ARIMA(y, order=(1, 1, 1))
model_fit = model.fit()

# Forecast Bitcoin price for 26 January 2026
target_date = pd.Timestamp("2026-01-26", tz="UTC")
steps = (target_date - y.index.max()).days

forecast = model_fit.get_forecast(steps=steps)
predicted_price = forecast.predicted_mean.iloc[-1]

print(f"Forecasted Bitcoin closing price on 26 January 2026: {predicted_price:.2f} USD")