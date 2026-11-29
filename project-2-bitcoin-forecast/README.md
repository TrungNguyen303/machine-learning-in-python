# Project 2: Bitcoin Price Forecast

> Forecast the Bitcoin closing price in USD on **26 January 2026**, as reported by
> [CoinMarketCap](https://coinmarketcap.com/currencies/bitcoin/historical-data/).

**Team Mukbang:** Trung Nguyen Van · Harsh Sanghai

<p align="center">
  <img src="images/forecast.png" alt="Bitcoin closing price over the last 120 days with the ARIMA forecast and 95% confidence interval" width="850">
</p>

## Result

| | |
|---|---|
| **Forecast for 26 Jan 2026 (close)** | **$89,459.74** |
| 95% confidence interval | $84,940 to $93,980 |
| Last observed close (22 Jan 2026) | $89,462.45 |
| Model | ARIMA(1, 1, 1) |

## Data

Daily BTC-USD OHLCV data exported from CoinMarketCap
([`data/bitcoinPrice.csv`](data/bitcoinPrice.csv)):

- **3,599 days**, from 17 March 2016 to 22 January 2026
- Semicolon-separated, one row per UTC day
- Target variable: `close` (daily closing price in USD)

## Method

1. Load the CoinMarketCap export and convert timestamps to UTC.
2. Keep only finished days (`timeClose` before now).
3. Build a regular daily series of closing prices, forward-filling any gaps.
4. Fit an **ARIMA(1, 1, 1)** model. First-order differencing handles the
   non-stationary trend, and the AR and MA terms capture short-term dependence.
5. Forecast 4 steps ahead, from 22 to 26 January 2026.

### Why ARIMA?

Bitcoin prices are a non-stationary series observed at regular daily intervals.
For a short horizon, ARIMA is a transparent, reproducible baseline that is easy
to interpret.

### What the model learned

The fitted coefficients are close to zero (AR ≈ −0.05, MA ≈ 0.01). Day-to-day
changes in Bitcoin's price are therefore almost unpredictable from their own
history, so the forecast stays very close to the last observed price, which is
how a random walk behaves. The widening confidence band shows how quickly the
uncertainty grows, even over four days.

## Run it

```bash
pip install -r ../requirements.txt
python bitcoin_forecast.py   # prints the forecast
python plot_forecast.py      # regenerates images/forecast.png
```

## Files

| File | Purpose |
|---|---|
| [`bitcoin_forecast.py`](bitcoin_forecast.py) | Submitted solution: loads the data, fits ARIMA and prints the forecast |
| [`plot_forecast.py`](plot_forecast.py) | Draws the chart above |
| [`data/bitcoinPrice.csv`](data/bitcoinPrice.csv) | CoinMarketCap daily history |

> **Note:** The CSV is semicolon-separated. The repo version of the script reads it
> with `sep=";"` and builds the data path from the script's location, so it runs
> from any folder.
