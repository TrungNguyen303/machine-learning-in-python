"""Draw the ARIMA(1,1,1) forecast used in bitcoin_forecast.py as a chart.

Saves images/forecast.png: the last 120 days of closing prices, the
forecast path to 26 January 2026 and its 95% confidence band.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

HERE = Path(__file__).parent
TARGET = pd.Timestamp("2026-01-26", tz="UTC")

df = pd.read_csv(
    HERE / "data" / "bitcoinPrice.csv",
    sep=";",
    encoding="utf-8-sig",
    parse_dates=["timeOpen", "timeClose"],
)
y = df.sort_values("timeOpen").set_index("timeOpen")["close"].asfreq("D").ffill()

fit = ARIMA(y, order=(1, 1, 1)).fit()
fc = fit.get_forecast(steps=(TARGET - y.index.max()).days)
mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.05)

# Connect the forecast line to the last observed close
last = y.iloc[[-1]]
mean_line = pd.concat([last, mean])

hist = y.loc[y.index.max() - pd.Timedelta(days=120):]

fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
ax.plot(hist.index, hist.values, color="#F7931A", lw=2, label="BTC close (CoinMarketCap)")
ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color="#3B6FB6", alpha=0.18,
                label="95% confidence interval")
ax.plot(mean_line.index, mean_line.values, color="#3B6FB6", lw=2, ls="--",
        label="ARIMA(1,1,1) forecast")
ax.scatter([mean.index[-1]], [mean.iloc[-1]], color="#3B6FB6", zorder=5)
ax.annotate(f"26 Jan 2026\n${mean.iloc[-1]:,.2f}", (mean.index[-1], mean.iloc[-1]),
            xytext=(-150, -55), textcoords="offset points", fontsize=10, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#3B6FB6"))

ax.set_title("Bitcoin closing price: last 120 days and forecast", fontsize=13, loc="left")
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()

out = HERE / "images" / "forecast.png"
fig.savefig(out)
print(f"Saved {out}")
