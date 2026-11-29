# Machine Learning in Python

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-time%20series-4C72B0)
![matplotlib](https://img.shields.io/badge/matplotlib-11557C)

Coursework for **Machine Learning in Python** (course 0426, 2025/26 winter semester).

## Projects

| # | Project | Method | Highlights |
|---|---|---|---|
| 1 | [**Engelberg Ski Jumping Top-5**](project-1-engelberg-ski-jumping) | Ridge regression with time-safe form features | Predicts the Top 5 of the 21 Dec 2025 World Cup; `alpha` tuned on the course's own scoring rule |
| 2 | [**Bitcoin Price Forecast**](project-2-bitcoin-forecast) | ARIMA(1,1,1) time-series model | Forecast BTC close on 26 Jan 2026 from about 10 years of daily CoinMarketCap data: **$89,459.74** |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="project-1-engelberg-ski-jumping"><img src="project-1-engelberg-ski-jumping/images/forecast.png" alt="Engelberg Top-5 forecast chart"></a>
      <br><b>Project 1:</b> Engelberg Top-5
    </td>
    <td align="center" width="50%">
      <a href="project-2-bitcoin-forecast"><img src="project-2-bitcoin-forecast/images/forecast.png" alt="Bitcoin forecast chart"></a>
      <br><b>Project 2:</b> Bitcoin forecast
    </td>
  </tr>
</table>

## Getting started

```bash
git clone https://github.com/TrungNguyen303/machine-learning-in-python.git
cd machine-learning-in-python
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python project-1-engelberg-ski-jumping/engelberg_forecast.py
python project-2-bitcoin-forecast/bitcoin_forecast.py
```

## Repository layout

```
.
├── requirements.txt
├── project-1-engelberg-ski-jumping/
│   ├── engelberg_forecast.py   # submitted solution
│   ├── plot_forecast.py        # chart for the README
│   ├── data/ski_jumping_results.csv
│   └── images/forecast.png
└── project-2-bitcoin-forecast/
    ├── bitcoin_forecast.py     # submitted solution
    ├── plot_forecast.py        # chart for the README
    ├── data/bitcoinPrice.csv   # CoinMarketCap daily history
    └── images/forecast.png
```
