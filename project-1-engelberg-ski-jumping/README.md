# Project 1: Engelberg Ski Jumping Top-5 Forecast

> Predict the ski jumpers who will finish in the **top 5** of the Men's Ski Jumping
> World Cup in **Engelberg on 21 December 2025**.

**Team Mukbang:** Trung Nguyen Van · Harsh Sanghai

<p align="center">
  <img src="images/forecast.png" alt="Ridge predicted performance scores for the top 10 Engelberg candidates, with the predicted Top 5 highlighted" width="800">
</p>

## Forecast

| Place | Athlete |
|:---:|---|
| 🥇 1 | KOBAYASHI Ryoyu |
| 🥈 2 | LANISEK Anze |
| 🥉 3 | PREVC Domen |
| 4 | TSCHOFENIG Daniel |
| 5 | KRAFT Stefan |

**Model:** Ridge regression · tuned `alpha = 0.01` · validation small-points average **2.125 / 10**

### Scoring rules (from the course brief)

- **2 small points:** correct athlete in the correct place
- **1 small point:** athlete finishes in the top 5, but in a different place

## Data

FIS World Cup results ([`data/ski_jumping_results.csv`](data/ski_jumping_results.csv)):
704 rows, 110 athletes, with both rounds' distance, judge, wind and gate points.

| Season | Competitions |
|---|---|
| 2019 to 2024 | Engelberg, 2 days per year (HS 140) |
| 2025 | Lillehammer (2), Falun (2), Wisla (2), Engelberg 20 Dec |

For 2025, only **large hill** results (HS ≥ 130) are kept, which drops the Falun normal hill.

## Method

Each competition day is its own event, `event_id = (date, location, HS, K)`. A Ridge
model learns to predict a **performance score** for each athlete in each event:

$$y = \max(\text{rank in event}) + 1 - \text{rank}$$

so a higher score means a better finish. Ranking the athletes on the 20 Dec 2025 Engelberg
start list by predicted score gives the Top 5.

### Features

Every feature uses only results from **before** the event it describes (`shift(1)`),
so there is no look-ahead leakage.

| Feature | Meaning |
|---|---|
| `rank_mean_lastN` | Mean rank over the last 5 starts (current form) |
| `rank_std_lastN` | Standard deviation of rank over the last 5 starts (consistency) |
| `pts_mean_lastN` | Mean total points over the last 5 starts |
| `n_prev` | Number of previous starts (experience) |
| `eng_mean_rank_prev` | Average past rank at Engelberg (hill specialist) |
| `hs_diff`, `k_diff` | How far the hill's size and K-point are from Engelberg's (HS 140, K 125) |

### Validation and tuning

- **Time-based split:** the last 8 events before 21 Dec 2025 are held out for validation.
- `alpha` is chosen from a grid (0.01 to 1000) to **maximize the course's own
  small-points score** on those events, not mean squared error.
- The final model is refit on all data before the target date.

Pipeline: median imputation → standard scaling → Ridge.

## Run it

```bash
pip install -r ../requirements.txt
python engelberg_forecast.py   # prints the Top 5
python plot_forecast.py        # regenerates images/forecast.png
```

## Files

| File | Purpose |
|---|---|
| [`engelberg_forecast.py`](engelberg_forecast.py) | Submitted solution: features, tuning, final model and Top 5 |
| [`plot_forecast.py`](plot_forecast.py) | Draws the chart above |
| [`data/ski_jumping_results.csv`](data/ski_jumping_results.csv) | FIS results (submitted as `RAW_DATA_new 1.csv`) |
