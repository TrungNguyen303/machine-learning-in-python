# # Project 1 — Engelberg Top-5 Forecast (Ridge Regression, ML)
# 
# This notebook is formatted for **submission** and includes the required sections:
# 
# 1. **Team's nickname**  
# 2. **Team members' names**  
# 3. **Clearly provided forecast** (Top-5 predicted places)  
# 4. **Brief method description** (model + variables used)  
# 5. **Reproducible code** (running all cells prints the forecast)

# ## 1) Team's nickname

TEAM_NICKNAME = "Mukbang"
print("1) TEAM NICKNAME:", TEAM_NICKNAME)

# ## 2) Team members' names

TEAM_MEMBERS = [
    "Member 1 Trung Nguyen Van",
    "Member 2 Harsh Sanghai",
]
print("2) TEAM MEMBERS :", ", ".join(TEAM_MEMBERS))

# ## 4) Method (brief description)
# 
# ### Model
# **Ridge Regression** (L2-regularized linear regression) trained to predict an **event performance score**.
# 
# ### Target label
# For each event:
# \[
# y = (\max(\text{RANK in event}) + 1 - \text{RANK})
# \]
# So higher `y` means a better finish.
# 
# ### How this produces Top-5
# For the target Engelberg event date (**21 Dec 2025**), we compute each athlete’s latest feature vector (built only from results **before** the target date),
# predict \(\hat{y}\), then **rank athletes by \(\hat{y}\)** and output the top 5.
# 
# ### Event definition (important)
# Each competition is treated as a separate event using:
# - `event_id = (date, location, HS, K)`  
# This avoids mixing multiple competition days at the same location.
# 
# ### Features (variables used)
# All features are **time-safe** (use only past results via `shift(1)`):
# 
# - `rank_mean_lastN`: rolling mean rank over last **N** starts  
# - `rank_std_lastN`: rolling std of rank over last **N** starts (consistency)  
# - `pts_mean_lastN`: rolling mean of `TOTAL_POINTS` over last **N** starts  
# - `n_prev`: number of previous starts in dataset (experience proxy)  
# - `eng_mean_rank_prev`: past-only average rank at **Engelberg**  
# - `hs_diff`: \(|HS - 140|\) (similarity to Engelberg hill size)  
# - `k_diff`: \(|K - 125|\) (similarity to Engelberg K-point)
# 
# ### Filtering (per brief)
# - Keep Engelberg history (previous years included in dataset)
# - For **2025** results, keep **Large Hill** only: `HS >= 130`
# 
# ### Validation / tuning
# - Time-based validation: the **last K events** before 21 Dec 2025
# - Choose Ridge `alpha` from a small grid by maximizing the course **small-points** score:
#   - 2 points: correct athlete in correct place  
#   - 1 point: athlete appears in Top-5 but wrong place  

# ## 5) Reproducible code

import os
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

DATA_PATH = Path(__file__).parent / "data" / "ski_jumping_results.csv"
TARGET_DATE = pd.Timestamp("2025-12-21")  # Engelberg competition date

LARGE_HILL_MIN_HS = 130
N_LAST = 5 # Typical effect: Smaller → more reactive to current form (good if jumpers’ form changes quickly) 
K_EVENTS = 8
ALPHAS = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]

# Load data

assert os.path.exists(DATA_PATH), f"File not found: {DATA_PATH}"

raw = pd.read_csv(DATA_PATH)
print("Loaded shape:", raw.shape)
print("Columns:", raw.columns.tolist())

def small_points_score(true_top5, pred_top5):
    """Course scoring: 2 points exact place, 1 point if inside top5 but wrong place."""
    score = 0
    true_pos = {name: i for i, name in enumerate(true_top5)}
    for i, name in enumerate(pred_top5):
        if name in true_pos:
            score += 2 if true_pos[name] == i else 1
    return score


def eval_small_points(events_df, model, features):
    """Average small-points across events in a dataset."""
    scores = []
    for _, g in events_df.groupby("event_id"):
        g = g.copy()
        g["pred_score"] = model.predict(g[features])
        true_top5 = g.sort_values("RANK")["NAME"].head(5).tolist()
        pred_top5 = g.sort_values("pred_score", ascending=False)["NAME"].head(5).tolist()
        scores.append(small_points_score(true_top5, pred_top5))
    return float(np.mean(scores)) if scores else float("nan")


def build_features_and_label(df):
    required_cols = ["NAME", "RANK", "TOTAL_POINTS", "Year", "date", "Event Location", "HS", "K"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    df = df.rename(columns={"Event Location": "location"}).copy()

    df["RANK"] = pd.to_numeric(df["RANK"], errors="coerce")
    df["TOTAL_POINTS"] = pd.to_numeric(df["TOTAL_POINTS"], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["HS"] = pd.to_numeric(df["HS"], errors="coerce")
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)

    df = df.dropna(subset=["NAME", "RANK", "TOTAL_POINTS", "Year", "date", "location", "HS", "K"]).copy()
    df = df[(df["RANK"] > 0) & (df["RANK"] < 250)].copy()

    # Filter 2025 to Large Hill only
    df_pre2025 = df[df["Year"] < 2025].copy()
    df_2025 = df[df["Year"] == 2025].copy()
    df_2025 = df_2025[df_2025["HS"] >= LARGE_HILL_MIN_HS].copy()
    df = pd.concat([df_pre2025, df_2025], ignore_index=True)

    df = df.sort_values(["date", "location", "HS", "K", "RANK"]).reset_index(drop=True)

    # event_id: treat each competition day as separate
    df["event_id"] = (
        df["date"].dt.strftime("%Y-%m-%d") + "|" +
        df["location"].astype(str) + "|" +
        df["HS"].round(0).astype(int).astype(str) + "|" +
        df["K"].round(0).astype(int).astype(str)
    )

    # Hill similarity to Engelberg
    ENG_HS, ENG_K = 140, 125
    df["hs_diff"] = (df["HS"] - ENG_HS).abs()
    df["k_diff"]  = (df["K"]  - ENG_K).abs()

    # Time-safe rolling features
    df = df.sort_values(["NAME", "date", "event_id", "RANK"]).reset_index(drop=True)

    df["rank_shift"] = df.groupby("NAME")["RANK"].shift(1)
    df["pts_shift"]  = df.groupby("NAME")["TOTAL_POINTS"].shift(1)

    df["rank_mean_lastN"] = (
        df.groupby("NAME")["rank_shift"].rolling(N_LAST, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df["rank_std_lastN"] = (
        df.groupby("NAME")["rank_shift"].rolling(N_LAST, min_periods=2).std().reset_index(level=0, drop=True)
    )
    df["pts_mean_lastN"] = (
        df.groupby("NAME")["pts_shift"].rolling(N_LAST, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df["rank_std_lastN"] = df["rank_std_lastN"].fillna(0.0)
    df["n_prev"] = df.groupby("NAME").cumcount()

    # Engelberg-only history (past only)
    df = df.sort_values(["date", "event_id", "RANK"]).reset_index(drop=True)
    df["is_engelberg"] = df["location"].astype(str).str.upper().str.contains("ENGELBERG")
    df["eng_rank_only"] = np.where(df["is_engelberg"], df["RANK"], np.nan)
    df["eng_rank_shift"] = df.groupby("NAME")["eng_rank_only"].shift(1)
    df["eng_mean_rank_prev"] = (
        df.groupby("NAME")["eng_rank_shift"].expanding(min_periods=1).mean().reset_index(level=0, drop=True)
    )

    features = [
        "rank_mean_lastN", "rank_std_lastN", "pts_mean_lastN", "n_prev",
        "eng_mean_rank_prev", "hs_diff", "k_diff",
    ]

    # Label
    df["max_rank_event"] = df.groupby("event_id")["RANK"].transform("max")
    df["y"] = (df["max_rank_event"] + 1 - df["RANK"]).astype(float)

    return df, features


def train_and_forecast(df, features):
    train_all = df[df["date"] < TARGET_DATE].copy()
    if train_all.empty:
        raise ValueError("No training rows before TARGET_DATE. Check date parsing or TARGET_DATE.")

    # Validation: last K events before target date
    event_dates = train_all.groupby("event_id")["date"].min().sort_values()
    val_event_ids = event_dates.tail(K_EVENTS).index.tolist()

    val_df = train_all[train_all["event_id"].isin(val_event_ids)].copy()
    trn_df = train_all[~train_all["event_id"].isin(val_event_ids)].copy()

    best_alpha = None
    best_score = -1e9

    for a in ALPHAS:
        model = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=a, random_state=42)),
        ])
        model.fit(trn_df[features], trn_df["y"])
        sp = eval_small_points(val_df, model, features)
        if sp > best_score:
            best_score, best_alpha = sp, a

    # Final model on all pre-target data
    final_model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=best_alpha, random_state=42)),
    ])
    final_model.fit(train_all[features], train_all["y"])

    # Candidate pool: Engelberg qualification (20 Dec 2025) if present; else all 2025 Large Hill athletes
    pool_df = df[
        (df["location"].astype(str).str.upper().str.contains("ENGELBERG")) &
        (df["date"] == pd.Timestamp("2025-12-20"))
    ].copy()

    if pool_df.empty:
        pool_names = sorted(df[df["Year"] == 2025]["NAME"].unique().tolist())
        pool_source = "all 2025 Large Hill athletes"
    else:
        pool_names = sorted(pool_df["NAME"].unique().tolist())
        pool_source = "Engelberg 20 Dec 2025 qualification participants"

    # Latest feature row per athlete before target date
    hist_before = df[df["date"] < TARGET_DATE].copy()
    last_rows = (
        hist_before.sort_values(["NAME", "date", "event_id"])
        .groupby("NAME")
        .tail(1)
    )
    pred_rows = last_rows[last_rows["NAME"].isin(pool_names)].copy()

    # Add pool athletes with no history
    missing = set(pool_names) - set(pred_rows["NAME"])
    if missing:
        add = pd.DataFrame({"NAME": list(missing)})
        for f in features:
            add[f] = np.nan
        pred_rows = pd.concat([pred_rows[["NAME"] + features], add[["NAME"] + features]], ignore_index=True)
    else:
        pred_rows = pred_rows[["NAME"] + features].copy()

    pred_rows["pred_score"] = final_model.predict(pred_rows[features])

    top5 = pred_rows.sort_values("pred_score", ascending=False).head(5).copy()
    top5.insert(0, "PREDICTED_PLACE", range(1, 6))
    forecast = top5[["PREDICTED_PLACE", "NAME"]].copy()

    return forecast, best_alpha, best_score, pool_source

# Build dataset with features + label, then train + forecast
df, FEATURES = build_features_and_label(raw)

forecast, best_alpha, val_score, pool_source = train_and_forecast(df, FEATURES)

# ## 3) Forecast (results of the tournament)

print("3) FORECAST — ENGELBERG (21 Dec 2025) TOP 5")
print("------------------------------------------")
print(forecast.to_string(index=False))
print()
print(f"(Model: Ridge Regression | tuned alpha={best_alpha} | validation small-points avg={val_score:.3f})")
print(f"(Candidate pool used: {pool_source})")

