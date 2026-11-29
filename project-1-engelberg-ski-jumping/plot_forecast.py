"""Chart the Ridge model's predicted scores for the strongest Engelberg candidates.

Runs engelberg_forecast.py to reuse its features and tuned alpha, refits the
final model, scores every athlete from the 20 Dec 2025 Engelberg start list and
saves images/forecast.png with the top 10 (predicted Top 5 highlighted).
"""

import contextlib
import io
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(HERE / "engelberg_forecast.py"))

df, features, target = g["df"], g["FEATURES"], g["TARGET_DATE"]
train = df[df["date"] < target]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=g["best_alpha"], random_state=42)),
]).fit(train[features], train["y"])

pool = df[df["location"].str.upper().str.contains("ENGELBERG")
          & (df["date"] == "2025-12-20")]["NAME"].unique()
latest = train.sort_values(["NAME", "date", "event_id"]).groupby("NAME").tail(1)
latest = latest[latest["NAME"].isin(pool)].copy()
latest["score"] = model.predict(latest[features])
top = latest.nlargest(10, "score").iloc[::-1]

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
colors = ["#C8102E" if i >= len(top) - 5 else "#B8C2CC" for i in range(len(top))]
bars = ax.barh(top["NAME"], top["score"], color=colors)
for bar, (_, row) in zip(bars, top.iterrows()):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{row['score']:.1f}", va="center", fontsize=9)

ax.set_title("Engelberg, 21 Dec 2025: predicted performance score (top 10)",
             fontsize=13, loc="left")
ax.set_xlabel("Ridge predicted score (higher = better finish)")
ax.set_xlim(top["score"].min() - 3, top["score"].max() + 2)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.25)
ax.text(0.99, 0.02, "Red: predicted Top 5", transform=ax.transAxes,
        ha="right", fontsize=9, color="#C8102E")
fig.tight_layout()

out = HERE / "images" / "forecast.png"
fig.savefig(out)
print(f"Saved {out}")
print(top.iloc[::-1][["NAME", "score"]].to_string(index=False))
