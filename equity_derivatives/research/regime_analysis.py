import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

BASE_DIR = DATA_DIR

df = pd.read_csv(
    BASE_DIR / "historical_iv_signals.csv"
)

df["date"] = pd.to_datetime(df["date"])

df["forecast_error"] = (
    df["forecast_volatility"]
    - df["realized_volatility"]
)

df["vix_regime"] = pd.cut(
    df["vix"],
    bins=[0, 0.15, 0.20, 0.25, 0.30, np.inf],
    labels=[
        "Low",
        "Normal",
        "Elevated",
        "High",
        "Extreme"
    ]
)

summary = (
    df.groupby("vix_regime", observed=True)
    .agg(
        Observations=("vix", "size"),
        Mean_IV=("vix", "mean"),
        Mean_Forecast=("forecast_volatility", "mean"),
        Mean_Realized=("realized_volatility", "mean"),
        Forecast_Bias=("forecast_error", "mean"),
        Actual_Edge=("actual_vol_edge", "mean"),
        Variance_Edge=("actual_variance_edge", "mean"),
        Hit_Rate=("actual_rv_above_iv", "mean")
    )
)

summary["RMSE"] = (
    df.groupby("vix_regime", observed=True)
    ["forecast_error"]
    .apply(lambda x: np.sqrt(np.mean(x ** 2)))
)

print("\n====== VOLATILITY REGIME ANALYSIS ======")

print(summary.round(4).to_string())

print("\n====== FAILED LONG VOLATILITY SIGNALS ======")

signals = df.loc[df["point_signal"]]

print(
    signals[[
        "date",
        "vix",
        "forecast_volatility",
        "realized_volatility",
        "forecast_error",
        "actual_vol_edge"
    ]].round(4).to_string(index=False)
)

summary.to_csv(
    BASE_DIR / "regime_analysis.csv"
)