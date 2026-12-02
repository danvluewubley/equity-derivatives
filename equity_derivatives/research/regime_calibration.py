import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

BASE_DIR = DATA_DIR

SHRINKAGE = 30
MIN_OBSERVATIONS = 100
CALIBRATION_WINDOW = 252

MIN_VOL_EDGE = 0.05

REGIME_BINS = [
    0, 0.15, 0.20, 0.25, 0.30, np.inf
]

REGIME_LABELS = [
    "Low",
    "Normal",
    "Elevated",
    "High",
    "Extreme"
]


# ====================================
# LOAD DATA
# ====================================

def load_data():

    df = pd.read_csv(
        BASE_DIR / "historical_iv_signals.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:
        df[column] = pd.to_datetime(
            df[column],
            utc=True
        )

    df["regime"] = pd.cut(
        df["vix"],
        bins=REGIME_BINS,
        labels=REGIME_LABELS
    )

    # Multiplicative forecast errors
    # preserve positive volatility.

    df["log_error"] = np.log(
        df["realized_volatility"].clip(lower=1e-12)
        / df["forecast_volatility"].clip(lower=1e-12)
    )

    return df.sort_values(
        "forecast_date"
    ).reset_index(drop=True)


# ====================================
# WALK-FORWARD REGIME CALIBRATION
# ====================================

def calibrate_forecasts(df):

    rows = []

    for _, row in df.iterrows():

        historical = df.loc[
            df["realization_date"]
            <= row["forecast_date"]
        ].tail(CALIBRATION_WINDOW)

        if len(historical) < MIN_OBSERVATIONS:
            continue

        global_error = historical[
            "log_error"
        ].mean()

        regime_history = historical.loc[
            historical["regime"]
            == row["regime"]
        ]

        n_regime = len(regime_history)

        weight = (
            n_regime / (n_regime + SHRINKAGE)
        )

        if n_regime > 0:

            regime_error = regime_history[
                "log_error"
            ].mean()

        else:

            regime_error = global_error

        adjusted_error = (
            weight * regime_error
            + (1 - weight) * global_error
        )

        raw_forecast = row["forecast_volatility"]

        global_forecast = (
            raw_forecast * np.exp(global_error)
        )

        regime_forecast = (
            raw_forecast * np.exp(adjusted_error)
        )

        record = row.to_dict()

        record.update({

            "global_calibrated_forecast":
                global_forecast,

            "regime_calibrated_forecast":
                regime_forecast,

            "global_error":
                global_error,

            "regime_error":
                regime_error,

            "regime_weight":
                weight,

            "regime_observations":
                n_regime,

            "calibration_observations":
                len(historical)
        })

        rows.append(record)

    if not rows:
        raise RuntimeError(
            "Insufficient calibration history."
        )

    return pd.DataFrame(rows)


# ====================================
# FORECAST EVALUATION
# ====================================

def evaluate_models(df):

    models = {
        "Raw GARCH":
            "forecast_volatility",

        "Global Calibration":
            "global_calibrated_forecast",

        "Regime Calibration":
            "regime_calibrated_forecast"
    }

    rows = []

    for name, column in models.items():

        forecast = df[column].to_numpy()

        actual = df[
            "realized_volatility"
        ].to_numpy()

        error = forecast - actual

        ratio = (
            actual ** 2
            / np.maximum(forecast ** 2, 1e-12)
        )

        qlike = np.mean(
            ratio - np.log(
                np.maximum(ratio, 1e-12)
            ) - 1
        )

        rows.append({

            "Model": name,

            "Observations": len(df),

            "RMSE (pts)":
                np.sqrt(np.mean(error ** 2)) * 100,

            "MAE (pts)":
                np.mean(np.abs(error)) * 100,

            "Bias (pts)":
                np.mean(error) * 100,

            "QLIKE":
                qlike
        })

    return pd.DataFrame(rows)


# ====================================
# SIGNAL EVALUATION
# ====================================

def evaluate_signals(df):

    models = {
        "Raw GARCH":
            "forecast_volatility",

        "Global Calibration":
            "global_calibrated_forecast",

        "Regime Calibration":
            "regime_calibrated_forecast"
    }

    rows = []

    for name, column in models.items():

        selected = df.loc[
            df[column] - df["vix"]
            >= MIN_VOL_EDGE
        ]

        rows.append({

            "Model": name,

            "Signals": len(selected),

            "Signal Frequency (%)":
                len(selected) / len(df) * 100,

            "Mean Predicted Edge (pts)":
                (
                    selected[column]
                    - selected["vix"]
                ).mean() * 100,

            "Mean Actual Edge (pts)":
                selected["actual_vol_edge"]
                .mean() * 100,

            "Actual Variance Edge":
                selected["actual_variance_edge"]
                .mean(),

            "Hit Rate (%)":
                selected["actual_rv_above_iv"]
                .mean() * 100
        })

    return pd.DataFrame(rows)


# ====================================
# REPORT
# ====================================

def main():

    data = load_data()

    calibrated = calibrate_forecasts(data)

    evaluation = evaluate_models(calibrated)

    signals = evaluate_signals(calibrated)

    print("\n====== FORECAST CALIBRATION ======")

    print(
        evaluation.round(4)
        .to_string(index=False)
    )

    print("\n====== CALIBRATED TRADING SIGNALS ======")

    print(
        signals.round(4)
        .to_string(index=False)
    )

    print("\n====== EXTREME REGIME DIAGNOSTICS ======")

    extreme = calibrated.loc[
        calibrated["regime"] == "Extreme"
    ]

    columns = [
        "date",
        "vix",
        "forecast_volatility",
        "global_calibrated_forecast",
        "regime_calibrated_forecast",
        "realized_volatility",
        "regime_observations",
        "regime_weight"
    ]

    print(
        extreme[columns]
        .round(4)
        .to_string(index=False)
    )

    calibrated.to_csv(
        BASE_DIR / "regime_calibrated_forecasts.csv",
        index=False
    )

    evaluation.to_csv(
        BASE_DIR / "regime_calibration_summary.csv",
        index=False
    )

    signals.to_csv(
        BASE_DIR / "regime_calibrated_signals.csv",
        index=False
    )


if __name__ == "__main__":

    main()