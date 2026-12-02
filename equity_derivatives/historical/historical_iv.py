
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.research.probabilistic_signals import (
    load_forecasts,
    get_calibration_errors,
    calculate_probabilistic_signal
)


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

VIX_URL = (
    "https://cdn.cboe.com/api/global/"
    "us_indices/daily_prices/VIX_History.csv"
)

FORECAST_MODEL = "GARCH"
HORIZON = 21

MIN_VOL_EDGE = 0.05
MIN_PROBABILITY = 0.70
COST_BUFFER = 0.01


# ====================================
# HISTORICAL VIX DATA
# ====================================

def download_vix_history():

    vix = pd.read_csv(VIX_URL)

    vix.columns = (
        vix.columns.str.strip().str.lower()
    )

    vix["date"] = pd.to_datetime(
        vix["date"],
        format="%m/%d/%Y"
    )

    vix["vix"] = pd.to_numeric(
        vix["close"],
        errors="coerce"
    ) / 100

    vix = (
        vix[["date", "vix"]]
        .dropna()
        .sort_values("date")
        .drop_duplicates("date")
    )

    vix = vix.loc[vix["vix"] > 0]

    vix["implied_variance"] = (
        vix["vix"] ** 2
    )

    return vix


# ====================================
# ALIGN FORECASTS AND MARKET IV
# ====================================

def merge_forecasts_with_iv(results, vix):

    forecasts = results.loc[
        (results["horizon"] == HORIZON)
        & (results["model"] == FORECAST_MODEL)
    ].copy()

    forecasts["date"] = (
        pd.to_datetime(
            forecasts["forecast_date"],
            utc=True
        )
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
        .dt.normalize()
    )

    merged = forecasts.merge(
        vix,
        on="date",
        how="inner",
        validate="one_to_one"
    )

    merged = (
        merged.sort_values("date")
        .reset_index(drop=True)
    )

    if merged.empty:
        raise RuntimeError(
            "No matching forecast and VIX dates."
        )

    return merged


# ====================================
# VOLATILITY RISK PREMIUM
# ====================================

def calculate_variance_edges(data):

    df = data.copy()

    # Positive values favor long volatility.

    df["predicted_vol_edge"] = (
        df["forecast_volatility"]
        - df["vix"]
    )

    df["actual_vol_edge"] = (
        df["realized_volatility"]
        - df["vix"]
    )

    df["predicted_variance_edge"] = (
        df["forecast_variance"]
        - df["implied_variance"]
    )

    df["actual_variance_edge"] = (
        df["realized_variance"]
        - df["implied_variance"]
    )

    # Conventional sign:
    # implied variance minus realized variance.

    df["realized_variance_risk_premium"] = (
        df["implied_variance"]
        - df["realized_variance"]
    )

    return df


# ====================================
# PROBABILISTIC SIGNALS
# ====================================

def attach_probabilistic_signals(
    data,
    historical_forecasts
):

    rows = []

    for _, row in data.iterrows():

        try:

            errors = get_calibration_errors(
                results=historical_forecasts,
                forecast_date=row["forecast_date"],
                horizon=HORIZON,
                model=FORECAST_MODEL
            )

        except ValueError:

            continue

        signal = calculate_probabilistic_signal(
            forecast_volatility=(
                row["forecast_volatility"]
            ),
            implied_volatility=row["vix"],
            historical_errors=errors,
            cost_buffer=COST_BUFFER
        )

        record = row.to_dict()

        record.update({

            "expected_realized_volatility":
                signal["expected_realized_volatility"],

            "probability_rv_above_iv":
                signal["probability_rv_above_iv"],

            "probability_rv_above_threshold":
                signal["probability_rv_above_threshold"],

            "expected_variance_edge":
                signal["expected_variance_edge"],

            "calibration_observations":
                signal["calibration_observations"]
        })

        rows.append(record)

    if not rows:
        raise RuntimeError(
            "No valid probabilistic forecasts."
        )

    return pd.DataFrame(rows)


# ====================================
# CONSTRUCT RESEARCH SIGNALS
# ====================================

def generate_historical_signals(data):

    df = data.copy()

    df["point_signal"] = (
        df["predicted_vol_edge"]
        >= MIN_VOL_EDGE
    )

    df["probability_signal"] = (
        df["probability_rv_above_threshold"]
        >= MIN_PROBABILITY
    )

    df["combined_signal"] = (
        df["point_signal"]
        & df["probability_signal"]
        & (df["expected_variance_edge"] > 0)
    )

    df["actual_rv_above_iv"] = (
        df["realized_volatility"]
        > df["vix"]
    )

    df["actual_rv_above_buffer"] = (
        df["realized_volatility"]
        > df["vix"] + COST_BUFFER
    )

    return df


# ====================================
# SIGNAL EVALUATION
# ====================================

def evaluate_signal(data, column, name):

    selected = (
        data
        if column is None
        else data.loc[data[column]]
    )

    if selected.empty:

        return {
            "Strategy": name,
            "Observations": 0,
            "Signal Frequency (%)": 0
        }

    return {

        "Strategy": name,

        "Observations":
            len(selected),

        "Signal Frequency (%)":
            len(selected) / len(data) * 100,

        "Mean VIX (%)":
            selected["vix"].mean() * 100,

        "Mean Forecast (%)":
            selected["forecast_volatility"]
            .mean() * 100,

        "Mean Realized (%)":
            selected["realized_volatility"]
            .mean() * 100,

        "Mean Predicted Edge (pts)":
            selected["predicted_vol_edge"]
            .mean() * 100,

        "Mean Actual Edge (pts)":
            selected["actual_vol_edge"]
            .mean() * 100,

        "RV Above IV (%)":
            selected["actual_rv_above_iv"]
            .mean() * 100,

        "RV Above Buffer (%)":
            selected["actual_rv_above_buffer"]
            .mean() * 100,

        "Mean Actual Variance Edge":
            selected["actual_variance_edge"]
            .mean(),

        "Mean Expected Variance Edge":
            selected["expected_variance_edge"]
            .mean()
    }


# ====================================
# REPORT
# ====================================

def report_historical_iv():

    print(
        "\n====== HISTORICAL IV ANALYSIS ======"
    )

    forecasts = load_forecasts()

    vix = download_vix_history()

    data = merge_forecasts_with_iv(
        forecasts,
        vix
    )

    data = calculate_variance_edges(data)

    data = attach_probabilistic_signals(
        data,
        forecasts
    )

    data = generate_historical_signals(data)

    print(f"Model: {FORECAST_MODEL}")
    print(f"Horizon: {HORIZON} trading days")

    print(
        f"Observations: {len(data)}"
    )

    print(
        f"Start Date: {data['date'].min()}"
    )

    print(
        f"End Date: {data['date'].max()}"
    )

    print(
        "\n====== VOLATILITY RISK PREMIUM ======"
    )

    print(
        f"Average VIX: "
        f"{data['vix'].mean():.2%}"
    )

    print(
        f"Average Forecast RV: "
        f"{data['forecast_volatility'].mean():.2%}"
    )

    print(
        f"Average Realized RV: "
        f"{data['realized_volatility'].mean():.2%}"
    )

    print(
        f"Average Variance Risk Premium: "
        f"{data['realized_variance_risk_premium'].mean():+.6f}"
    )

    summary = pd.DataFrame([

        evaluate_signal(
            data,
            None,
            "All Observations"
        ),

        evaluate_signal(
            data,
            "point_signal",
            "Point Estimate"
        ),

        evaluate_signal(
            data,
            "probability_signal",
            "Probabilistic"
        ),

        evaluate_signal(
            data,
            "combined_signal",
            "Combined"
        )
    ])

    print(
        "\n====== HISTORICAL SIGNAL PERFORMANCE ======"
    )

    print(
        summary.round(4)
        .to_string(index=False)
    )

    data.to_csv(
        BASE_DIR / "historical_iv_signals.csv",
        index=False
    )

    summary.to_csv(
        BASE_DIR / "historical_iv_summary.csv",
        index=False
    )

    vix.to_csv(
        BASE_DIR / "vix_history.csv",
        index=False
    )

    print("\nStatus: RESEARCH ONLY")

    return data, summary


if __name__ == "__main__":

    report_historical_iv()
