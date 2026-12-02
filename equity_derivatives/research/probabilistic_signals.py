
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR


BASE_DIR = DATA_DIR

MIN_OBSERVATIONS = 100
CALIBRATION_WINDOW = 252
FORECAST_MODEL = "GARCH"


# ====================================
# HISTORICAL FORECAST ERRORS
# ====================================

def get_calibration_errors(
    results,
    forecast_date,
    horizon,
    model=FORECAST_MODEL
):

    forecast_date = pd.to_datetime(
        forecast_date,
        utc=True
    )

    historical = results.loc[
        (results["model"] == model)
        & (results["horizon"] == horizon)
        & (
            results["realization_date"]
            <= forecast_date
        )
    ].sort_values("forecast_date")

    historical = historical.tail(
        CALIBRATION_WINDOW
    )

    if len(historical) < MIN_OBSERVATIONS:

        raise ValueError(
            "Insufficient calibration observations."
        )

    errors = np.log(
        historical["realized_volatility"]
        / historical["forecast_volatility"]
    )

    return errors.to_numpy()


# ====================================
# PREDICTIVE DISTRIBUTION
# ====================================

def construct_volatility_distribution(
    forecast_volatility,
    historical_errors
):

    if forecast_volatility <= 0:
        raise ValueError("Invalid forecast.")

    return (
        forecast_volatility
        * np.exp(historical_errors)
    )


# ====================================
# PROBABILISTIC SIGNAL
# ====================================

def calculate_probabilistic_signal(
    forecast_volatility,
    implied_volatility,
    historical_errors,
    cost_buffer=0.01
):

    if implied_volatility <= 0:
        raise ValueError("Invalid implied volatility.")

    distribution = construct_volatility_distribution(
        forecast_volatility,
        historical_errors
    )

    threshold = implied_volatility + cost_buffer

    probability_above_iv = np.mean(
        distribution > implied_volatility
    )

    probability_above_threshold = np.mean(
        distribution > threshold
    )

    expected_realized_variance = np.mean(
        distribution ** 2
    )

    expected_variance_edge = (
        expected_realized_variance
        - implied_volatility ** 2
    )

    return {

        "forecast_volatility":
            forecast_volatility,

        "implied_volatility":
            implied_volatility,

        "point_estimate_edge":
            forecast_volatility
            - implied_volatility,

        "expected_realized_volatility":
            np.mean(distribution),

        "median_realized_volatility":
            np.median(distribution),

        "lower_volatility":
            np.quantile(distribution, 0.05),

        "upper_volatility":
            np.quantile(distribution, 0.95),

        "probability_rv_above_iv":
            probability_above_iv,

        "probability_rv_above_threshold":
            probability_above_threshold,

        "expected_variance_edge":
            expected_variance_edge,

        "calibration_observations":
            len(distribution)
    }


# ====================================
# LOAD DATA
# ====================================

def load_forecasts():

    results = pd.read_csv(
        BASE_DIR / "ensemble_forecasts.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        results[column] = pd.to_datetime(
            results[column],
            utc=True
        )

    return results


# ====================================
# RESEARCH EXAMPLE
# ====================================

if __name__ == "__main__":

    results = load_forecasts()

    horizon = 21

    forecast_date = results[
        "forecast_date"
    ].max()

    errors = get_calibration_errors(
        results,
        forecast_date,
        horizon
    )

    # Illustrative inputs, not a live trade signal

    signal = calculate_probabilistic_signal(
        forecast_volatility=0.22,
        implied_volatility=0.15,
        historical_errors=errors,
        cost_buffer=0.01
    )

    print(
        "\n====== PROBABILISTIC VOLATILITY SIGNAL ======"
    )

    for key, value in signal.items():

        label = key.replace("_", " ").title()

        if key == "calibration_observations":
            print(f"{label}: {value}")

        elif key == "expected_variance_edge":
            print(f"{label}: {value:+.6f}")

        else:
            print(f"{label}: {value:.2%}")

    print("\nStatus: RESEARCH ONLY")
