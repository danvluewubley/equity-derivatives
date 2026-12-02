
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.research.volatility_backtest import evaluate_forecasts


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

GARCH_WEIGHT = 0.50
EWMA_WEIGHT = 0.50

MIN_CALIBRATION_OBSERVATIONS = 100

LOWER_QUANTILE = 0.10
UPPER_QUANTILE = 0.90


# ====================================
# CONSTRUCT ENSEMBLE
# ====================================

def construct_ensemble(results):

    ensemble_rows = []

    for horizon in results["horizon"].unique():

        subset = results[
            results["horizon"] == horizon
        ]

        forecasts = subset.pivot(
            index="forecast_date",
            columns="model",
            values="forecast_variance"
        )

        metadata = (
            subset.groupby("forecast_date")
            .agg(
                realization_date=(
                    "realization_date", "first"
                ),
                realized_variance=(
                    "realized_variance", "first"
                )
            )
        )

        aligned = forecasts[
            ["GARCH", "EWMA"]
        ].join(metadata).dropna()

        aligned["forecast_variance"] = (
            GARCH_WEIGHT * aligned["GARCH"]
            + EWMA_WEIGHT * aligned["EWMA"]
        )

        aligned["forecast_volatility"] = (
            np.sqrt(aligned["forecast_variance"])
        )

        aligned["realized_volatility"] = (
            np.sqrt(aligned["realized_variance"])
        )

        aligned["model"] = "ENSEMBLE"
        aligned["horizon"] = horizon

        ensemble_rows.append(
            aligned.reset_index()[results.columns]
        )

    ensemble = pd.concat(
        ensemble_rows,
        ignore_index=True
    )

    return pd.concat(
        [results, ensemble],
        ignore_index=True
    )


# ====================================
# WALK-FORWARD PREDICTION INTERVALS
# ====================================

def calculate_prediction_intervals(results):

    rows = []

    for (horizon, model), group in results.groupby(
        ["horizon", "model"]
    ):

        group = (
            group.sort_values("forecast_date")
            .reset_index(drop=True)
            .copy()
        )

        # Log-ratio errors preserve positive volatility.

        group["forecast_error"] = np.log(
            group["realized_volatility"].clip(
                lower=1e-12
            )
            / group["forecast_volatility"].clip(
                lower=1e-12
            )
        )

        for _, row in group.iterrows():

            # Only use errors whose realization
            # windows have already finished.

            historical_errors = group.loc[
                group["realization_date"]
                <= row["forecast_date"],
                "forecast_error"
            ]

            if (
                len(historical_errors)
                < MIN_CALIBRATION_OBSERVATIONS
            ):
                continue

            lower_error = historical_errors.quantile(
                LOWER_QUANTILE
            )

            upper_error = historical_errors.quantile(
                UPPER_QUANTILE
            )

            forecast = row["forecast_volatility"]

            lower = forecast * np.exp(lower_error)
            upper = forecast * np.exp(upper_error)

            realized = row["realized_volatility"]

            rows.append({

                "forecast_date":
                    row["forecast_date"],

                "realization_date":
                    row["realization_date"],

                "horizon": horizon,

                "model": model,

                "forecast_volatility": forecast,

                "realized_volatility": realized,

                "lower_volatility": lower,

                "upper_volatility": upper,

                "interval_width": upper - lower,

                "covered": lower <= realized <= upper,

                "below_interval": realized < lower,

                "above_interval": realized > upper,

                "calibration_observations":
                    len(historical_errors)
            })

    return pd.DataFrame(rows)


# ====================================
# EVALUATE UNCERTAINTY
# ====================================

def evaluate_prediction_intervals(intervals):

    if intervals.empty:
        raise ValueError(
            "Insufficient calibration history."
        )

    summary = (
        intervals.groupby(["horizon", "model"])
        .agg(
            Observations=("covered", "size"),
            Coverage=("covered", "mean"),
            Below_Interval=("below_interval", "mean"),
            Above_Interval=("above_interval", "mean"),
            Average_Width=("interval_width", "mean")
        )
        .reset_index()
    )

    percentage_columns = [
        "Coverage",
        "Below_Interval",
        "Above_Interval",
        "Average_Width"
    ]

    summary[percentage_columns] *= 100

    return summary


# ====================================
# REPORT
# ====================================

def report_forecast_uncertainty():

    results = pd.read_csv(
        BASE_DIR / "volatility_forecasts.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        results[column] = pd.to_datetime(
            results[column],
            utc=True
        )

    combined = construct_ensemble(results)

    evaluation = evaluate_forecasts(combined)

    print("\n====== ENSEMBLE EVALUATION ======")

    print(
        evaluation.round(4)
        .to_string(index=False)
    )

    intervals = calculate_prediction_intervals(
        combined
    )

    uncertainty = evaluate_prediction_intervals(
        intervals
    )

    print("\n====== FORECAST UNCERTAINTY ======")

    print("Target Prediction Coverage: 80%")

    print(
        uncertainty.round(4)
        .to_string(index=False)
    )

    combined.to_csv(
        BASE_DIR / "ensemble_forecasts.csv",
        index=False
    )

    intervals.to_csv(
        BASE_DIR / "forecast_intervals.csv",
        index=False
    )

    uncertainty.to_csv(
        BASE_DIR / "forecast_uncertainty_summary.csv",
        index=False
    )

    return combined, intervals, uncertainty


if __name__ == "__main__":

    report_forecast_uncertainty()
