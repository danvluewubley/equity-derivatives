
import numpy as np
import pandas as pd

from scipy.stats import norm
from pathlib import Path
from equity_derivatives.paths import DATA_DIR


BASE_DIR = DATA_DIR

FORECAST_PATH = (
    BASE_DIR / "volatility_forecasts.csv"
)

BENCHMARKS = [
    "EWMA",
    "HV10",
    "HV30",
    "HV90"
]


# ====================================
# QLIKE LOSS
# ====================================

def calculate_qlike(realized, forecast):

    realized = np.maximum(realized, 1e-12)
    forecast = np.maximum(forecast, 1e-12)

    ratio = realized / forecast

    return ratio - np.log(ratio) - 1


# ====================================
# NEWEY-WEST LONG-RUN VARIANCE
# ====================================

def newey_west_variance(values, lags):

    values = np.asarray(values, dtype=float)

    n = len(values)

    centered = values - values.mean()

    lags = min(lags, n - 1)

    variance = np.dot(
        centered, centered
    ) / n

    for lag in range(1, lags + 1):

        weight = 1 - lag / (lags + 1)

        covariance = np.dot(
            centered[lag:],
            centered[:-lag]
        ) / n

        variance += (
            2 * weight * covariance
        )

    return variance


# ====================================
# DIEBOLD-MARIANO TEST
# ====================================

def diebold_mariano_test(
    model_loss,
    benchmark_loss,
    lags
):

    differential = (
        np.asarray(benchmark_loss)
        - np.asarray(model_loss)
    )

    n = len(differential)

    mean_difference = differential.mean()

    long_run_variance = newey_west_variance(
        differential,
        lags
    )

    if long_run_variance <= 0:

        raise ValueError(
            "Invalid long-run variance."
        )

    standard_error = np.sqrt(
        long_run_variance / n
    )

    dm_statistic = (
        mean_difference / standard_error
    )

    p_value = (
        2 * norm.sf(abs(dm_statistic))
    )

    return {

        "Observations": n,

        "Mean Loss Improvement":
            mean_difference,

        "DM Statistic":
            dm_statistic,

        "P Value":
            p_value,

        "CI Lower":
            mean_difference
            - 1.96 * standard_error,

        "CI Upper":
            mean_difference
            + 1.96 * standard_error,

        "Significant at 5%":
            p_value < 0.05
    }


# ====================================
# COMPARE FORECAST MODELS
# ====================================

def compare_models(results):

    rows = []

    for horizon in sorted(
        results["horizon"].unique()
    ):

        subset = results[
            results["horizon"] == horizon
        ]

        forecasts = subset.pivot(
            index="forecast_date",
            columns="model",
            values="forecast_variance"
        ).sort_index()

        realized = (
            subset.groupby("forecast_date")[
                "realized_variance"
            ].first()
        )

        for benchmark in BENCHMARKS:

            aligned = forecasts[
                ["GARCH", benchmark]
            ].join(
                realized.rename("realized")
            ).dropna()

            garch_loss = calculate_qlike(
                aligned["realized"],
                aligned["GARCH"]
            )

            benchmark_loss = calculate_qlike(
                aligned["realized"],
                aligned[benchmark]
            )

            # Test sensitivity to the HAC bandwidth

            for lags in [
                int(horizon) - 1,
                int(horizon) * 2
            ]:

                test = diebold_mariano_test(
                    garch_loss,
                    benchmark_loss,
                    lags
                )

                rows.append({

                    "Horizon": horizon,

                    "Model": "GARCH",

                    "Benchmark": benchmark,

                    "HAC Lags": lags,

                    "GARCH QLIKE":
                        garch_loss.mean(),

                    "Benchmark QLIKE":
                        benchmark_loss.mean(),

                    **test
                })

    return pd.DataFrame(rows)


# ====================================
# REPORT
# ====================================

def report_forecast_statistics():

    results = pd.read_csv(
        FORECAST_PATH
    )

    comparison = compare_models(
        results
    )

    print(
        "\n====== STATISTICAL MODEL COMPARISON ======"
    )

    for horizon in comparison[
        "Horizon"
    ].unique():

        table = comparison[
            comparison["Horizon"] == horizon
        ]

        print(
            f"\n--- {horizon}-Day Forecast ---"
        )

        print(
            table.round(4)
            .to_string(index=False)
        )

    comparison.to_csv(
        BASE_DIR / "forecast_statistics.csv",
        index=False
    )

    return comparison


if __name__ == "__main__":

    report_forecast_statistics()
