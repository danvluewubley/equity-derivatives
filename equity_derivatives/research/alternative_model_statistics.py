import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.research.forecast_statistics import (
    calculate_qlike,
    diebold_mariano_test
)

BASE_DIR = DATA_DIR

MODELS = [
    "GJR-GARCH",
    "EGARCH",
    "HAR-RV",
    "HAR-RV-VIX"
]

BENCHMARKS = [
    "GARCH",
    "VIX"
]


# ====================================
# MULTIPLE TESTING ADJUSTMENT
# ====================================

def holm_adjustment(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = np.maximum.accumulate(
        sorted_p * (n - np.arange(n))
    )

    adjusted = np.minimum(
        adjusted, 1.0
    )

    output = np.empty(n)

    output[order] = adjusted

    return output


# ====================================
# MODEL COMPARISON
# ====================================

def compare_models(results):

    rows = []

    for horizon in [7, 21]:

        subset = results.loc[
            results["horizon"] == horizon
        ]

        forecasts = subset.pivot(
            index="forecast_date",
            columns="model",
            values="forecast_variance"
        ).sort_index()

        realized = (
            subset.groupby("forecast_date")
            ["realized_variance"]
            .first()
        )

        for model in MODELS:

            for benchmark in BENCHMARKS:

                aligned = forecasts[
                    [model, benchmark]
                ].join(
                    realized.rename("realized")
                ).dropna()

                model_loss = calculate_qlike(
                    aligned["realized"],
                    aligned[model]
                )

                benchmark_loss = calculate_qlike(
                    aligned["realized"],
                    aligned[benchmark]
                )

                for lags in [
                    horizon - 1,
                    horizon * 2
                ]:

                    test = diebold_mariano_test(
                        model_loss=model_loss,
                        benchmark_loss=benchmark_loss,
                        lags=lags
                    )

                    rows.append({

                        "Horizon": horizon,
                        "Model": model,
                        "Benchmark": benchmark,
                        "HAC Lags": lags,

                        "Model QLIKE":
                            model_loss.mean(),

                        "Benchmark QLIKE":
                            benchmark_loss.mean(),

                        "QLIKE Improvement (%)":
                            (
                                1
                                - model_loss.mean()
                                / benchmark_loss.mean()
                            ) * 100,

                        **test
                    })

    comparison = pd.DataFrame(rows)

    # Adjust across all primary comparisons.
    # Treat wider bandwidth as sensitivity analysis.

    comparison["Primary Test"] = (
        comparison["HAC Lags"]
        == comparison["Horizon"] - 1
    )

    primary = comparison["Primary Test"]

    comparison["Adjusted P Value"] = np.nan

    comparison.loc[
        primary,
        "Adjusted P Value"
    ] = holm_adjustment(
        comparison.loc[primary, "P Value"]
    )

    comparison["Significant After Adjustment"] = (
        comparison["Adjusted P Value"] < 0.05
    )

    return comparison


# ====================================
# EXTREME FORECAST DIAGNOSTICS
# ====================================

def inspect_extreme_forecasts(results):

    df = results.copy()

    df["forecast_error"] = (
        df["forecast_volatility"]
        - df["realized_volatility"]
    )

    df["absolute_error"] = (
        df["forecast_error"].abs()
    )

    extreme = df.loc[
        df["model"] == "HAR-RV-VIX"
    ].sort_values(
        "absolute_error",
        ascending=False
    )

    return extreme.head(20)


# ====================================
# MAIN REPORT
# ====================================

def main():

    results = pd.read_csv(
        BASE_DIR /
        "alternative_volatility_forecasts.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        results[column] = pd.to_datetime(
            results[column]
        )

    comparison = compare_models(results)

    primary = comparison.loc[
        comparison["Primary Test"]
    ]

    columns = [
        "Horizon",
        "Model",
        "Benchmark",
        "QLIKE Improvement (%)",
        "DM Statistic",
        "P Value",
        "Adjusted P Value",
        "Significant After Adjustment"
    ]

    print(
        "\n====== STATISTICAL MODEL COMPARISON ======"
    )

    print(
        primary[columns]
        .round(4)
        .to_string(index=False)
    )

    extreme = inspect_extreme_forecasts(
        results
    )

    print(
        "\n====== HAR-RV-VIX FORECAST DIAGNOSTICS ======"
    )

    print(
        extreme[[
            "forecast_date",
            "horizon",
            "vix",
            "forecast_volatility",
            "realized_volatility",
            "forecast_error"
        ]].to_string(index=False)
    )

    comparison.to_csv(
        BASE_DIR /
        "alternative_model_statistics.csv",
        index=False
    )

    extreme.to_csv(
        BASE_DIR /
        "har_extreme_forecasts.csv",
        index=False
    )


if __name__ == "__main__":

    main()