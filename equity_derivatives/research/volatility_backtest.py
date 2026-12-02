
import numpy as np
import pandas as pd

from arch import arch_model
from equity_derivatives.core.marketprice import download_data
from pathlib import Path
from equity_derivatives.paths import DATA_DIR


# ====================================
# CONFIGURATION
# ====================================

TICKER = "SPY"
HISTORY_YEARS = 5

TRAINING_WINDOW = 504
TRADING_DAYS = 252

FORECAST_HORIZONS = [7, 21]

EWMA_LAMBDA = 0.94

# Refit every trading day
FORECAST_STEP = 1

OUTPUT_PATH = DATA_DIR

MODELS = [
    "HV10",
    "HV30",
    "HV90",
    "EWMA",
    "GARCH"
]


# ====================================
# LOAD HISTORICAL RETURNS
# ====================================

def load_returns():

    data = download_data(
        TICKER,
        years=HISTORY_YEARS
    )

    data = data.sort_index().copy()

    close = pd.to_numeric(
        data["close"],
        errors="coerce"
    ).dropna()

    if (close <= 0).any():
        raise ValueError("Invalid historical prices.")

    # Exclude today's potentially incomplete daily bar
    dates = pd.to_datetime(close.index)

    today = pd.Timestamp.now(
        tz="America/New_York"
    ).date()

    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York")

    close = close[dates.date < today]

    returns = np.log(
        close / close.shift(1)
    ).dropna()

    return returns


# ====================================
# HISTORICAL VOLATILITY
# ====================================

def forecast_historical_variance(
    returns,
    window
):

    # Zero-mean daily variance estimate

    daily_variance = np.mean(
        returns.iloc[-window:] ** 2
    )

    return daily_variance * TRADING_DAYS


# ====================================
# EWMA
# ====================================

def forecast_ewma_variance(
    returns,
    decay=EWMA_LAMBDA
):

    values = returns.to_numpy()

    variance = np.mean(
        values[:30] ** 2
    )

    for daily_return in values[30:]:

        variance = (
            decay * variance
            + (1 - decay) * daily_return ** 2
        )

    return variance * TRADING_DAYS


# ====================================
# GARCH(1,1)
# ====================================

def forecast_garch_variance(
    returns,
    max_horizon
):

    # Percentage returns improve numerical scaling

    scaled_returns = returns * 100

    model = arch_model(
        scaled_returns,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False
    )

    fitted = model.fit(
        disp="off",
        show_warning=False
    )

    if fitted.convergence_flag != 0:

        raise RuntimeError(
            "GARCH optimization failed."
        )

    forecast = fitted.forecast(
        horizon=max_horizon,
        method="analytic",
        reindex=False
    )

    daily_variances = (
        forecast.variance
        .iloc[-1]
        .to_numpy()
        / 10000
    )

    if (
        not np.isfinite(daily_variances).all()
        or (daily_variances <= 0).any()
    ):
        raise ValueError("Invalid GARCH forecast.")

    return daily_variances


# ====================================
# FORWARD REALIZED VARIANCE
# ====================================

def calculate_realized_variance(
    future_returns
):

    return (
        np.mean(future_returns ** 2)
        * TRADING_DAYS
    )


# ====================================
# WALK-FORWARD BACKTEST
# ====================================

def run_volatility_backtest(returns):

    results = []

    max_horizon = max(
        FORECAST_HORIZONS
    )

    if len(returns) < TRAINING_WINDOW + max_horizon:

        raise ValueError(
            "Insufficient historical data."
        )

    forecast_dates = range(
        TRAINING_WINDOW - 1,
        len(returns) - max_horizon,
        FORECAST_STEP
    )

    total_forecasts = len(forecast_dates)

    failed_fits = 0

    for count, t in enumerate(
        forecast_dates,
        start=1
    ):

        # Training ends on forecast date t.
        # No future observations enter the model.

        training = returns.iloc[
            t - TRAINING_WINDOW + 1:t + 1
        ]

        hv10 = forecast_historical_variance(
            training, 10
        )

        hv30 = forecast_historical_variance(
            training, 30
        )

        hv90 = forecast_historical_variance(
            training, 90
        )

        ewma = forecast_ewma_variance(
            training
        )

        try:

            garch_variances = forecast_garch_variance(
                training,
                max_horizon
            )

        except Exception as error:

            failed_fits += 1

            print(
                f"GARCH failed on "
                f"{returns.index[t]}: {error}"
            )

            # Skip this date for every model to maintain
            # identical evaluation samples.

            continue

        for horizon in FORECAST_HORIZONS:

            future = returns.iloc[
                t + 1:t + horizon + 1
            ]

            realized_variance = (
                calculate_realized_variance(future)
            )

            garch_variance = (
                np.mean(
                    garch_variances[:horizon]
                )
                * TRADING_DAYS
            )

            forecasts = {
                "HV10": hv10,
                "HV30": hv30,
                "HV90": hv90,
                "EWMA": ewma,
                "GARCH": garch_variance
            }

            for model, predicted_variance in (
                forecasts.items()
            ):

                results.append({

                    "forecast_date":
                        returns.index[t],

                    "realization_date":
                        future.index[-1],

                    "horizon":
                        horizon,

                    "model":
                        model,

                    "forecast_variance":
                        predicted_variance,

                    "realized_variance":
                        realized_variance,

                    "forecast_volatility":
                        np.sqrt(predicted_variance),

                    "realized_volatility":
                        np.sqrt(realized_variance)
                })

        if count % 50 == 0:

            print(
                f"Completed {count}/"
                f"{total_forecasts} forecast dates"
            )

    print(f"\nFailed GARCH Fits: {failed_fits}")

    results = pd.DataFrame(results)

    if results.empty:
        raise RuntimeError("No valid forecasts.")

    return results


# ====================================
# FORECAST EVALUATION
# ====================================

def evaluate_forecasts(results):

    rows = []

    for (horizon, model), group in results.groupby(
        ["horizon", "model"]
    ):

        predicted_vol = (
            group["forecast_volatility"]
            .to_numpy()
        )

        realized_vol = (
            group["realized_volatility"]
            .to_numpy()
        )

        predicted_var = np.maximum(
            group["forecast_variance"].to_numpy(),
            1e-12
        )

        realized_var = np.maximum(
            group["realized_variance"].to_numpy(),
            1e-12
        )

        errors = predicted_vol - realized_vol

        rmse = np.sqrt(
            np.mean(errors ** 2)
        )

        mae = np.mean(
            np.abs(errors)
        )

        bias = np.mean(errors)

        # QLIKE variance loss

        ratio = realized_var / predicted_var

        qlike = np.mean(
            ratio - np.log(ratio) - 1
        )

        correlation = np.corrcoef(
            predicted_vol,
            realized_vol
        )[0, 1]

        rows.append({

            "Horizon": horizon,

            "Model": model,

            "Observations": len(group),

            "Mean Forecast (%)":
                predicted_vol.mean() * 100,

            "Mean Realized (%)":
                realized_vol.mean() * 100,

            "RMSE (Vol Points)": rmse * 100,

            "MAE (Vol Points)": mae * 100,

            "Bias (Vol Points)": bias * 100,

            "QLIKE": qlike,

            "Correlation": correlation
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["Horizon", "QLIKE"])
        .reset_index(drop=True)
    )


# ====================================
# REPORT
# ====================================

def report_volatility_backtest():

    print("\n====== VOLATILITY BACKTEST ======")

    returns = load_returns()

    print(f"Ticker: {TICKER}")
    print(f"Historical Returns: {len(returns)}")
    print(f"Training Window: {TRAINING_WINDOW}")

    print(
        f"Historical Start: "
        f"{returns.index[0]}"
    )

    print(
        f"Historical End: "
        f"{returns.index[-1]}"
    )

    results = run_volatility_backtest(
        returns
    )

    summary = evaluate_forecasts(
        results
    )

    print("\n====== FORECAST EVALUATION ======")

    for horizon in FORECAST_HORIZONS:

        print(
            f"\n--- {horizon}-Day Forecast ---"
        )

        table = summary[
            summary["Horizon"] == horizon
        ]

        print(
            table.round(4)
            .to_string(index=False)
        )

        best = table.iloc[0]

        print(
            f"\nBest QLIKE Model: "
            f"{best['Model']}"
        )

    results.to_csv(
        OUTPUT_PATH / "volatility_forecasts.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_PATH / "volatility_backtest_summary.csv",
        index=False
    )

    print("\nBacktest results saved.")

    return results, summary


if __name__ == "__main__":

    report_volatility_backtest()
