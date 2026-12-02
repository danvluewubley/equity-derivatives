
import numpy as np
import pandas as pd

from arch import arch_model
from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.core.marketprice import download_data
from equity_derivatives.historical.historical_iv import download_vix_history
from equity_derivatives.research.volatility_backtest import evaluate_forecasts


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

TICKER = "SPY"
HISTORY_YEARS = 15

TRAINING_WINDOW = 756
TRADING_DAYS = 252

HORIZONS = [7, 21]
FORECAST_STEP = 1

EGARCH_SIMULATIONS = 5000
RANDOM_SEED = 42

# Research period already inspected previously.
TEST_START = pd.Timestamp("2023-12-01")

MODELS = [
    "GARCH",
    "GJR-GARCH",
    "EGARCH",
    "HAR-RV",
    "HAR-RV-VIX",
    "VIX"
]


# ====================================
# HISTORICAL DATA
# ====================================

def load_market_data():

    data = download_data(
        TICKER,
        years=HISTORY_YEARS
    ).copy()

    if isinstance(data.index, pd.MultiIndex):

        if "symbol" in data.index.names:
            data = data.xs(
                TICKER,
                level="symbol"
            )

    dates = pd.DatetimeIndex(
        pd.to_datetime(data.index)
    )

    if dates.tz is not None:

        dates = (
            dates.tz_convert("America/New_York")
            .tz_localize(None)
        )

    data.index = dates.normalize()

    data = (
        data.sort_index()
        .loc[lambda x: ~x.index.duplicated()]
    )

    today = (
        pd.Timestamp.now(
            tz="America/New_York"
        )
        .tz_localize(None)
        .normalize()
    )

    data = data.loc[data.index < today]

    close = pd.to_numeric(
        data["close"],
        errors="coerce"
    )

    if close.isna().any() or (close <= 0).any():
        raise ValueError("Invalid closing prices.")

    df = pd.DataFrame({
        "close": close
    })

    df["returns"] = np.log(
        df["close"] / df["close"].shift(1)
    )

    df["daily_variance"] = (
        df["returns"] ** 2
    )

    vix = download_vix_history()

    vix = vix.set_index("date")

    df = df.join(
        vix[["vix"]],
        how="left"
    )

    df["vix_variance"] = df["vix"] ** 2

    return df


# ====================================
# HAR-RV FEATURES
# ====================================

def prepare_har_features(df):

    df = df.copy()

    df["rv_daily"] = (
        df["daily_variance"]
        * TRADING_DAYS
    )

    df["rv_weekly"] = (
        df["daily_variance"]
        .rolling(5)
        .mean()
        * TRADING_DAYS
    )

    df["rv_monthly"] = (
        df["daily_variance"]
        .rolling(22)
        .mean()
        * TRADING_DAYS
    )

    for horizon in HORIZONS:

        # Future target uses t+1 through t+h.
        # It must never enter the training sample
        # before its realization window finishes.

        df[f"target_{horizon}"] = (
            df["daily_variance"]
            .rolling(horizon)
            .mean()
            .shift(-horizon)
            * TRADING_DAYS
        )

    return df


# ====================================
# GARCH FAMILY
# ====================================

def forecast_garch_family(
    returns,
    model_name,
    max_horizon
):

    specifications = {

        "GARCH": {
            "vol": "GARCH",
            "o": 0
        },

        "GJR-GARCH": {
            "vol": "GARCH",
            "o": 1
        },

        "EGARCH": {
            "vol": "EGARCH",
            "o": 1
        }
    }

    specification = specifications[
        model_name
    ]

    model = arch_model(
        returns * 100,
        mean="Zero",
        vol=specification["vol"],
        p=1,
        o=specification["o"],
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
            f"{model_name} failed to converge."
        )

    if model_name == "EGARCH":

        rng = np.random.default_rng(
            RANDOM_SEED
        )

        forecast = fitted.forecast(
            horizon=max_horizon,
            method="simulation",
            simulations=EGARCH_SIMULATIONS,
            rng=rng.standard_normal,
            reindex=False
        )

    else:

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

        raise ValueError(
            f"Invalid {model_name} forecast."
        )

    return daily_variances


# ====================================
# HAR-RV REGRESSION
# ====================================

def forecast_har(
    df,
    t,
    horizon,
    include_vix=False
):

    features = [
        "rv_daily",
        "rv_weekly",
        "rv_monthly"
    ]

    if include_vix:

        features.append(
            "vix_variance"
        )

    target = f"target_{horizon}"

    # Last usable training origin is t-horizon.
    # Its realized target ends on date t.

    end = t - horizon

    start = max(
        0,
        end - TRAINING_WINDOW + 1
    )

    training = df.iloc[
        start:end + 1
    ][features + [target]].dropna()

    if len(training) < 500:

        raise ValueError(
            "Insufficient HAR training data."
        )

    X = np.log(
        training[features]
        .clip(lower=1e-12)
        .to_numpy()
    )

    y = np.log(
        training[target]
        .clip(lower=1e-12)
        .to_numpy()
    )

    X = np.column_stack([
        np.ones(len(X)),
        X
    ])

    coefficients = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )[0]

    current_features = (
        df.iloc[t][features]
        .to_numpy(dtype=float)
    )

    if not np.isfinite(
        current_features
    ).all():

        raise ValueError(
            "Missing HAR features."
        )

    current_features = np.log(
        np.maximum(
            current_features,
            1e-12
        )
    )

    current_X = np.concatenate([
        [1.0],
        current_features
    ])

    predicted_log_variance = (
        current_X @ coefficients
    )

    # Duan-style smearing adjustment:
    # correct the log-to-level transformation
    # using training residuals only.

    residuals = (
        y - X @ coefficients
    )

    smearing_factor = np.mean(
        np.exp(residuals)
    )

    predicted_variance = (
        np.exp(predicted_log_variance)
        * smearing_factor
    )

    if (
        not np.isfinite(predicted_variance)
        or predicted_variance <= 0
    ):

        raise ValueError(
            "Invalid HAR variance forecast."
        )

    return predicted_variance


# ====================================
# WALK-FORWARD BACKTEST
# ====================================

def run_backtest(df):

    rows = []
    failures = []

    max_horizon = max(HORIZONS)

    start = (
        TRAINING_WINDOW
        + max_horizon
        + 22
    )

    origins = range(
        start,
        len(df) - max_horizon,
        FORECAST_STEP
    )

    for count, t in enumerate(
        origins,
        start=1
    ):

        training_returns = df[
            "returns"
        ].iloc[
            t - TRAINING_WINDOW + 1:t + 1
        ].dropna()

        try:

            garch_forecasts = {}

            for model in [
                "GARCH",
                "GJR-GARCH",
                "EGARCH"
            ]:

                garch_forecasts[model] = (
                    forecast_garch_family(
                        training_returns,
                        model,
                        max_horizon
                    )
                )

            vix_variance = float(
                df.iloc[t]["vix_variance"]
            )

            if (
                not np.isfinite(vix_variance)
                or vix_variance <= 0
            ):

                raise ValueError(
                    "Missing VIX observation."
                )

            origin_rows = []

            for horizon in HORIZONS:

                realized_variance = (
                    df.iloc[t][
                        f"target_{horizon}"
                    ]
                )

                forecasts = {

                    model: (
                        daily_variances[:horizon]
                        .mean()
                        * TRADING_DAYS
                    )

                    for model, daily_variances
                    in garch_forecasts.items()
                }

                forecasts["HAR-RV"] = (
                    forecast_har(
                        df,
                        t,
                        horizon,
                        include_vix=False
                    )
                )

                forecasts["HAR-RV-VIX"] = (
                    forecast_har(
                        df,
                        t,
                        horizon,
                        include_vix=True
                    )
                )

                forecasts["VIX"] = vix_variance

                for model, variance in (
                    forecasts.items()
                ):

                    origin_rows.append({

                        "forecast_date":
                            df.index[t],

                        "realization_date":
                            df.index[t + horizon],

                        "horizon": horizon,

                        "model": model,

                        "forecast_variance":
                            variance,

                        "realized_variance":
                            realized_variance,

                        "forecast_volatility":
                            np.sqrt(variance),

                        "realized_volatility":
                            np.sqrt(realized_variance),

                        "vix":
                            np.sqrt(vix_variance)
                    })

            # Only retain dates on which all
            # models successfully forecasted.

            rows.extend(origin_rows)

        except Exception as error:

            failures.append({

                "date": df.index[t],

                "error": str(error)
            })

        if count % 25 == 0:

            print(
                f"Completed {count}/"
                f"{len(origins)} forecast dates"
            )

    results = pd.DataFrame(rows)

    if results.empty:

        raise RuntimeError(
            "No valid forecasts generated."
        )

    print(f"\nAttempted origins: {len(origins)}")
    print(f"Failed origins: {len(failures)}")

    pd.DataFrame(
        failures,
        columns=["date", "error"]
    ).to_csv(
        BASE_DIR / "alternative_model_failures.csv",
        index=False
    )

    return results


# ====================================
# PERIOD EVALUATION
# ====================================

def evaluate_periods(results):

    development = results.loc[
        results["realization_date"] < TEST_START
    ]

    evaluation = results.loc[
        results["forecast_date"] >= TEST_START
    ]

    periods = {

        "Full Sample": results,

        "Earlier History": development,

        "Recent Evaluation": evaluation
    }

    summaries = []

    for name, subset in periods.items():

        if subset.empty:
            continue

        summary = evaluate_forecasts(
            subset
        )

        summary.insert(
            0,
            "Period",
            name
        )

        summaries.append(summary)

    return pd.concat(
        summaries,
        ignore_index=True
    )


# ====================================
# EXTREME VOLATILITY ANALYSIS
# ====================================

def evaluate_extreme_regimes(results):

    extreme = results.loc[
        results["vix"] > 0.30
    ]

    if extreme.empty:

        return pd.DataFrame()

    summary = evaluate_forecasts(
        extreme
    )

    return summary


# ====================================
# MAIN REPORT
# ====================================

def main():

    print(
        "\n====== ALTERNATIVE VOLATILITY MODELS ======"
    )

    data = load_market_data()

    data = prepare_har_features(
        data
    )

    print(
        f"Historical start: "
        f"{data.index.min().date()}"
    )

    print(
        f"Historical end: "
        f"{data.index.max().date()}"
    )

    print(f"Daily observations: {len(data)}")
    print(f"Training window: {TRAINING_WINDOW}")
    print(f"Forecast step: {FORECAST_STEP}")

    results = run_backtest(
        data
    )

    summary = evaluate_periods(
        results
    )

    extreme = evaluate_extreme_regimes(
        results
    )

    print("\n====== MODEL COMPARISON ======")

    print(
        summary.round(4)
        .to_string(index=False)
    )

    print("\n====== EXTREME VOLATILITY PERFORMANCE ======")

    print(
        extreme.round(4)
        .to_string(index=False)
    )

    results.to_csv(
        BASE_DIR / "alternative_volatility_forecasts.csv",
        index=False
    )

    summary.to_csv(
        BASE_DIR / "alternative_model_summary.csv",
        index=False
    )

    extreme.to_csv(
        BASE_DIR / "alternative_extreme_regimes.csv",
        index=False
    )

    print("\nStatus: RESEARCH ONLY")

    return results, summary, extreme


if __name__ == "__main__":

    main()
