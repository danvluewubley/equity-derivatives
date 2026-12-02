import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from equity_derivatives.research.volatility import garch_forecast_volatility

calendar = mcal.get_calendar("NYSE")


def trading_days_to_expiration(last_completed_date, expiration):
    schedule = calendar.schedule(
        start_date=pd.Timestamp(last_completed_date)
        + pd.Timedelta(days=1),
        end_date=expiration
    )

    return len(schedule)

def attach_volatility_forecast(options, returns):
    options = options.copy()

    returns = returns.dropna().sort_index()

    last_completed_date = returns.index[-1].date()

    forecasts = {}
    trading_days = {}

    for expiration in options["expiration_date"].unique():

        horizon = trading_days_to_expiration(
            last_completed_date, expiration
        )

        trading_days[expiration] = horizon

        if horizon <= 0:
            forecasts[expiration] = np.nan
            continue

        forecasts[expiration] = garch_forecast_volatility(
            returns,
            horizon=horizon
        )

    options["trading_days"] = options["expiration_date"].map(
        trading_days
    )

    options["forecast_vol"] = options["expiration_date"].map(
        forecasts
    )

    return options

def calculate_volatility_spreads(options):
    options = options.copy()

    options["mid_vol_spread"] = (
        options["forecast_vol"] - options["mid_iv"]
    )

    options["long_vol_spread"] = (
        options["forecast_vol"] - options["ask_iv"]
    )

    options["short_vol_spread"] = (
        options["bid_iv"] - options["forecast_vol"]
    )

    options["long_var_spread"] = (
        options["forecast_vol"] ** 2 - options["ask_iv"] ** 2
    )

    options["short_var_spread"] = (
        options["bid_iv"] ** 2 - options["forecast_vol"] ** 2
    )

    return options

def generate_signals(
    options,
    min_vol_edge=0.05,
    min_moneyness=0.99,
    max_moneyness=1.01,
    max_relative_spread=0.03
):
    options = options.copy()

    eligible = (
        (options["moneyness"] >= min_moneyness) &
        (options["moneyness"] <= max_moneyness) &
        (options["relative_spread"] <= max_relative_spread) &
        (options["mid_price"] >= 0.50) &
        (options["DTE"].between(25, 35)) &
        np.isfinite(options["bid_iv"]) &
        np.isfinite(options["ask_iv"]) &
        np.isfinite(options["forecast_vol"])
    )

    long_condition = (
        eligible &
        (options["long_vol_spread"] >= min_vol_edge)
    )

    short_condition = (
        eligible &
        (options["short_vol_spread"] >= min_vol_edge)
    )

    options["signal"] = np.select(
        [long_condition, short_condition],
        ["LONG_VOL", "SHORT_VOL"],
        default="NO_TRADE"
    )

    return options