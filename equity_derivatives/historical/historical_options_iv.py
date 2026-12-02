
import numpy as np
import pandas as pd

from scipy.stats import norm
from scipy.optimize import brentq
from pathlib import Path
from equity_derivatives.paths import DATA_DIR


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.012

MIN_VOL_EDGE = 0.05

CONTRACT_MULTIPLIER = 100

MIN_IV = 0.0001
MAX_IV = 5.0

PRICE_TOLERANCE = 0.01


# ====================================
# BLACK-SCHOLES PRICING
# ====================================

def black_scholes(
    S, K, T, r, sigma, q, option_type
):

    if T <= 0:

        if option_type == "call":
            return max(S - K, 0)

        return max(K - S, 0)

    d1 = (
        np.log(S / K)
        + (r - q + sigma ** 2 / 2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":

        return (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    return (
        K * np.exp(-r * T) * norm.cdf(-d2)
        - S * np.exp(-q * T) * norm.cdf(-d1)
    )


# ====================================
# INDIVIDUAL IMPLIED VOLATILITY
# ====================================

def calculate_iv(
    price, S, K, T, option_type
):

    if (
        not np.isfinite(price)
        or price <= 0
        or T <= 0
        or S <= 0
        or K <= 0
    ):

        return np.nan

    def objective(sigma):

        return (
            black_scholes(
                S, K, T,
                RISK_FREE_RATE,
                sigma,
                DIVIDEND_YIELD,
                option_type
            )
            - price
        )

    lower = objective(MIN_IV)
    upper = objective(MAX_IV)

    if lower > PRICE_TOLERANCE or upper < 0:

        return np.nan

    if lower >= 0:

        return np.nan

    try:

        return brentq(
            objective,
            MIN_IV,
            MAX_IV
        )

    except ValueError:

        return np.nan


# ====================================
# STRADDLE IMPLIED VOLATILITY
# ====================================

def calculate_straddle_iv(
    call_price,
    put_price,
    S, K, T
):

    if (
        not np.isfinite(call_price)
        or not np.isfinite(put_price)
        or call_price <= 0
        or put_price <= 0
        or T <= 0
        or S <= 0
        or K <= 0
    ):

        return np.nan

    premium = call_price + put_price

    def objective(sigma):

        call = black_scholes(
            S, K, T,
            RISK_FREE_RATE,
            sigma,
            DIVIDEND_YIELD,
            "call"
        )

        put = black_scholes(
            S, K, T,
            RISK_FREE_RATE,
            sigma,
            DIVIDEND_YIELD,
            "put"
        )

        return call + put - premium

    try:

        return brentq(
            objective,
            MIN_IV,
            MAX_IV
        )

    except ValueError:

        return np.nan


# ====================================
# BLACK-SCHOLES GREEKS
# ====================================

def calculate_greeks(
    S, K, T, sigma, option_type
):

    if (
        not np.isfinite(sigma)
        or sigma <= 0
        or T <= 0
    ):

        return {
            "delta": np.nan,
            "gamma": np.nan,
            "vega": np.nan,
            "theta": np.nan
        }

    r = RISK_FREE_RATE
    q = DIVIDEND_YIELD

    d1 = (
        np.log(S / K)
        + (r - q + sigma ** 2 / 2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    discount = np.exp(-q * T)

    gamma = (
        discount * norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )

    # Vega per one volatility point.

    vega = (
        S * discount
        * norm.pdf(d1)
        * np.sqrt(T)
        / 100
    )

    common_theta = (
        -S * discount
        * norm.pdf(d1)
        * sigma
        / (2 * np.sqrt(T))
    )

    if option_type == "call":

        delta = (
            discount * norm.cdf(d1)
        )

        theta = (
            common_theta
            - r * K * np.exp(-r * T)
            * norm.cdf(d2)
            + q * S * discount
            * norm.cdf(d1)
        )

    else:

        delta = (
            discount * (norm.cdf(d1) - 1)
        )

        theta = (
            common_theta
            + r * K * np.exp(-r * T)
            * norm.cdf(-d2)
            - q * S * discount
            * norm.cdf(-d1)
        )

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta / 365
    }


# ====================================
# HISTORICAL OPTION ANALYSIS
# ====================================

def analyze_options(df):

    rows = []

    for _, row in df.iterrows():

        S = float(row["stock_close"])
        K = float(row["strike"])

        T = row["remaining_dte"] / 365

        call_price = row["call_close"]
        put_price = row["put_close"]

        call_iv = calculate_iv(
            call_price,
            S, K, T,
            "call"
        )

        put_iv = calculate_iv(
            put_price,
            S, K, T,
            "put"
        )

        straddle_iv = calculate_straddle_iv(
            call_price,
            put_price,
            S, K, T
        )

        call_hedge_iv = call_iv
        put_hedge_iv = put_iv

        hedge_iv_source = "Observed Both"

        if not np.isfinite(call_iv) and np.isfinite(put_iv):

            call_hedge_iv = put_iv

            hedge_iv_source = "Put IV Proxy"

        elif not np.isfinite(put_iv) and np.isfinite(call_iv):

            put_hedge_iv = call_iv

            hedge_iv_source = "Call IV Proxy"

        elif not np.isfinite(call_iv) and not np.isfinite(put_iv):

            hedge_iv_source = "Unavailable"

        call_greeks = calculate_greeks(
            S, K, T,
            call_hedge_iv,
            "call"
        )

        put_greeks = calculate_greeks(
            S, K, T,
            put_hedge_iv,
            "put"
        )

        record = row.to_dict()

        record.update({

            "T": T,

            "call_iv": call_iv,

            "put_iv": put_iv,

            "straddle_iv": straddle_iv,

            "iv_difference":
                call_iv - put_iv,

            "valid_iv":
                np.isfinite(call_iv)
                and np.isfinite(put_iv)
                and np.isfinite(straddle_iv),

            "straddle_iv_edge":
                straddle_iv
                - row["forecast_volatility"],

            "call_hedge_iv": call_hedge_iv,

            "put_hedge_iv": put_hedge_iv,

            "hedge_iv_source": hedge_iv_source,

            "valid_hedge": (
                np.isfinite(call_greeks["delta"])
                and np.isfinite(put_greeks["delta"])
            ),
        })

        for greek in [
            "delta",
            "gamma",
            "vega",
            "theta"
        ]:

            record[f"call_{greek}"] = (
                call_greeks[greek]
            )

            record[f"put_{greek}"] = (
                put_greeks[greek]
            )

            # Negative sign because this
            # represents a short straddle.

            record[f"short_{greek}"] = (
                -CONTRACT_MULTIPLIER
                * (
                    call_greeks[greek]
                    + put_greeks[greek]
                )
            )

        # Hedge shares offset short option delta.

        record["target_hedge_shares"] = (
            -record["short_delta"]
        )

        rows.append(record)

    return pd.DataFrame(rows)


# ====================================
# ENTRY SIGNAL DIAGNOSTICS
# ====================================

def analyze_entries(df):

    entries = df.loc[
        df["date"] == df["entry_date"]
    ].copy()

    entries["short_signal"] = (
        entries["valid_iv"]
        & (
            entries["straddle_iv_edge"]
            >= MIN_VOL_EDGE
        )
    )

    entries["long_signal"] = (
        entries["valid_iv"]
        & (
            entries["straddle_iv_edge"]
            <= -MIN_VOL_EDGE
        )
    )

    return entries


# ====================================
# MAIN REPORT
# ====================================

def main():

    df = pd.read_csv(
        BASE_DIR /
        "historical_option_prices_recovered.csv"
    )

    for column in [
        "date",
        "forecast_date",
        "entry_date",
        "exit_date",
        "expiration"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        )

    analyzed = analyze_options(df)

    entries = analyze_entries(analyzed)

    non_expired = analyzed.loc[
        analyzed["remaining_dte"] > 0
    ]

    print("\n====== HISTORICAL IV ANALYSIS ======")

    print(f"Observations: {len(analyzed)}")

    print(
        f"Non-expiration IV coverage: "
        f"{non_expired['valid_iv'].mean():.2%}"
    )

    print(
        f"Average straddle IV: "
        f"{non_expired['straddle_iv'].mean():.2%}"
    )

    print(
        f"Average absolute call-put IV difference: "
        f"{non_expired['iv_difference'].abs().mean():.2%}"
    )

    print("\n====== HISTORICAL ENTRY SIGNALS ======")

    display = entries[[

        "entry_date",
        "stock_close",
        "strike",
        "forecast_volatility",
        "call_iv",
        "put_iv",
        "straddle_iv",
        "straddle_iv_edge",
        "short_signal",
        "long_signal"

    ]].copy()

    for column in [
        "forecast_volatility",
        "call_iv",
        "put_iv",
        "straddle_iv",
        "straddle_iv_edge"
    ]:

        display[column] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\n====== SIGNAL SUMMARY ======")

    print(
        f"Valid entries: "
        f"{entries['valid_iv'].sum()}"
        f"/{len(entries)}"
    )

    print(
        f"Short signals: "
        f"{entries['short_signal'].sum()}"
    )

    print(
        f"Long signals: "
        f"{entries['long_signal'].sum()}"
    )

    print("\n====== SHORT STRADDLE GREEKS ======")

    print(
        entries[[
            "entry_date",
            "short_delta",
            "short_gamma",
            "short_vega",
            "short_theta",
            "target_hedge_shares"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    analyzed.to_csv(
        BASE_DIR /
        "historical_options_analyzed.csv",
        index=False
    )

    entries.to_csv(
        BASE_DIR /
        "historical_options_entry_signals.csv",
        index=False
    )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
