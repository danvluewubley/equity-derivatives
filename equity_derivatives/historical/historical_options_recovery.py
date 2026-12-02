
import time
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from alpaca.data.requests import OptionBarsRequest
from alpaca.data.timeframe import TimeFrame

from equity_derivatives.core.options_data import client as option_client


BASE_DIR = DATA_DIR

MAX_PRICE_AGE_MINUTES = 5
REQUEST_DELAY = 0.5


# ====================================
# LOAD DATA
# ====================================

def load_data():

    df = pd.read_csv(
        BASE_DIR / "historical_option_prices.csv"
    )

    for column in [
        "date",
        "entry_date",
        "exit_date",
        "expiration"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        )

    for leg in ["call", "put"]:

        df[f"{leg}_price_source"] = np.where(
            df[f"{leg}_close"].notna(),
            "Daily Bar",
            "Missing"
        )

    return df


# ====================================
# EXPIRATION SETTLEMENT
# ====================================

def apply_expiration_settlement(df):

    df = df.copy()

    expiration = (
        df["date"] == df["expiration"]
    )

    call_intrinsic = (
        df["stock_close"] - df["strike"]
    ).clip(lower=0)

    put_intrinsic = (
        df["strike"] - df["stock_close"]
    ).clip(lower=0)

    # Use consistent settlement values
    # for both legs at expiration.

    df.loc[
        expiration, "call_close"
    ] = call_intrinsic[expiration]

    df.loc[
        expiration, "put_close"
    ] = put_intrinsic[expiration]

    for leg in ["call", "put"]:

        df.loc[
            expiration,
            f"{leg}_price_source"
        ] = "Expiration Settlement"

    return df


# ====================================
# HISTORICAL MINUTE PRICE RECOVERY
# ====================================

def recover_close_price(
    symbol,
    market_close
):

    start = (
        market_close
        - pd.Timedelta(
            minutes=MAX_PRICE_AGE_MINUTES
        )
    )

    request = OptionBarsRequest(

        symbol_or_symbols=[symbol],

        timeframe=TimeFrame.Minute,

        start=start.to_pydatetime(),

        end=market_close.to_pydatetime()
    )

    bars = option_client.get_option_bars(
        request
    ).df

    time.sleep(REQUEST_DELAY)

    if bars.empty:

        return np.nan, np.nan

    if isinstance(bars.index, pd.MultiIndex):

        bars = bars.xs(
            symbol,
            level="symbol"
        )

    bars = bars.sort_index()

    bars.index = pd.to_datetime(
        bars.index,
        utc=True
    )

    # Minute bar timestamps represent
    # the beginning of each interval.

    bar_end = (
        bars.index
        + pd.Timedelta(minutes=1)
    )

    bars = bars.loc[
        bar_end <= market_close
    ]

    bars = bars.loc[
        (bars["close"] > 0)
        & (bars["volume"] > 0)
    ]

    if bars.empty:

        return np.nan, np.nan

    last = bars.iloc[-1]

    timestamp = bars.index[-1]

    price_age = (
        market_close - timestamp
    ).total_seconds() / 60

    if price_age > MAX_PRICE_AGE_MINUTES:

        return np.nan, np.nan

    return float(
        last["close"]
    ), price_age


# ====================================
# RECOVER MISSING MARKS
# ====================================

def recover_missing_prices(df):

    df = df.copy()

    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=df["date"].min(),
        end_date=df["date"].max()
    )

    market_closes = schedule[
        "market_close"
    ].to_dict()

    failures = []

    for leg in ["call", "put"]:

        df[f"{leg}_recovered_age"] = np.nan

        missing = df.index[
            df[f"{leg}_close"].isna()
        ]

        print(
            f"\nMissing {leg} prices: "
            f"{len(missing)}"
        )

        for index in missing:

            row = df.loc[index]

            symbol = row[f"{leg}_symbol"]

            date = row["date"]

            market_close = market_closes.get(
                date
            )

            if market_close is None:

                continue

            try:

                price, age = recover_close_price(
                    symbol,
                    market_close
                )

                if np.isfinite(price):

                    df.loc[
                        index,
                        f"{leg}_close"
                    ] = price

                    df.loc[
                        index,
                        f"{leg}_price_source"
                    ] = "Minute Bar"

                    df.loc[
                        index,
                        f"{leg}_recovered_age"
                    ] = age

                    print(
                        f"RECOVERED: "
                        f"{date.date()} | "
                        f"{symbol} | "
                        f"${price:.2f}"
                    )

                else:

                    print(
                        f"UNAVAILABLE: "
                        f"{date.date()} | "
                        f"{symbol}"
                    )

            except Exception as error:

                failures.append({

                    "date": date,

                    "symbol": symbol,

                    "error": str(error)
                })

    pd.DataFrame(
        failures,
        columns=["date", "symbol", "error"]
    ).to_csv(
        BASE_DIR /
        "historical_recovery_failures.csv",
        index=False
    )

    return df


# ====================================
# UPDATE COVERAGE
# ====================================

def update_quality_flags(df):

    df = df.copy()

    df["call_available"] = (
        df["call_close"].notna()
        & (df["call_close"] >= 0)
    )

    df["put_available"] = (
        df["put_close"].notna()
        & (df["put_close"] >= 0)
    )

    df["complete_quote"] = (
        df["call_available"]
        & df["put_available"]
    )

    df["straddle_close"] = (
        df["call_close"]
        + df["put_close"]
    )

    df["history_coverage"] = (
        df.groupby("trade_id")
        ["complete_quote"]
        .transform("mean")
    )

    return df


# ====================================
# MAIN REPORT
# ====================================

def main():

    original = load_data()

    original_coverage = (
        original["complete_quote"].mean()
    )

    df = apply_expiration_settlement(
        original
    )

    # df = recover_missing_prices(df)

    df = update_quality_flags(df)

    print(
        "\n====== HISTORICAL PRICE RECOVERY ======"
    )

    print(
        f"Original coverage: "
        f"{original_coverage:.2%}"
    )

    print(
        f"Updated coverage: "
        f"{df['complete_quote'].mean():.2%}"
    )

    exits = df.loc[
        df["date"] == df["exit_date"]
    ]

    print(
        f"Available exits: "
        f"{exits['complete_quote'].mean():.2%}"
    )

    for leg in ["call", "put"]:

        print(
            f"\n====== {leg.upper()} PRICE SOURCES ======"
        )

        print(
            df[f"{leg}_price_source"]
            .value_counts()
            .to_string()
        )

    missing = df.loc[
        ~df["complete_quote"]
    ]

    print(
        "\n====== REMAINING MISSING PRICES ======"
    )

    print(
        missing[[
            "date",
            "trade_id",
            "stock_close",
            "strike",
            "call_close",
            "put_close",
            "remaining_dte"
        ]].to_string(index=False)
    )

    df.to_csv(
        BASE_DIR /
        "historical_option_prices_recovered.csv",
        index=False
    )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
