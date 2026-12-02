
import time
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from alpaca.data.requests import (
    StockBarsRequest,
    OptionBarsRequest
)

from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment

from equity_derivatives.core.marketprice import client as stock_client
from equity_derivatives.core.options_data import client as option_client

from functools import lru_cache


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

TICKER = "SPY"
MODEL = "GJR-GARCH"
HORIZON = 21

DATA_START = pd.Timestamp("2024-02-01")

TARGET_DTE = 30
MIN_DTE = 25
MAX_DTE = 35

STRIKE_INCREMENT = 1

# Start with a small data availability test.
TEST_MODE = False
TEST_OBSERVATIONS = 25

REQUEST_DELAY = 0.5

BATCH_SIZE = 50
CHECKPOINT_INTERVAL = 25

OPTION_COLUMNS = [
    "open", "high", "low", "close", "volume"
]

CACHE_DIR = BASE_DIR / "historical_option_cache"

CACHE_DIR.mkdir(
    exist_ok=True
)

NYSE = mcal.get_calendar("NYSE")


# ====================================
# HISTORICAL FORECASTS
# ====================================

def load_forecasts():

    df = pd.read_csv(
        BASE_DIR /
        "alternative_volatility_forecasts.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        ).dt.normalize()

    df = df.loc[
        (df["model"] == MODEL)
        & (df["horizon"] == HORIZON)
        & (df["forecast_date"] >= DATA_START)
    ].copy()

    return df.sort_values(
        "forecast_date"
    ).reset_index(drop=True)


# ====================================
# UNADJUSTED STOCK PRICES
# ====================================

def download_stock_history(start, end):

    start = pd.Timestamp(start).tz_localize(
        "America/New_York"
    )

    end = (
        pd.Timestamp(end)
        + pd.Timedelta(days=1)
    ).tz_localize(
        "America/New_York"
    )

    request = StockBarsRequest(

        symbol_or_symbols=[TICKER],

        timeframe=TimeFrame.Day,

        start=start.to_pydatetime(),

        end=end.to_pydatetime(),

        adjustment=Adjustment.RAW,

        feed=DataFeed.SIP
    )

    data = stock_client.get_stock_bars(
        request
    ).df

    if data.empty:

        raise RuntimeError(
            "No historical SPY prices returned."
        )

    if isinstance(data.index, pd.MultiIndex):

        data = data.xs(
            TICKER,
            level="symbol"
        )

    data.index = (
        pd.DatetimeIndex(data.index)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )

    return data.sort_index()


# ====================================
# EXPIRATION SELECTION
# ====================================

@lru_cache(maxsize=2048)
def get_expiration_candidates(
    entry_date,
    minimum_exit_date
):

    entry_date = pd.Timestamp(entry_date)
    minimum_exit_date = pd.Timestamp(
        minimum_exit_date
    )

    schedule = NYSE.schedule(
        start_date=(
            entry_date
            + pd.Timedelta(days=MIN_DTE)
        ),
        end_date=(
            entry_date
            + pd.Timedelta(days=MAX_DTE)
        )
    )

    candidates = [
        pd.Timestamp(date).normalize()
        for date in schedule.index
        if pd.Timestamp(date) >= minimum_exit_date
    ]

    return sorted(
        candidates,
        key=lambda date: (
            date.weekday() != 4,
            abs(
                (date - entry_date).days
                - TARGET_DTE
            )
        )
    )

# ====================================
# ATM STRIKE SELECTION
# ====================================

def select_atm_strike(spot_price):

    return float(

        np.floor(
            spot_price / STRIKE_INCREMENT
            + 0.5
        )

        * STRIKE_INCREMENT
    )


# ====================================
# OCC OPTION SYMBOLS
# ====================================

def build_option_symbol(
    underlying,
    expiration,
    option_type,
    strike
):

    expiration = pd.Timestamp(
        expiration
    )

    expiry_code = expiration.strftime(
        "%y%m%d"
    )

    option_type = option_type.upper()

    if option_type not in ["C", "P"]:

        raise ValueError(
            "Option type must be C or P."
        )

    strike_code = (
        f"{int(round(strike * 1000)):08d}"
    )

    return (

        underlying

        + expiry_code

        + option_type

        + strike_code
    )


# ====================================
# HISTORICAL OPTION BARS
# ====================================

def download_option_bars(
    symbol,
    start,
    end
):

    start = pd.Timestamp(start).normalize()

    end = pd.Timestamp(end).normalize()

    cache_file = CACHE_DIR / (

        f"{symbol}_"

        f"{start:%Y%m%d}_"

        f"{end:%Y%m%d}.csv"
    )

    if cache_file.exists():

        data = pd.read_csv(
            cache_file,
            parse_dates=["date"]
        )

        return data.set_index("date")

    request = OptionBarsRequest(

        symbol_or_symbols=[symbol],

        timeframe=TimeFrame.Day,

        start=start.tz_localize(
            "America/New_York"
        ).to_pydatetime(),

        end=(
            end + pd.Timedelta(days=1)
        ).tz_localize(
            "America/New_York"
        ).to_pydatetime()
    )

    response = option_client.get_option_bars(
        request
    )

    data = response.df

    time.sleep(REQUEST_DELAY)

    if data.empty:

        return pd.DataFrame()

    if isinstance(data.index, pd.MultiIndex):

        data = data.xs(
            symbol,
            level="symbol"
        )

    data.index = (
        pd.DatetimeIndex(data.index)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )

    data.index.name = "date"

    data = data.sort_index()

    data = data.loc[
        ~data.index.duplicated()
    ]

    data.to_csv(cache_file)

    return data


def get_cache_path(symbol, start, end):

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    return CACHE_DIR / (
        f"{symbol}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    )


def build_download_plan(forecasts, stock_data):

    requests = set()

    for count, (_, forecast) in enumerate(
        forecasts.iterrows(),
        start=1
    ):

        if count % 100 == 0:
            print(
                f"Planning contracts: "
                f"{count}/{len(forecasts)}",
                flush=True
            )

        forecast_date = forecast["forecast_date"]
        exit_date = forecast["realization_date"]

        available = stock_data.index[
            stock_data.index > forecast_date
        ]

        if (
            len(available) == 0
            or forecast_date not in stock_data.index
            or exit_date not in stock_data.index
        ):
            continue

        entry_date = available[0]

        if entry_date >= exit_date:
            continue

        strike = select_atm_strike(
            stock_data.loc[forecast_date, "close"]
        )

        expirations = get_expiration_candidates(
            entry_date,
            exit_date
        )

        if not expirations:
            continue

        expiration = expirations[0]

        for leg in ["C", "P"]:

            symbol = build_option_symbol(
                TICKER,
                expiration,
                leg,
                strike
            )

            requests.add((
                symbol,
                entry_date,
                exit_date
            ))

    return sorted(
        requests,
        key=lambda x: (x[1], x[0])
    )


def prefetch_option_bars(forecasts, stock_data):

    plan = build_download_plan(
        forecasts,
        stock_data
    )

    pending = [

        (symbol, start, end)

        for symbol, start, end in plan

        if not get_cache_path(
            symbol, start, end
        ).exists()
    ]

    print("\n====== BATCH DOWNLOAD ======")

    print(f"Total cache entries: {len(plan)}")
    print(f"Already cached: {len(plan) - len(pending)}")
    print(f"Remaining: {len(pending)}")

    if not pending:
        return

    total_batches = int(
        np.ceil(len(pending) / BATCH_SIZE)
    )

    for offset in range(
        0, len(pending), BATCH_SIZE
    ):

        batch = pending[
            offset:offset + BATCH_SIZE
        ]

        symbols = sorted({
            item[0] for item in batch
        })

        start = min(
            item[1] for item in batch
        )

        end = max(
            item[2] for item in batch
        )

        request = OptionBarsRequest(

            symbol_or_symbols=symbols,

            timeframe=TimeFrame.Day,

            start=start.tz_localize(
                "America/New_York"
            ).to_pydatetime(),

            end=(
                end + pd.Timedelta(days=1)
            ).tz_localize(
                "America/New_York"
            ).to_pydatetime()
        )

        # Do not cache API errors as empty histories.

        response = option_client.get_option_bars(
            request
        )

        bars = response.df

        time.sleep(REQUEST_DELAY)

        available_symbols = (
            set(
                bars.index.get_level_values(
                    "symbol"
                )
            )
            if not bars.empty
            else set()
        )

        for symbol, window_start, window_end in batch:

            path = get_cache_path(
                symbol,
                window_start,
                window_end
            )

            if symbol not in available_symbols:

                data = pd.DataFrame(
                    columns=OPTION_COLUMNS
                )

                data.index.name = "date"

            else:

                data = bars.xs(
                    symbol,
                    level="symbol"
                ).copy()

                data.index = (
                    pd.DatetimeIndex(data.index)
                    .tz_convert("America/New_York")
                    .tz_localize(None)
                    .normalize()
                )

                data.index.name = "date"

                data = data.sort_index()

                data = data.loc[
                    ~data.index.duplicated()
                ]

                data = data.loc[
                    window_start:window_end
                ]

            # Atomic cache write protects against
            # interruption during file creation.

            temporary = path.with_suffix(".tmp")

            data.to_csv(temporary)

            temporary.replace(path)

        batch_number = offset // BATCH_SIZE + 1

        print(
            f"Batch {batch_number}/{total_batches} | "
            f"{len(symbols)} symbols | "
            f"{min(offset + len(batch), len(pending))}"
            f"/{len(pending)} cached"
        )

# ====================================
# HISTORICAL STRADDLE COLLECTION
# ====================================

def collect_straddle(
    forecast,
    stock_data
):

    forecast_date = forecast[
        "forecast_date"
    ]

    exit_date = forecast[
        "realization_date"
    ]

    # Forecasts use information available
    # after the forecast date's close.
    # Enter no earlier than the next session.

    available_dates = stock_data.index[
        stock_data.index > forecast_date
    ]

    if len(available_dates) == 0:

        return None, "No subsequent stock session"

    entry_date = available_dates[0]

    if entry_date >= exit_date:

        return None, "Invalid holding period"

    if exit_date not in stock_data.index:

        return None, "Missing stock exit date"

    if forecast_date not in stock_data.index:

        return None, "Missing forecast stock price"

    # Select strike using information known
    # before the entry session.

    reference_spot = float(

        stock_data.loc[
            forecast_date,
            "close"
        ]
    )

    strike = select_atm_strike(
        reference_spot
    )

    expirations = get_expiration_candidates(
        entry_date,
        exit_date
    )

    if not expirations:

        return None, "No suitable expiration"

    # Predetermined contract selection.
    # Do not choose expiration based on
    # subsequent trading performance.

    expiration = expirations[0]

    call_symbol = build_option_symbol(
        TICKER,
        expiration,
        "C",
        strike
    )

    put_symbol = build_option_symbol(
        TICKER,
        expiration,
        "P",
        strike
    )

    call = download_option_bars(
        call_symbol,
        entry_date,
        exit_date
    )

    put = download_option_bars(
        put_symbol,
        entry_date,
        exit_date
    )

    if call.empty or put.empty:

        return None, "Missing call or put history"

    expected_dates = stock_data.loc[
        entry_date:exit_date
    ].index

    call_missing = expected_dates.difference(
        call.index
    )

    put_missing = expected_dates.difference(
        put.index
    )

    # Reject incomplete histories rather
    # than inventing or forward-filling prices.

    if len(call_missing) or len(put_missing):

        print(
            f"WARNING: {forecast_date.date()} | "
            f"Missing call sessions: {len(call_missing)} | "
            f"Missing put sessions: {len(put_missing)}"
        )

    stock = stock_data.loc[
        expected_dates,
        ["open", "close"]
    ].rename(columns={

        "open": "stock_open",

        "close": "stock_close"
    })

    option_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    call = (
        call.reindex(expected_dates)
        [option_columns]
        .add_prefix("call_")
    )

    put = (
        put.reindex(expected_dates)
        [option_columns]
        .add_prefix("put_")
    )

    result = stock.join(
        call
    ).join(put)

    result["call_available"] = (
        result["call_close"].notna()
        & (result["call_close"] > 0)
    )

    result["put_available"] = (
        result["put_close"].notna()
        & (result["put_close"] > 0)
    )

    result["complete_quote"] = (
        result["call_available"]
        & result["put_available"]
    )

    result["entry_available"] = (
        result["call_open"].notna()
        & result["put_open"].notna()
        & (result["call_open"] > 0)
        & (result["put_open"] > 0)
    )

    result["history_coverage"] = (
        result["complete_quote"].mean()
    )

    result["missing_call_sessions"] = len(
        call_missing
    )

    result["missing_put_sessions"] = len(
        put_missing
    )

    result["straddle_open"] = (

        result["call_open"]

        + result["put_open"]
    )

    result["straddle_close"] = (

        result["call_close"]

        + result["put_close"]
    )

    result["forecast_date"] = forecast_date

    result["entry_date"] = entry_date

    result["exit_date"] = exit_date

    result["expiration"] = expiration

    result["strike"] = strike

    result["reference_spot"] = reference_spot

    result["call_symbol"] = call_symbol

    result["put_symbol"] = put_symbol

    result["forecast_volatility"] = forecast[
        "forecast_volatility"
    ]

    result["forecast_variance"] = forecast[
        "forecast_variance"
    ]

    result["remaining_dte"] = (

        expiration - result.index

    ).days

    result["trade_id"] = (

        f"{forecast_date:%Y%m%d}_"

        f"{strike:.2f}_"

        f"{expiration:%Y%m%d}"
    )

    result.index.name = "date"

    return result.reset_index(), None


# ====================================
# MAIN REPORT
# ====================================

def main():

    forecasts = load_forecasts()

    if forecasts.empty:

        raise RuntimeError(
            "No eligible historical forecasts."
        )

    if TEST_MODE:

        indices = np.linspace(

            0,

            len(forecasts) - 1,

            TEST_OBSERVATIONS,

            dtype=int
        )

        forecasts = forecasts.iloc[
            np.unique(indices)
        ]

    stock_data = download_stock_history(

        forecasts["forecast_date"].min(),

        forecasts["realization_date"].max()
    )

    prefetch_option_bars(
        forecasts,
        stock_data
    )

    successful = []
    failures = []

    print(
        "\n====== HISTORICAL OPTIONS DATA ======"
    )

    print(f"Model: {MODEL}")

    print(
        f"Attempted forecast dates: "
        f"{len(forecasts)}"
    )

    for count, (_, forecast) in enumerate(

        forecasts.iterrows(),

        start=1
    ):

        try:

            result, error = collect_straddle(
                forecast,
                stock_data
            )

            if result is None:

                failures.append({

                    "forecast_date":
                        forecast["forecast_date"],

                    "error": error
                })

                print(

                    f"[{count}/{len(forecasts)}] "

                    f"FAILED: "

                    f"{forecast['forecast_date'].date()} "

                    f"- {error}"
                )

                continue

            successful.append(result)

            if len(successful) % CHECKPOINT_INTERVAL == 0:

                checkpoint = pd.concat(
                    successful,
                    ignore_index=True
                )

                checkpoint.to_csv(
                    BASE_DIR /
                    "historical_option_checkpoint.csv",
                    index=False
                )

                print(
                    f"Checkpoint saved: "
                    f"{len(successful)} histories"
                )

            first = result.iloc[0]
            last = result.iloc[-1]

            first = result.iloc[0]

            last = result.iloc[-1]

            print(

                f"[{count}/{len(forecasts)}] "

                f"{first['entry_date'].date()} | "

                f"Strike: ${first['strike']:.2f} | "

                f"Expiry: "
                f"{first['expiration'].date()} | "

                f"Entry straddle: "
                f"${first['straddle_open']:.2f} | "

                f"Exit straddle: "
                f"${last['straddle_close']:.2f} | "

                f"Sessions: {len(result)}"
            )


        except Exception as error:

            failures.append({

                "forecast_date":
                    forecast["forecast_date"],

                "error": str(error)
            })

            print(f"ERROR: {error}")

    failure_df = pd.DataFrame(

        failures,

        columns=[
            "forecast_date",
            "error"
        ]
    )

    failure_df.to_csv(

        BASE_DIR /
        "historical_option_failures.csv",

        index=False
    )

    print("\n====== DATA COLLECTION SUMMARY ======")

    print(f"Successful histories: {len(successful)}")

    print(f"Failed histories: {len(failures)}")

    print(

        f"Success rate: "

        f"{len(successful) / len(forecasts):.2%}"
    )

    if not successful:

        print("No option histories collected.")

        return

    data = pd.concat(
        successful,
        ignore_index=True
    )

    data.to_csv(

        BASE_DIR /
        "historical_option_prices.csv",

        index=False
    )

    print(f"Total daily option observations: {len(data)}")

    print("\n====== SAMPLE OPTION DATA ======")

    print(

        data[[
            "date",
            "stock_close",
            "strike",
            "call_close",
            "put_close",
            "straddle_close",
            "remaining_dte"
        ]]

        .head(10)

        .to_string(index=False)
    )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
