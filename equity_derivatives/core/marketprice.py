import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment, DataFeed

import pandas_market_calendars as mcal
import pandas as pd

load_dotenv()

client = StockHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY")
)


def download_data(ticker, years=5):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * years)

    request = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX
    )

    data = client.get_stock_bars(request).df

    return data.xs(ticker, level="symbol").sort_index()

def get_latest_price(ticker):
    request = StockLatestTradeRequest(
        symbol_or_symbols=ticker,
        feed=DataFeed.IEX
    )

    trade = client.get_stock_latest_trade(request)[ticker]

    return trade.price

def download_data(ticker, years=15):

    today = (
        pd.Timestamp.now(tz="America/New_York")
        .normalize()
    )

    # Exclude today's potentially incomplete bar.
    end = today.tz_convert("UTC")

    requested_start = (
        today - pd.DateOffset(years=years)
    ).tz_convert("UTC")

    earliest_available = pd.Timestamp(
        "2016-01-01",
        tz="America/New_York"
    ).tz_convert("UTC")

    start = max(
        requested_start,
        earliest_available
    )

    request = StockBarsRequest(
        symbol_or_symbols=[ticker],
        timeframe=TimeFrame.Day,
        start=start.to_pydatetime(),
        end=end.to_pydatetime(),
        adjustment=Adjustment.ALL,
        feed=DataFeed.SIP
    )

    data = client.get_stock_bars(
        request
    ).df

    if data.empty:
        raise RuntimeError(
            "No historical data returned."
        )

    if isinstance(data.index, pd.MultiIndex):

        data = data.xs(
            ticker,
            level="symbol"
        )

    data = data.sort_index()

    dates = (
        pd.DatetimeIndex(data.index)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )

    if dates.duplicated().any():

        raise ValueError(
            "Duplicate daily trading sessions."
        )

    # Validate historical session coverage.

    nyse = mcal.get_calendar("NYSE")

    schedule = nyse.schedule(
        start_date=start.tz_convert(
            "America/New_York"
        ).date(),
        end_date=(
            today - pd.Timedelta(days=1)
        ).date()
    )

    expected_dates = pd.DatetimeIndex(
        schedule.index
    ).normalize()

    missing = expected_dates.difference(dates)

    if len(missing) > 0:

        raise ValueError(
            f"Historical data missing "
            f"{len(missing)} trading sessions. "
            f"First missing dates: "
            f"{missing[:5].tolist()}"
        )

    return data