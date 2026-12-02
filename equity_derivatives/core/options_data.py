import os
import pandas as pd
import numpy as np

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from alpaca.data.historical import OptionHistoricalDataClient
from alpaca.data.requests import OptionChainRequest
from alpaca.data.enums import OptionsFeed

from equity_derivatives.core.implied_vol import implied_volatility

load_dotenv()

client = OptionHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY")
)

def download_options_chain(ticker, min_dte=25, max_dte=35):

    today = datetime.now(ZoneInfo("America/New_York")).date()

    request = OptionChainRequest(
        underlying_symbol=ticker,
        expiration_date_gte=today + timedelta(days=min_dte),
        expiration_date_lte=today + timedelta(days=max_dte),
        feed=OptionsFeed.INDICATIVE
    )

    return client.get_option_chain(request)

def parse_options_symbol(symbol):
    expiration = datetime.strptime(
        symbol[-15:-9], "%y%m%d"
    ).date()

    option_type = "call" if symbol[-9] == "C" else "put"

    strike = int(symbol[-8:]) / 1000

    return expiration, option_type, strike

def options_chain_to_dataframe(chain):

    options_data = []

    for symbol, snapshot in chain.items():

        expiration, option_type, strike = parse_options_symbol(symbol)

        quote = snapshot.latest_quote
        trade = snapshot.latest_trade
        greeks = snapshot.greeks

        if quote is None:
            continue

        bid = quote.bid_price
        ask = quote.ask_price

        if not np.isfinite(bid) or not np.isfinite(ask):
            continue

        if bid <= 0 or ask < bid:
            continue

        option_data = {
            "symbol": symbol,
            "underlying_symbol": symbol[:-15],
            "expiration_date": expiration,
            "strike_price": strike,
            "option_type": option_type,
            "last_price": trade.price if trade else np.nan,
            "bid_price": bid,
            "ask_price": ask,
            "mid_price": (bid + ask) / 2,
            "spread": ask - bid,
            "implied_volatility": snapshot.implied_volatility,
            "quote_timestamp": quote.timestamp,
            "delta": greeks.delta if greeks else np.nan,
            "gamma": greeks.gamma if greeks else np.nan,
            "vega": greeks.vega if greeks else np.nan,
            "theta": greeks.theta if greeks else np.nan,
            "rho": greeks.rho if greeks else np.nan
        }

        options_data.append(option_data)

    return pd.DataFrame(options_data)

def filter_options_chain(
    options,
    spot_price,
    min_moneyness=0.95,
    max_moneyness=1.05,
    max_relative_spread=0.05,
    min_premium=0.50
):
    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be finite and positive.")

    options = options.copy()

    options["moneyness"] = options["strike_price"] / spot_price

    options["relative_spread"] = (
        options["spread"] / options["mid_price"]
    )

    filtered_options = options[
        (options["moneyness"] >= min_moneyness) &
        (options["moneyness"] <= max_moneyness) &
        (options["relative_spread"] <= max_relative_spread) &
        (options["mid_price"] >= min_premium)
    ]

    return filtered_options.copy().reset_index(drop=True)

def calculate_chain_iv(options, spot_price, r, q):

    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be finite and positive.")

    options = options.copy()

    today = datetime.now(ZoneInfo("America/New_York")).date()

    options["DTE"] = options["expiration_date"].apply(
        lambda expiration: (expiration - today).days
    )

    options["T"] = options["DTE"] / 365

    def calculate_iv(row, price_column):
        try:
            return implied_volatility(
                option_type=row["option_type"],
                market_price=row[price_column],
                S=spot_price,
                K=row["strike_price"],
                T=row["T"],
                r=r,
                q=q
            )

        except ValueError:
            return np.nan

    for price_column, iv_column in [
        ("bid_price", "bid_iv"),
        ("mid_price", "mid_iv"),
        ("ask_price", "ask_iv")
    ]:
        options[iv_column] = options.apply(
            lambda row: calculate_iv(row, price_column),
            axis=1
        )

    return options