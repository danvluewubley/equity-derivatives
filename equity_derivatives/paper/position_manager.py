
import numpy as np
import pandas as pd

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from alpaca.data.requests import OptionSnapshotRequest
from alpaca.data.enums import OptionsFeed

from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

from equity_derivatives.paper.paper_trading import get_paper_client

from equity_derivatives.core.marketprice import get_latest_price

from equity_derivatives.core.options_data import (
    client as options_client,
    parse_options_symbol
)

from equity_derivatives.core.implied_vol import implied_volatility

from equity_derivatives.core.portfolio import (
    calculate_portfolio_greeks,
    calculate_hedge_rebalance
)


def retrieve_paper_positions(client):

    positions = client.get_all_positions()

    records = []

    for position in positions:

        qty = abs(float(position.qty))

        side = getattr(
            position.side, "value", position.side
        )

        signed_qty = -qty if side == "short" else qty

        records.append({
            "symbol": position.symbol,
            "quantity": signed_qty,
            "entry_price": float(position.avg_entry_price),
            "market_value": float(position.market_value),
            "unrealized_pnl": float(position.unrealized_pl)
        })

    return pd.DataFrame(
        records,
        columns=[
            "symbol",
            "quantity",
            "entry_price",
            "market_value",
            "unrealized_pnl"
        ]
    )


def split_positions(positions):

    stock = positions[
        positions["symbol"] == "SPY"
    ].copy()

    options = positions[
        positions["symbol"].str.fullmatch(
            r"SPY\d{6}[CP]\d{8}"
        )
    ].copy()

    if len(stock) + len(options) != len(positions):
        raise RuntimeError(
            "Unexpected positions in dedicated paper account."
        )

    current_hedge = stock["quantity"].sum()

    return options, current_hedge


def validate_straddle(options):

    if len(options) != 2:
        raise ValueError(
            "Expected exactly two filled option legs."
        )

    contracts = [
        parse_options_symbol(symbol)
        for symbol in options["symbol"]
    ]

    expirations = {c[0] for c in contracts}
    option_types = {c[1] for c in contracts}
    strikes = {c[2] for c in contracts}

    if option_types != {"call", "put"}:
        raise ValueError("Invalid straddle legs.")

    if len(expirations) != 1 or len(strikes) != 1:
        raise ValueError("Straddle contracts do not match.")

    if not options["quantity"].eq(1).all():
        raise ValueError(
            "Expected one long contract per leg."
        )

    return True


def refresh_option_positions(
    positions,
    spot_price,
    r=0.04,
    q=0.012,
    max_quote_age=60
):

    symbols = positions["symbol"].tolist()

    request = OptionSnapshotRequest(
        symbol_or_symbols=symbols,
        feed=OptionsFeed.INDICATIVE
    )

    snapshots = options_client.get_option_snapshot(
        request
    )

    today = datetime.now(
        ZoneInfo("America/New_York")
    ).date()

    now = datetime.now(timezone.utc)

    records = []

    for _, row in positions.iterrows():

        symbol = row["symbol"]

        snapshot = snapshots.get(symbol)

        if snapshot is None:
            raise RuntimeError(
                f"Missing snapshot: {symbol}"
            )

        quote = snapshot.latest_quote

        if quote is None:
            raise RuntimeError(
                f"Missing quote: {symbol}"
            )

        quote_age = (
            now - quote.timestamp
        ).total_seconds()

        if not 0 <= quote_age <= max_quote_age:
            raise RuntimeError(
                f"Stale quote: {symbol}"
            )

        bid = float(quote.bid_price)
        ask = float(quote.ask_price)

        if not np.isfinite([bid, ask]).all():
            raise ValueError("Nonfinite option quote.")

        if bid <= 0 or ask < bid:
            raise ValueError(
                f"Invalid quote: {symbol}"
            )

        mid_price = (bid + ask) / 2

        expiration, option_type, strike = (
            parse_options_symbol(symbol)
        )

        dte = (expiration - today).days

        if dte <= 0:
            raise ValueError(
                "Option expired or expires today."
            )

        T = dte / 365

        mid_iv = implied_volatility(
            option_type=option_type,
            market_price=mid_price,
            S=spot_price,
            K=strike,
            T=T,
            r=r,
            q=q
        )

        if not np.isfinite(mid_iv) or mid_iv <= 0:
            raise ValueError(
                f"Invalid implied volatility: {symbol}"
            )

        records.append({
            "symbol": symbol,
            "option_type": option_type,
            "strike_price": strike,
            "expiration_date": expiration,
            "quantity": row["quantity"],
            "entry_price": row["entry_price"],
            "bid_price": bid,
            "ask_price": ask,
            "mid_price": mid_price,
            "mid_iv": mid_iv,
            "DTE": dte,
            "T": T,
            "quote_age": quote_age
        })

    return pd.DataFrame(records)


def monitor_paper_position(
    r=0.04,
    q=0.012,
    delta_threshold=5
):

    client = get_paper_client()

    print("\n====== PAPER POSITION MONITOR ======")

    positions = retrieve_paper_positions(client)

    if positions.empty:

        print("No open positions.")
        return None

    print(
        positions.round(4).to_string(index=False)
    )

    # Block recommendations while orders are pending

    open_orders = client.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            nested=True
        )
    )

    if open_orders:

        print("\nPending orders detected.")
        print("Wait for orders to resolve.")

        return None

    if not client.get_clock().is_open:

        print("Market closed. Monitoring paused.")

        return None

    options, current_hedge = split_positions(
        positions
    )

    validate_straddle(options)

    spot_price = get_latest_price("SPY")

    refreshed = refresh_option_positions(
        positions=options,
        spot_price=spot_price,
        r=r,
        q=q
    )

    print("\n====== CURRENT OPTIONS ======")

    print(
        refreshed[[
            "symbol",
            "quantity",
            "entry_price",
            "mid_price",
            "mid_iv",
            "DTE"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # Calculate current risk exposures

    greeks = calculate_portfolio_greeks(
        positions=refreshed,
        spot_price=spot_price,
        r=r,
        q=q,
        multiplier=100
    )

    print("\n====== CURRENT PORTFOLIO GREEKS ======")

    for name, value in greeks.items():

        print(f"{name.title()}: {value:.4f}")

    # Determine hedge adjustment

    hedge = calculate_hedge_rebalance(
        portfolio_greeks=greeks,
        spot_price=spot_price,
        current_hedge_shares=current_hedge,
        delta_threshold=delta_threshold
    )

    print("\n====== LIVE HEDGE RECOMMENDATION ======")

    print(f"SPY Price: ${spot_price:.2f}")

    for name, value in hedge.items():

        label = name.replace("_", " ").title()

        if isinstance(value, (float, np.floating)):
            print(f"{label}: {value:.4f}")
        else:
            print(f"{label}: {value}")

    print("\n====== BROKER POSITION P&L ======")

    print(
        f"Open Position Unrealized P&L: "
        f"${positions['unrealized_pnl'].sum():+,.2f}"
    )

    print("\nStatus: MONITOR ONLY")

    return {
        "positions": refreshed,
        "greeks": greeks,
        "hedge": hedge,
        "spot_price": spot_price
    }


if __name__ == "__main__":

    monitor_paper_position()
