
import numpy as np

from datetime import datetime, timezone
from decimal import Decimal, ROUND_UP, ROUND_DOWN
from uuid import uuid4

from alpaca.trading.requests import (
    LimitOrderRequest,
    GetOrdersRequest
)

from alpaca.trading.enums import (
    OrderSide,
    TimeInForce,
    QueryOrderStatus
)

from alpaca.data.requests import StockLatestQuoteRequest
from alpaca.data.enums import DataFeed

from equity_derivatives.core.marketprice import client as stock_client

from equity_derivatives.paper.paper_trading import get_paper_client

from equity_derivatives.paper.position_manager import monitor_paper_position


# ====================================
# CONFIGURATION
# ====================================

DELTA_THRESHOLD = 5

MAX_HEDGE_NOTIONAL = 75_000
MAX_TRADE_SHARES = 100

MAX_QUOTE_AGE = 30
MAX_SLIPPAGE_BPS = 2.0

SUBMIT_HEDGE_ORDERS = False


# ====================================
# STOCK QUOTE
# ====================================

def get_stock_quote(symbol="SPY"):

    request = StockLatestQuoteRequest(
        symbol_or_symbols=symbol,
        feed=DataFeed.IEX
    )

    quote = stock_client.get_stock_latest_quote(
        request
    )[symbol]

    bid = float(quote.bid_price)
    ask = float(quote.ask_price)

    if not np.isfinite([bid, ask]).all():
        raise ValueError("Invalid stock quote.")

    if bid <= 0 or ask < bid:
        raise ValueError("Invalid bid-ask spread.")

    age = (
        datetime.now(timezone.utc)
        - quote.timestamp
    ).total_seconds()

    if not 0 <= age <= MAX_QUOTE_AGE:
        raise RuntimeError("Stock quote is stale.")

    return {
        "bid": bid,
        "ask": ask,
        "mid": (bid + ask) / 2,
        "spread": ask - bid,
        "quote_age": age
    }


# ====================================
# HEDGE RISK VALIDATION
# ====================================

def validate_hedge_order(
    client,
    hedge,
    spot_price
):

    account = client.get_account()

    if account.trading_blocked or account.account_blocked:
        raise RuntimeError("Account is blocked.")

    if not client.get_clock().is_open:
        raise RuntimeError("Market is closed.")

    open_orders = client.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            nested=True
        )
    )

    if open_orders:
        raise RuntimeError(
            "Pending orders detected."
        )

    shares_to_trade = hedge["shares_to_trade"]
    target_shares = hedge["new_hedge_shares"]
    current_shares = hedge["current_hedge_shares"]

    if not np.isfinite([
        shares_to_trade,
        target_shares,
        current_shares,
        spot_price
    ]).all():
        raise ValueError("Invalid hedge values.")

    if spot_price <= 0:
        raise ValueError("Invalid stock price.")

    if not float(shares_to_trade).is_integer():
        raise ValueError("Only whole shares are supported.")

    if abs(shares_to_trade) > MAX_TRADE_SHARES:
        raise RuntimeError(
            "Maximum hedge order size exceeded."
        )

    hedge_notional = (
        abs(target_shares) * spot_price
    )

    if hedge_notional > MAX_HEDGE_NOTIONAL:
        raise RuntimeError(
            "Maximum hedge exposure exceeded."
        )

    asset = client.get_asset("SPY")

    if not asset.tradable:
        raise RuntimeError("SPY is not tradable.")

    # Check whether the order increases short exposure

    increases_short = (
        target_shares < 0
        and abs(min(target_shares, 0))
        > abs(min(current_shares, 0))
    )

    if increases_short:

        if not account.shorting_enabled:
            raise RuntimeError(
                "Account does not permit short selling."
            )

        if not asset.shortable or not asset.easy_to_borrow:
            raise RuntimeError(
                "SPY is unavailable for short selling."
            )

    return True


# ====================================
# LIMIT PRICE CALCULATION
# ====================================

def calculate_hedge_limit(
    quote,
    shares_to_trade
):

    slippage = MAX_SLIPPAGE_BPS / 10_000

    if shares_to_trade > 0:

        price = quote["ask"] * (1 + slippage)

        rounding = ROUND_UP

    elif shares_to_trade < 0:

        price = quote["bid"] * (1 - slippage)

        rounding = ROUND_DOWN

    else:

        raise ValueError("No shares to trade.")

    return float(
        Decimal(str(price)).quantize(
            Decimal("0.01"),
            rounding=rounding
        )
    )


# ====================================
# PREPARE HEDGE ORDER
# ====================================

def prepare_hedge_order(
    client,
    hedge
):

    shares_to_trade = int(
        hedge["shares_to_trade"]
    )

    if shares_to_trade == 0:
        return None

    quote = get_stock_quote("SPY")

    validate_hedge_order(
        client,
        hedge,
        quote["mid"]
    )

    limit_price = calculate_hedge_limit(
        quote,
        shares_to_trade
    )

    side = (
        OrderSide.BUY
        if shares_to_trade > 0
        else OrderSide.SELL
    )

    order = LimitOrderRequest(
        symbol="SPY",
        qty=abs(shares_to_trade),
        side=side,
        time_in_force=TimeInForce.DAY,
        limit_price=limit_price,
        extended_hours=False,
        client_order_id=(
            f"spy-hedge-{uuid4().hex[:20]}"
        )
    )

    return order


# ====================================
# LIVE PAPER HEDGING
# ====================================

def execute_paper_hedge(
    submit=False
):

    client = get_paper_client()

    state = monitor_paper_position(
        delta_threshold=DELTA_THRESHOLD
    )

    if state is None:
        return None

    hedge = state["hedge"]

    # If no stock hedge exists, establish the
    # initial hedge regardless of threshold.

    if hedge["current_hedge_shares"] == 0:

        target = int(round(-hedge["option_delta"]))

        hedge = hedge.copy()

        hedge["shares_to_trade"] = target
        hedge["new_hedge_shares"] = target

        hedge["residual_delta"] = (
            hedge["option_delta"] + target
        )

    if hedge["shares_to_trade"] == 0:

        print("\nNo hedge adjustment required.")

        return None

    order = prepare_hedge_order(
        client,
        hedge
    )

    if order is None:
        return None

    print("\n====== PAPER HEDGE PREVIEW ======")

    print("Account: PAPER")
    print(f"Symbol: {order.symbol}")
    print(f"Side: {order.side}")
    print(f"Quantity: {order.qty}")
    print(f"Limit Price: ${order.limit_price:.2f}")

    print(
        f"Current Hedge: "
        f"{hedge['current_hedge_shares']}"
    )

    print(
        f"Target Hedge: "
        f"{hedge['new_hedge_shares']}"
    )

    print(
        f"Projected Residual Delta: "
        f"{hedge['residual_delta']:.4f}"
    )

    if not submit:

        print("\nStatus: PREVIEW ONLY")

        return None

    confirmation = input(
        "\nType HEDGE to submit paper order: "
    )

    if confirmation.strip() != "HEDGE":

        print("Order cancelled.")

        return None

    # Refresh position and hedge recommendation
    # after user confirmation.

    refreshed = monitor_paper_position(
        delta_threshold=DELTA_THRESHOLD
    )

    if refreshed is None:

        print("Position state changed.")

        return None

    if set(refreshed["positions"]["symbol"]) != set(
        state["positions"]["symbol"]
    ):
        print("Option positions changed.")
        return None

    refreshed_hedge = refreshed["hedge"]

    if refreshed_hedge["current_hedge_shares"] == 0:

        refreshed_hedge = refreshed_hedge.copy()

        target = int(round(
            -refreshed_hedge["option_delta"]
        ))

        refreshed_hedge["shares_to_trade"] = target
        refreshed_hedge["new_hedge_shares"] = target

    if (
        refreshed_hedge["shares_to_trade"]
        != hedge["shares_to_trade"]
        or refreshed_hedge["current_hedge_shares"]
        != hedge["current_hedge_shares"]
    ):

        print("Hedge requirement changed. Run again.")

        return None

    fresh_order = prepare_hedge_order(
        client,
        refreshed_hedge
    )

    if fresh_order.limit_price != order.limit_price:

        print("Execution price changed. Run again.")

        return None

    print(f"Client Order ID: {fresh_order.client_order_id}")

    try:

        response = client.submit_order(
            order_data=fresh_order
        )

    except Exception:

        print(
            "Submission failed or status unknown. "
            "Check dashboard before retrying."
        )

        raise

    print("\n====== PAPER HEDGE SUBMITTED ======")

    print(f"Order ID: {response.id}")
    print(f"Status: {response.status}")

    print("Confirm fill before submitting another order.")

    return response


if __name__ == "__main__":

    execute_paper_hedge(
        submit=SUBMIT_HEDGE_ORDERS
    )
