
import numpy as np

from uuid import uuid4
from decimal import Decimal, ROUND_DOWN

from alpaca.trading.requests import (
    LimitOrderRequest,
    OptionLegRequest,
    GetOrdersRequest
)

from alpaca.trading.enums import (
    OrderSide,
    OrderClass,
    TimeInForce,
    PositionIntent,
    QueryOrderStatus
)

from equity_derivatives.paper.paper_trading import get_paper_client

from equity_derivatives.paper.position_manager import (
    retrieve_paper_positions,
    split_positions,
    validate_straddle,
    refresh_option_positions
)

from equity_derivatives.core.marketprice import get_latest_price

from equity_derivatives.live.live_hedging import (
    get_stock_quote,
    calculate_hedge_limit
)


# ====================================
# CONFIGURATION
# ====================================

SUBMIT_EXIT_ORDERS = False

MIN_DTE = 14
MAX_HOLDING_DAYS = 7

STOP_LOSS = 0.20
PROFIT_TARGET = 0.30


# ====================================
# EXIT SIGNAL
# ====================================

def evaluate_exit_conditions(
    total_pnl,
    initial_premium,
    holding_days,
    remaining_dte
):

    if initial_premium <= 0:
        raise ValueError("Invalid initial premium.")

    if not np.isfinite([
        total_pnl,
        initial_premium,
        holding_days,
        remaining_dte
    ]).all():
        raise ValueError("Invalid exit inputs.")

    strategy_return = (
        total_pnl / initial_premium
    )

    reasons = []

    if remaining_dte <= MIN_DTE:
        reasons.append("EXPIRATION_RISK")

    if holding_days >= MAX_HOLDING_DAYS:
        reasons.append("MAX_HOLDING_PERIOD")

    if strategy_return <= -STOP_LOSS:
        reasons.append("STOP_LOSS")

    if strategy_return >= PROFIT_TARGET:
        reasons.append("PROFIT_TARGET")

    return {
        "exit_required": bool(reasons),
        "exit_reasons": reasons,
        "strategy_return": strategy_return
    }


# ====================================
# ACCOUNT VALIDATION
# ====================================

def validate_exit_account(client):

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
            "Pending orders detected. Resolve before exiting."
        )


# ====================================
# CLOSE STRADDLE
# ====================================

def prepare_straddle_exit(
    client,
    options
):

    validate_straddle(options)

    spot_price = get_latest_price("SPY")

    refreshed = refresh_option_positions(
        positions=options,
        spot_price=spot_price
    )

    legs = []

    combined_credit = Decimal("0")

    for _, row in refreshed.iterrows():

        bid = Decimal(str(row["bid_price"]))

        if not bid.is_finite() or bid <= 0:
            raise ValueError("Invalid option bid.")

        combined_credit += bid

        legs.append(
            OptionLegRequest(
                symbol=row["symbol"],
                ratio_qty=1,
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_CLOSE
            )
        )

    combined_credit = combined_credit.quantize(
        Decimal("0.01"),
        rounding=ROUND_DOWN
    )

    if combined_credit <= 0:
        raise ValueError("Invalid closing credit.")

    order = LimitOrderRequest(
        qty=1,
        order_class=OrderClass.MLEG,
        time_in_force=TimeInForce.DAY,
        limit_price=-float(combined_credit),
        legs=legs,
        client_order_id=(
            f"spy-exit-{uuid4().hex[:20]}"
        )
    )

    return order


# ====================================
# CLOSE STOCK HEDGE
# ====================================

def prepare_stock_exit(
    current_hedge
):

    if not np.isfinite(current_hedge):
        raise ValueError("Invalid hedge quantity.")

    if not float(current_hedge).is_integer():
        raise ValueError("Expected whole shares.")

    if current_hedge == 0:
        return None

    shares_to_trade = -int(current_hedge)

    quote = get_stock_quote("SPY")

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
        limit_price=limit_price,
        time_in_force=TimeInForce.DAY,
        extended_hours=False,
        client_order_id=(
            f"spy-unwind-{uuid4().hex[:20]}"
        )
    )

    return order


# ====================================
# PREPARE EXIT
# ====================================

def prepare_exit_order(client):

    validate_exit_account(client)

    positions = retrieve_paper_positions(
        client
    )

    if positions.empty:
        print("No positions to close.")
        return None

    options, current_hedge = split_positions(
        positions
    )

    # Stage 1: Close options first

    if not options.empty:

        order = prepare_straddle_exit(
            client,
            options
        )

        return {
            "stage": "CLOSE_STRADDLE",
            "order": order,
            "positions": positions
        }

    # Stage 2: Unwind remaining stock hedge

    if current_hedge != 0:

        order = prepare_stock_exit(
            current_hedge
        )

        return {
            "stage": "UNWIND_HEDGE",
            "order": order,
            "positions": positions
        }

    return None


# ====================================
# EXIT PREVIEW
# ====================================

def print_exit_preview(state):

    order = state["order"]

    print("\n====== PAPER EXIT PREVIEW ======")

    print("Account: PAPER")
    print(f"Stage: {state['stage']}")

    if state["stage"] == "CLOSE_STRADDLE":

        print("Strategy: SELL TO CLOSE")

        for leg in order.legs:
            print(f"SELL: {leg.symbol}")

        print(f"Quantity: {order.qty}")

        print(
            f"Minimum Closing Credit: "
            f"${abs(order.limit_price) * 100:,.2f}"
        )

    else:

        print(f"Symbol: {order.symbol}")
        print(f"Side: {order.side}")
        print(f"Quantity: {order.qty}")
        print(f"Limit Price: ${order.limit_price:.2f}")


# ====================================
# PAPER EXIT EXECUTION
# ====================================

def execute_paper_exit(submit=False):

    client = get_paper_client()

    state = prepare_exit_order(client)

    if state is None:
        return None

    print_exit_preview(state)

    if not submit:

        print("\nStatus: PREVIEW ONLY")

        return None

    confirmation = input(
        "\nType EXIT to submit paper closing order: "
    )

    if confirmation.strip() != "EXIT":

        print("Exit cancelled.")

        return None

    # Refresh positions and quotes

    refreshed = prepare_exit_order(client)

    if refreshed is None:
        return None

    if refreshed["stage"] != state["stage"]:

        print("Exit stage changed. Run again.")

        return None

    old_positions = (
        state["positions"]
        .set_index("symbol")["quantity"]
        .sort_index()
    )

    new_positions = (
        refreshed["positions"]
        .set_index("symbol")["quantity"]
        .sort_index()
    )

    if not old_positions.equals(new_positions):

        print("Positions changed. Run again.")

        return None

    old_order = state["order"]
    new_order = refreshed["order"]

    if new_order.limit_price != old_order.limit_price:

        print("Exit price changed. Run again.")

        return None

    print(f"Client Order ID: {new_order.client_order_id}")

    try:

        response = client.submit_order(
            order_data=new_order
        )

    except Exception:

        print(
            "Submission failed or status unknown. "
            "Check paper dashboard before retrying."
        )

        raise

    print("\n====== PAPER EXIT SUBMITTED ======")

    print(f"Stage: {refreshed['stage']}")
    print(f"Order ID: {response.id}")
    print(f"Status: {response.status}")

    if refreshed["stage"] == "CLOSE_STRADDLE":

        print(
            "Confirm both options have filled, "
            "then run exit_manager.py again "
            "to unwind the stock hedge."
        )

    else:

        print(
            "Confirm stock fill and verify "
            "that the account is flat."
        )

    return response


if __name__ == "__main__":

    execute_paper_exit(
        submit=SUBMIT_EXIT_ORDERS
    )
