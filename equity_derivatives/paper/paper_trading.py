
import os
from decimal import Decimal, ROUND_UP
from datetime import datetime, timezone
from uuid import uuid4

from dotenv import load_dotenv

from alpaca.trading.client import TradingClient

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


load_dotenv()


def get_paper_client():

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError(
            "Paper trading credentials are missing."
        )

    return TradingClient(
        api_key,
        secret_key,
        paper=True
    )


def check_paper_account(client):

    account = client.get_account()

    print("\n====== PAPER ACCOUNT ======")

    print(f"Status: {account.status}")
    print(f"Equity: ${float(account.equity):,.2f}")
    print(f"Cash: ${float(account.cash):,.2f}")
    print(f"Buying Power: ${float(account.buying_power):,.2f}")

    print(
        f"Options Buying Power: "
        f"${float(account.options_buying_power or 0):,.2f}"
    )

    print(
        f"Options Trading Level: "
        f"{account.options_trading_level}"
    )

    print(
        f"Shorting Enabled: "
        f"{account.shorting_enabled}"
    )

    if account.trading_blocked or account.account_blocked:
        raise RuntimeError("Account is blocked.")

    if account.options_trading_level is None or (
        account.options_trading_level < 3
    ):
        raise RuntimeError(
            "Level 3 options trading is required."
        )

    return account


def check_existing_exposure(client):

    positions = client.get_all_positions()

    open_orders = client.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            nested=True
        )
    )

    # Use a dedicated paper account initially.
    # Block new entries if any exposure already exists.

    if positions:

        print("\nExisting positions detected:")

        for position in positions:

            print(
                position.symbol,
                position.qty
            )

        return False

    if open_orders:

        print("\nOpen orders detected.")

        return False

    return True


def prepare_straddle_order(
    client,
    straddle,
    quantity=1
):

    if quantity != 1:
        raise ValueError(
            "Initial paper trading is limited to one straddle."
        )

    if len(straddle) != 2:
        raise ValueError(
            "A straddle must contain exactly two legs."
        )

    if set(straddle["option_type"]) != {"call", "put"}:
        raise ValueError(
            "A straddle requires one call and one put."
        )

    if straddle["strike_price"].nunique() != 1:
        raise ValueError("Strikes must match.")

    if straddle["expiration_date"].nunique() != 1:
        raise ValueError("Expirations must match.")

    if not straddle["signal"].eq("LONG_VOL").all():
        raise ValueError("Both legs must have a LONG_VOL signal.")

    if straddle["symbol"].nunique() != 2:
        raise ValueError("Option symbols must be distinct.")

    legs = []
    limit_price = Decimal("0")

    for _, row in straddle.iterrows():

        symbol = row["symbol"]

        contract = client.get_option_contract(symbol)

        if not contract.tradable:
            raise RuntimeError(
                f"Contract not tradable: {symbol}"
            )

        if contract.underlying_symbol != "SPY":
            raise ValueError("Only SPY is permitted.")

        if int(contract.size) != 100:
            raise ValueError(
                "Unexpected contract multiplier."
            )

        ask = Decimal(str(row["ask_price"]))

        if not ask.is_finite() or ask <= 0:
            raise ValueError("Invalid ask price.")

        limit_price += ask

        legs.append(
            OptionLegRequest(
                symbol=symbol,
                ratio_qty=1,
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN
            )
        )

    # Combined debit per underlying share
    limit_price = limit_price.quantize(
        Decimal("0.01"),
        rounding=ROUND_UP
    )

    client_order_id = (
        f"spy-straddle-{uuid4().hex[:20]}"
    )

    order = LimitOrderRequest(
        qty=quantity,
        order_class=OrderClass.MLEG,
        time_in_force=TimeInForce.DAY,
        limit_price=float(limit_price),
        legs=legs,
        client_order_id=client_order_id
    )

    maximum_premium = float(limit_price) * 100 * quantity

    return order, maximum_premium


def submit_paper_straddle(
    straddle,
    submit=False
):

    client = get_paper_client()

    account = check_paper_account(client)

    if not check_existing_exposure(client):

        print(
            "Entry blocked: existing positions or orders."
        )

        return None

    clock = client.get_clock()

    if not clock.is_open:

        print("Market is closed.")
        return None

    # Reject stale quotes
    now = datetime.now(timezone.utc)

    for timestamp in straddle["quote_timestamp"]:

        age = (
            now - timestamp
        ).total_seconds()

        if not 0 <= age <= 60:

            print("Entry blocked: stale option quotes.")
            return None

    order, maximum_premium = prepare_straddle_order(
        client,
        straddle,
        quantity=1
    )

    buying_power = float(
        account.options_buying_power or 0
    )

    premium_budget = min(
        float(account.equity) * 0.05,
        buying_power,
        5000.0
    )

    if maximum_premium > premium_budget:

        print("Entry blocked: premium budget exceeded.")
        return None

    print("\n====== PAPER ORDER PREVIEW ======")

    print("Strategy: LONG STRADDLE")
    print("Account: PAPER")
    print("Quantity: 1")
    print(f"Combined Limit: ${order.limit_price:.2f}")
    print(f"Maximum Premium: ${maximum_premium:,.2f}")

    for leg in order.legs:

        print(
            f"{leg.side}: {leg.symbol}"
        )

    if not submit:

        print("\nStatus: PREVIEW ONLY")
        return None

    confirmation = input(
        "\nType PAPER to submit this simulated order: "
    )

    if confirmation.strip() != "PAPER":

        print("Order cancelled by user.")
        return None

    # Recheck account exposure before submission

    if not check_existing_exposure(client):
        print("Entry blocked: account exposure changed.")
        return None

    if not client.get_clock().is_open:
        print("Entry blocked: market closed.")
        return None

    print(f"Client Order ID: {order.client_order_id}")

    try:

        response = client.submit_order(
            order_data=order
        )

    except Exception:

        print(
            "Submission failed or status is unknown. "
            "Check the paper dashboard before retrying."
        )

        raise

    print("\n====== PAPER ORDER SUBMITTED ======")

    print(f"Order ID: {response.id}")
    print(f"Status: {response.status}")

    return response


if __name__ == "__main__":

    client = get_paper_client()

    check_paper_account(client)

    print(
        f"Market Open: {client.get_clock().is_open}"
    )

    print(
        f"Account Clear: {check_existing_exposure(client)}"
    )
