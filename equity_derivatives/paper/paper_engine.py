
import pandas as pd
import pandas_market_calendars as mcal

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

from equity_derivatives.paper.paper_trading import (
    get_paper_client,
    submit_paper_straddle
)

from equity_derivatives.paper.position_manager import (
    retrieve_paper_positions,
    split_positions,
    validate_straddle
)

from equity_derivatives.live.live_hedging import execute_paper_hedge

from equity_derivatives.paper.exit_manager import (
    execute_paper_exit,
    evaluate_exit_conditions
)

from equity_derivatives.paper.trading_journal import (
    sync_fills,
    load_fills,
    save_state,
    load_state,
    calculate_journal_pnl
)

from equity_derivatives.core.options_data import parse_options_symbol


# ====================================
# CONFIGURATION
# ====================================

SUBMIT_ORDERS = True

MAX_QUOTE_AGE = 60

NY_TIMEZONE = ZoneInfo("America/New_York")

calendar = mcal.get_calendar("NYSE")


# ====================================
# STATE MANAGEMENT
# ====================================

def set_trade_state(state):

    save_state("status", state)

    print(f"\nTrade State: {state}")


def get_trade_state():

    return load_state("status") or "FLAT"


def get_open_orders(client):

    return client.get_orders(
        filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            nested=True
        )
    )


# ====================================
# TRADE-SPECIFIC FILLS
# ====================================

def get_current_trade_fills(fills):

    entry_timestamp = load_state("entry_timestamp")

    if entry_timestamp is None:
        raise RuntimeError("Missing trade entry timestamp.")

    entry_timestamp = pd.Timestamp(entry_timestamp)

    return fills[
        fills["timestamp"] >= entry_timestamp
    ].copy()


def calculate_initial_premium(fills):

    option_buys = fills[
        (fills["multiplier"] == 100)
        & (fills["side"] == "buy")
    ]

    return -option_buys["cash_flow"].sum()


# ====================================
# HOLDING PERIOD
# ====================================

def calculate_holding_days(entry_timestamp):

    entry_date = pd.Timestamp(
        entry_timestamp
    ).tz_convert(NY_TIMEZONE).date()

    today = datetime.now(
        NY_TIMEZONE
    ).date()

    schedule = calendar.schedule(
        start_date=entry_date,
        end_date=today
    )

    return max(0, len(schedule) - 1)


# ====================================
# ENTRY
# ====================================

def handle_entry(client):

    # Import locally to avoid circular imports
    from equity_derivatives.research.main import analyze_market

    from equity_derivatives.core.portfolio import (
        construct_long_straddle,
        calculate_portfolio_greeks,
        calculate_position_size
    )

    from equity_derivatives.research.main import (
        RISK_FREE_RATE,
        DIVIDEND_YIELD,
        MAX_PREMIUM_PCT,
        MAX_HEDGE_PCT,
        MAX_THETA_PCT,
        MAX_VEGA
    )

    print("\n====== SEARCHING FOR ENTRY ======")

    spot_price, analyzed = analyze_market()

    if analyzed.empty:

        print("No eligible market data.")
        return

    straddle = construct_long_straddle(
        analyzed,
        spot_price
    )

    if straddle.empty:

        print("No qualifying long volatility signal.")
        return

    account = client.get_account()

    greeks = calculate_portfolio_greeks(
        straddle,
        spot_price,
        RISK_FREE_RATE,
        DIVIDEND_YIELD
    )

    sizing = calculate_position_size(
        straddle,
        greeks,
        spot_price,
        portfolio_nav=float(account.equity),
        max_premium_pct=MAX_PREMIUM_PCT,
        max_hedge_pct=MAX_HEDGE_PCT,
        max_theta_pct=MAX_THETA_PCT,
        max_vega=MAX_VEGA,
        max_straddles=1
    )

    if sizing["position_size"] < 1:

        print("Entry rejected by risk limits.")
        return

    if SUBMIT_ORDERS:

        # Persist before submission in case the process
        # terminates before receiving the broker response.

        save_state(
            "entry_timestamp",
            datetime.now(timezone.utc).isoformat()
        )

        save_state(
            "entry_symbols",
            ",".join(straddle["symbol"])
        )

        set_trade_state("ENTRY_PENDING")

    response = submit_paper_straddle(
        straddle,
        submit=SUBMIT_ORDERS
    )

    if response is not None:

        save_state(
            "entry_order_id",
            response.id
        )


# ====================================
# ACTIVE POSITION MANAGEMENT
# ====================================

def handle_active_position(client, options):

    validate_straddle(options)

    fills = load_fills()

    trade_fills = get_current_trade_fills(fills)

    pnl = calculate_journal_pnl(
        trade_fills,
        client
    )

    initial_premium = calculate_initial_premium(
        trade_fills
    )

    if initial_premium <= 0:
        raise RuntimeError("Entry fills unavailable.")

    holding_days = calculate_holding_days(
        trade_fills["timestamp"].min()
    )

    today = datetime.now(NY_TIMEZONE).date()

    expiration = min(
        parse_options_symbol(symbol)[0]
        for symbol in options["symbol"]
    )

    remaining_dte = (
        expiration - today
    ).days

    exit_signal = evaluate_exit_conditions(
        total_pnl=pnl["total_pnl"],
        initial_premium=initial_premium,
        holding_days=holding_days,
        remaining_dte=remaining_dte
    )

    print("\n====== ACTIVE STRATEGY ======")

    print(f"Holding Days: {holding_days}")
    print(f"Remaining DTE: {remaining_dte}")

    print(
        f"Initial Premium: "
        f"${initial_premium:,.2f}"
    )

    print(
        f"Total Strategy P&L: "
        f"${pnl['total_pnl']:+,.2f}"
    )

    print(
        f"Return on Premium: "
        f"{exit_signal['strategy_return']:+.2%}"
    )

    if exit_signal["exit_required"]:

        print(
            f"Exit Reasons: "
            f"{exit_signal['exit_reasons']}"
        )

        if SUBMIT_ORDERS:
            set_trade_state("EXIT_PENDING")

        execute_paper_exit(
            submit=SUBMIT_ORDERS
        )

        return

    execute_paper_hedge(
        submit=SUBMIT_ORDERS
    )


# ====================================
# FINAL TRADE ACCOUNTING
# ====================================

def finalize_trade(client):

    fills = load_fills()

    trade_fills = get_current_trade_fills(
        fills
    )

    pnl = calculate_journal_pnl(
        trade_fills,
        client
    )

    premium = calculate_initial_premium(
        trade_fills
    )

    print("\n====== CLOSED STRATEGY ======")

    print(
        f"Final P&L: "
        f"${pnl['total_pnl']:+,.2f}"
    )

    if premium > 0:

        print(
            f"Return on Premium: "
            f"{pnl['total_pnl'] / premium:+.2%}"
        )

    save_state(
        "last_trade_pnl",
        pnl["total_pnl"]
    )

    save_state(
        "exit_timestamp",
        datetime.now(timezone.utc).isoformat()
    )

    set_trade_state("CLOSED")


# ====================================
# MAIN CONTROLLER
# ====================================

def run_paper_engine():

    client = get_paper_client()

    print("\n====== PAPER TRADING ENGINE ======")

    print(f"Submit Orders: {SUBMIT_ORDERS}")

    account = client.get_account()

    if account.trading_blocked or account.account_blocked:

        print("Account is blocked.")
        return

    sync_fills()

    state = get_trade_state()

    print(f"Stored State: {state}")

    positions = retrieve_paper_positions(
        client
    )

    open_orders = get_open_orders(client)

    if open_orders:

        print("Pending broker orders detected.")

        for order in open_orders:

            print(
                f"{order.id}: {order.status}"
            )

        return

    if not client.get_clock().is_open:

        print("Market closed.")
        return

    # --------------------------------
    # NO OPEN POSITIONS
    # --------------------------------

    if positions.empty:

        if state in ("EXIT_PENDING", "HEDGE_UNWIND"):

            finalize_trade(client)
            return

        if state == "CLOSED":

            print("Previous trade closed.")
            print("Reset to FLAT before a new entry.")
            return

        if state != "FLAT":

            print(
                "Unexpected flat account. "
                "Review order history before resetting."
            )

            return

        handle_entry(client)
        return

    # --------------------------------
    # OPEN POSITIONS
    # --------------------------------

    options, current_hedge = split_positions(
        positions
    )

    if state in ("FLAT", "CLOSED"):

        print("Untracked broker positions detected.")
        return

    # --------------------------------
    # REMAINING STOCK HEDGE
    # --------------------------------

    if options.empty:

        if state not in ("EXIT_PENDING", "HEDGE_UNWIND"):

            print("Unexpected stock-only exposure.")
            return

        if SUBMIT_ORDERS:
            set_trade_state("HEDGE_UNWIND")

        execute_paper_exit(
            submit=SUBMIT_ORDERS
        )

        return

    # --------------------------------
    # VERIFY OPTION POSITIONS
    # --------------------------------

    validate_straddle(options)

    expected_symbols = load_state("entry_symbols")

    if expected_symbols is None:
        raise RuntimeError("Missing recorded entry symbols.")

    if set(options["symbol"]) != set(
        expected_symbols.split(",")
    ):
        raise RuntimeError("Option position mismatch.")

    # --------------------------------
    # INITIAL HEDGE
    # --------------------------------

    if state in ("ENTRY_PENDING", "INITIAL_HEDGE"):

        if SUBMIT_ORDERS:
            set_trade_state("INITIAL_HEDGE")

        response = execute_paper_hedge(
            submit=SUBMIT_ORDERS
        )

        if response is not None:

            print("Confirm initial hedge fill.")
            return

        print(
            "Review initial hedge before "
            "transitioning to ACTIVE."
        )

        return

    # --------------------------------
    # CONTINUE EXIT
    # --------------------------------

    if state in ("EXIT_PENDING", "HEDGE_UNWIND"):

        execute_paper_exit(
            submit=SUBMIT_ORDERS
        )

        return

    # --------------------------------
    # ACTIVE POSITION
    # --------------------------------

    if state == "ACTIVE":

        handle_active_position(
            client,
            options
        )

        return

    raise RuntimeError(
        f"Unexpected trade state: {state}"
    )


if __name__ == "__main__":

    run_paper_engine()
