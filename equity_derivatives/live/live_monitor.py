
import time
import sqlite3
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from datetime import datetime, timezone

from equity_derivatives.paper.paper_trading import get_paper_client

from equity_derivatives.paper.position_manager import (
    monitor_paper_position
)

from equity_derivatives.paper.trading_journal import (
    sync_fills,
    load_fills,
    load_state,
    calculate_journal_pnl
)

from equity_derivatives.paper.paper_engine import (
    get_current_trade_fills,
    calculate_initial_premium,
    calculate_holding_days
)

from equity_derivatives.paper.exit_manager import evaluate_exit_conditions

from equity_derivatives.core.valuation import (
    calculate_midpoint_pnl,
    calculate_portfolio_leg_vegas
)

from equity_derivatives.core.valuation import calculate_liquidation_pnl
from equity_derivatives.live.live_hedging import get_stock_quote

# ====================================
# CONFIGURATION
# ====================================

MONITOR_INTERVAL = 300
DELTA_THRESHOLD = 5

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.012

DB_PATH = RUNTIME_DIR / "trading_journal.db"


# ====================================
# SNAPSHOT DATABASE
# ====================================

def initialize_snapshot_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS market_snapshots (
                timestamp TEXT PRIMARY KEY,
                trade_id TEXT NOT NULL,
                spot_price REAL,
                call_iv REAL,
                put_iv REAL,
                option_delta REAL,
                net_delta REAL,
                gamma REAL,
                vega REAL,
                theta REAL,
                rho REAL,
                hedge_shares REAL,
                option_pnl REAL,
                hedge_pnl REAL,
                total_pnl REAL,
                return_on_premium REAL,
                remaining_dte INTEGER,
                holding_days INTEGER
            )
        """)

    existing_columns = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info(market_snapshots)"
        )
    }

    new_columns = [
        "midpoint_option_pnl",
        "midpoint_hedge_pnl",
        "midpoint_total_pnl",
        "valuation_difference",
        "call_vega",
        "put_vega",
        "liquidation_option_pnl",
        "liquidation_hedge_pnl",
        "liquidation_total_pnl",
        "estimated_liquidation_cost",
        "stock_bid",
        "stock_ask"
    ]

    for column in new_columns:

        if column not in existing_columns:

            conn.execute(
                f"ALTER TABLE market_snapshots "
                f"ADD COLUMN {column} REAL"
            )


# ====================================
# SAVE MARKET SNAPSHOT
# ====================================

def save_snapshot(snapshot):

    initialize_snapshot_database()

    with sqlite3.connect(DB_PATH) as conn:

        pd.DataFrame([snapshot]).to_sql(
            "market_snapshots",
            conn,
            if_exists="append",
            index=False
        )


# ====================================
# ALERTS
# ====================================

def print_alert(message):

    print("\n" + "=" * 50)
    print(f"ALERT: {message}")
    print("=" * 50)

    # Terminal notification sound, if supported
    print("\a", end="", flush=True)


# ====================================
# MONITOR ACTIVE TRADE
# ====================================

def monitor_active_trade(client):

    status = load_state("status")

    if status != "ACTIVE":

        print(f"Trade state: {status}")
        print("No active strategy to monitor.")

        return False

    # Synchronize actual broker fills

    sync_fills()

    fills = load_fills()

    trade_fills = get_current_trade_fills(
        fills
    )

    pnl = calculate_journal_pnl(
        trade_fills,
        client
    )

    initial_premium = calculate_initial_premium(
        trade_fills
    )

    if initial_premium <= 0:
        raise RuntimeError("Invalid initial premium.")

    # Refresh option prices and Greeks

    state = monitor_paper_position(
        r=RISK_FREE_RATE,
        q=DIVIDEND_YIELD,
        delta_threshold=DELTA_THRESHOLD
    )

    if state is None:

        print("Position update unavailable.")
        print("Skipping snapshot.")

        return True

    positions = state["positions"]
    greeks = state["greeks"]
    hedge = state["hedge"]

    midpoint_pnl = calculate_midpoint_pnl(
        positions=positions,
        fills=trade_fills,
        spot_price=state["spot_price"],
        hedge_shares=hedge["current_hedge_shares"]
    )

    stock_quote = get_stock_quote("SPY")

    liquidation_pnl = calculate_liquidation_pnl(
        positions=positions,
        fills=trade_fills,
        stock_bid=stock_quote["bid"],
        stock_ask=stock_quote["ask"],
        hedge_shares=hedge["current_hedge_shares"]
    )

    estimated_liquidation_cost = (
        midpoint_pnl["total_pnl"]
        - liquidation_pnl["total_pnl"]
    )

    leg_vegas = calculate_portfolio_leg_vegas(
        positions=positions,
        spot_price=state["spot_price"],
        r=RISK_FREE_RATE,
        q=DIVIDEND_YIELD
    )

    valuation_difference = (
        pnl["total_pnl"]
        - midpoint_pnl["total_pnl"]
    )

    holding_days = calculate_holding_days(
        trade_fills["timestamp"].min()
    )

    remaining_dte = int(
        positions["DTE"].min()
    )

    call_iv = positions.loc[
        positions["option_type"] == "call",
        "mid_iv"
    ].iloc[0]

    put_iv = positions.loc[
        positions["option_type"] == "put",
        "mid_iv"
    ].iloc[0]

    strategy_return = (
        pnl["total_pnl"] / initial_premium
    )

    # Record current market and position state.
    # Use actual net delta, not projected hedged delta.

    snapshot.update({

        "liquidation_option_pnl":
            liquidation_pnl["option_pnl"],

        "liquidation_hedge_pnl":
            liquidation_pnl["hedge_pnl"],

        "liquidation_total_pnl":
            liquidation_pnl["total_pnl"],

        "estimated_liquidation_cost":
            estimated_liquidation_cost,

        "stock_bid":
            stock_quote["bid"],

        "stock_ask":
            stock_quote["ask"]
    })
    
    snapshot = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "trade_id": load_state("entry_timestamp"),

        "spot_price": state["spot_price"],

        "call_iv": float(call_iv),
        "put_iv": float(put_iv),

        "option_delta": float(greeks["delta"]),

        "net_delta": float(
            hedge["current_net_delta"]
        ),

        "gamma": float(greeks["gamma"]),
        "vega": float(greeks["vega"]),
        "theta": float(greeks["theta"]),
        "rho": float(greeks["rho"]),

        "hedge_shares": float(
            hedge["current_hedge_shares"]
        ),

        "option_pnl": float(pnl["option_pnl"]),
        "hedge_pnl": float(pnl["hedge_pnl"]),
        "total_pnl": float(pnl["total_pnl"]),

        "return_on_premium": float(
            strategy_return
        ),

        "remaining_dte": remaining_dte,

        "holding_days": holding_days
    }

    snapshot.update({

        "midpoint_option_pnl":
            midpoint_pnl["option_pnl"],

        "midpoint_hedge_pnl":
            midpoint_pnl["hedge_pnl"],

        "midpoint_total_pnl":
            midpoint_pnl["total_pnl"],

        "valuation_difference":
            valuation_difference,

        "call_vega":
            leg_vegas["call_vega"],

        "put_vega":
            leg_vegas["put_vega"]
    })

    save_snapshot(snapshot)

    print("\n====== LIVE STRATEGY SUMMARY ======")

    print(f"SPY: ${snapshot['spot_price']:,.2f}")

    print(f"Call IV: {call_iv:.2%}")
    print(f"Put IV: {put_iv:.2%}")

    print(f"Net Delta: {snapshot['net_delta']:.4f}")
    print(f"Gamma: {snapshot['gamma']:.4f}")
    print(f"Vega: {snapshot['vega']:.4f}")
    print(f"Theta: {snapshot['theta']:.4f}")

    print(
        f"Option P&L: "
        f"${pnl['option_pnl']:+,.2f}"
    )

    print(
        f"Hedge P&L: "
        f"${pnl['hedge_pnl']:+,.2f}"
    )

    print(
        f"Total P&L: "
        f"${pnl['total_pnl']:+,.2f}"
    )

    print(
        f"Return on Premium: "
        f"{strategy_return:+.2%}"
    )

    print(f"Holding Days: {holding_days}")
    print(f"Remaining DTE: {remaining_dte}")

    print("\n====== VALUATION RECONCILIATION ======")

    print(
        f"Broker P&L: "
        f"${pnl['total_pnl']:+,.2f}"
    )

    print(
        f"Midpoint P&L: "
        f"${midpoint_pnl['total_pnl']:+,.2f}"
    )

    print(
        f"Valuation Difference: "
        f"${valuation_difference:+,.2f}"
    )

    print(
        f"Call Vega: "
        f"{leg_vegas['call_vega']:.4f}"
    )

    print(
        f"Put Vega: "
        f"{leg_vegas['put_vega']:.4f}"
    )

    # ====================================
    # EXIT CONDITIONS
    # ====================================

    exit_signal = evaluate_exit_conditions(
        total_pnl=pnl["total_pnl"],
        initial_premium=initial_premium,
        holding_days=holding_days,
        remaining_dte=remaining_dte
    )

    if exit_signal["exit_required"]:

        print_alert(
            "EXIT CONDITION TRIGGERED"
        )

        print(
            f"Reasons: "
            f"{exit_signal['exit_reasons']}"
        )

        print("Review paper_engine.py immediately.")

    # ====================================
    # HEDGE CONDITIONS
    # ====================================

    elif hedge["rebalance_required"]:

        print_alert(
            "DELTA HEDGE REQUIRED"
        )

        print(f"Action: {hedge['trade_action']}")

        print(
            f"Shares: "
            f"{abs(hedge['shares_to_trade'])}"
        )

        print("Review paper_engine.py.")

    else:

        print("\nStatus: HOLD")

    print("Market snapshot saved.")

    return True


# ====================================
# CONTINUOUS MONITORING
# ====================================

def run_live_monitor():

    client = get_paper_client()

    initialize_snapshot_database()

    print("\n====== LIVE VOLATILITY MONITOR ======")

    print(
        f"Monitoring Interval: "
        f"{MONITOR_INTERVAL} seconds"
    )

    print("Execution Mode: READ ONLY")
    print("Press Ctrl+C to stop.")

    try:

        while True:

            if load_state("status") != "ACTIVE":

                print("Strategy is no longer active.")
                break

            if not client.get_clock().is_open:

                print("\nMarket closed.")
                print("Monitoring stopped.")
                break

            try:

                keep_running = monitor_active_trade(
                    client
                )

                if not keep_running:
                    break

            except Exception as error:

                print_alert(
                    f"MONITOR ERROR: {error}"
                )

                print("No orders submitted.")

            print(
                f"\nNext update in "
                f"{MONITOR_INTERVAL} seconds."
            )

            time.sleep(MONITOR_INTERVAL)

    except KeyboardInterrupt:

        print("\nLive monitor stopped.")


if __name__ == "__main__":

    run_live_monitor()
