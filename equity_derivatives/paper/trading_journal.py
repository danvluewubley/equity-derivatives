
import os
import re
import sqlite3
import requests
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from dotenv import load_dotenv

from equity_derivatives.paper.paper_trading import get_paper_client

load_dotenv()


# ====================================
# CONFIGURATION
# ====================================

DB_PATH = RUNTIME_DIR / "trading_journal.db"

BASE_URL = "https://paper-api.alpaca.markets/v2"


# ====================================
# DATABASE INITIALIZATION
# ====================================

def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS fills (
                fill_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity REAL NOT NULL,
                price REAL NOT NULL,
                multiplier INTEGER NOT NULL,
                cash_flow REAL NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS trade_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)


# ====================================
# FETCH BROKER FILLS
# ====================================

def fetch_paper_fills():

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise ValueError("Missing paper credentials.")

    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key
    }

    fills = []
    page_token = None

    while True:

        params = {
            "direction": "asc",
            "page_size": 100
        }

        if page_token is not None:
            params["page_token"] = page_token

        response = requests.get(
            f"{BASE_URL}/account/activities/FILL",
            headers=headers,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        page = response.json()

        if not page:
            break

        fills.extend(page)

        if len(page) < 100:
            break

        next_token = page[-1]["id"]

        if next_token == page_token:
            raise RuntimeError("Pagination failed.")

        page_token = next_token

    return fills


# ====================================
# CASH FLOW ACCOUNTING
# ====================================

def get_multiplier(symbol):

    if symbol == "SPY":
        return 1

    if re.fullmatch(r"SPY\d{6}[CP]\d{8}", symbol):
        return 100

    raise ValueError(
        f"Unsupported instrument: {symbol}"
    )


def calculate_fill_cash_flow(
    side,
    quantity,
    price,
    multiplier
):

    notional = quantity * price * multiplier

    if side in ("buy", "buy_to_cover"):
        return -notional

    if side in ("sell", "sell_short"):
        return notional

    raise ValueError(f"Unsupported side: {side}")


# ====================================
# SYNCHRONIZE FILLS
# ====================================

def sync_fills():

    initialize_database()

    fills = fetch_paper_fills()

    inserted = 0

    with sqlite3.connect(DB_PATH) as conn:

        for fill in fills:

            symbol = fill["symbol"]

            multiplier = get_multiplier(symbol)

            quantity = float(fill["qty"])
            price = float(fill["price"])

            cash_flow = calculate_fill_cash_flow(
                side=fill["side"],
                quantity=quantity,
                price=price,
                multiplier=multiplier
            )

            cursor = conn.execute("""
                INSERT OR IGNORE INTO fills (
                    fill_id,
                    order_id,
                    timestamp,
                    symbol,
                    side,
                    quantity,
                    price,
                    multiplier,
                    cash_flow
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                fill["id"],
                fill["order_id"],
                fill["transaction_time"],
                symbol,
                fill["side"],
                quantity,
                price,
                multiplier,
                cash_flow
            ))

            inserted += cursor.rowcount

    return inserted


# ====================================
# LOAD TRADING HISTORY
# ====================================

def load_fills():

    initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        fills = pd.read_sql_query("""
            SELECT *
            FROM fills
            ORDER BY timestamp, fill_id
        """, conn)

    if not fills.empty:

        fills["timestamp"] = pd.to_datetime(
            fills["timestamp"],
            utc=True,
            format="mixed"
        )

    return fills


# ====================================
# RECONSTRUCT POSITION QUANTITIES
# ====================================

def reconstruct_positions(fills):

    if fills.empty:
        return pd.Series(dtype=float)

    df = fills.copy()

    df["signed_quantity"] = df["quantity"].where(
        df["side"].isin(["buy", "buy_to_cover"]),
        -df["quantity"]
    )

    quantities = (
        df.groupby("symbol")["signed_quantity"]
        .sum()
    )

    return quantities[quantities.abs() > 1e-8]


# ====================================
# POSITION RECONCILIATION
# ====================================

def reconcile_positions(fills, client):

    expected = reconstruct_positions(fills)

    actual_positions = client.get_all_positions()

    actual = {}

    for position in actual_positions:

        quantity = abs(float(position.qty))

        side = getattr(
            position.side,
            "value",
            position.side
        )

        if side == "short":
            quantity = -quantity

        actual[position.symbol] = quantity

    symbols = set(expected.index) | set(actual)

    for symbol in symbols:

        expected_qty = float(expected.get(symbol, 0))
        actual_qty = float(actual.get(symbol, 0))

        if abs(expected_qty - actual_qty) > 1e-8:

            raise RuntimeError(
                f"Position mismatch for {symbol}: "
                f"Journal={expected_qty}, "
                f"Broker={actual_qty}"
            )

    return True


# ====================================
# PERSISTENT STRATEGY STATE
# ====================================

def save_state(key, value):

    initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO trade_state (key, value)
            VALUES (?, ?)
            ON CONFLICT(key)
            DO UPDATE SET value = excluded.value
        """, (key, str(value)))


def load_state(key):

    initialize_database()

    with sqlite3.connect(DB_PATH) as conn:

        result = conn.execute("""
            SELECT value
            FROM trade_state
            WHERE key = ?
        """, (key,)).fetchone()

    return result[0] if result else None


# ====================================
# STRATEGY P&L
# ====================================

def calculate_journal_pnl(fills, client):

    reconcile_positions(fills, client)

    if fills.empty:

        return {
            "total_fills": 0,
            "option_cash_flow": 0.0,
            "stock_cash_flow": 0.0,
            "option_market_value": 0.0,
            "stock_market_value": 0.0,
            "option_pnl": 0.0,
            "hedge_pnl": 0.0,
            "total_pnl": 0.0
        }

    option_fills = fills[
        fills["multiplier"] == 100
    ]

    stock_fills = fills[
        fills["symbol"] == "SPY"
    ]

    option_cash_flow = option_fills["cash_flow"].sum()
    stock_cash_flow = stock_fills["cash_flow"].sum()

    option_market_value = 0.0
    stock_market_value = 0.0

    positions = client.get_all_positions()

    for position in positions:

        quantity = abs(float(position.qty))

        side = getattr(
            position.side,
            "value",
            position.side
        )

        if side == "short":
            quantity = -quantity

        multiplier = get_multiplier(position.symbol)

        market_value = (
            quantity
            * float(position.current_price)
            * multiplier
        )

        if multiplier == 100:

            option_market_value += market_value

        else:

            stock_market_value += market_value

    option_pnl = (
        option_cash_flow
        + option_market_value
    )

    hedge_pnl = (
        stock_cash_flow
        + stock_market_value
    )

    total_pnl = option_pnl + hedge_pnl

    return {
        "total_fills": len(fills),
        "option_cash_flow": option_cash_flow,
        "stock_cash_flow": stock_cash_flow,
        "option_market_value": option_market_value,
        "stock_market_value": stock_market_value,
        "option_pnl": option_pnl,
        "hedge_pnl": hedge_pnl,
        "total_pnl": total_pnl
    }


# ====================================
# JOURNAL REPORT
# ====================================

def report_trading_journal():

    client = get_paper_client()

    inserted = sync_fills()

    fills = load_fills()

    print("\n====== TRADING JOURNAL ======")

    print(f"New Fills: {inserted}")
    print(f"Total Recorded Fills: {len(fills)}")

    if not fills.empty:

        print(
            fills[[
                "timestamp",
                "symbol",
                "side",
                "quantity",
                "price",
                "cash_flow"
            ]]
            .round(4)
            .to_string(index=False)
        )

    print("\n====== POSITION RECONCILIATION ======")

    reconcile_positions(fills, client)

    print("Journal vs Broker Positions: PASS")

    pnl = calculate_journal_pnl(
        fills,
        client
    )

    print("\n====== STRATEGY P&L ======")

    for key, value in pnl.items():

        label = key.replace("_", " ").title()

        if key == "total_fills":
            print(f"{label}: {value}")
        else:
            print(f"{label}: ${value:+,.2f}")

    return pnl


if __name__ == "__main__":

    report_trading_journal()
