
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.historical.historical_exit_fallback import (
    extend_history
)


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

INITIAL_CAPITAL = 100_000

CONTRACT_MULTIPLIER = 100

MIN_VOL_EDGE = 0.05

STOCK_COST_BPS = 1.5

OPTION_COST_PER_SHARE = 0.05

OPTION_COMMISSION = 0.65

DIRECTIONS = ["Short", "Long"]


# ====================================
# LOAD DATA
# ====================================

def load_data():

    df = pd.read_csv(
        BASE_DIR /
        "historical_options_analyzed.csv"
    )

    for column in [
        "date",
        "forecast_date",
        "entry_date",
        "exit_date",
        "expiration"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        )

    return df.sort_values(
        ["forecast_date", "date"]
    ).reset_index(drop=True)


# ====================================
# EXECUTION COSTS
# ====================================

def stock_execution_cost(shares, price):

    notional = abs(shares) * price

    return (
        notional
        * STOCK_COST_BPS
        / 10000
    )


def option_execution_cost():

    return (
        2 * CONTRACT_MULTIPLIER
        * OPTION_COST_PER_SHARE

        + 2 * OPTION_COMMISSION
    )


# ====================================
# POSITION VALIDATION
# ====================================

def valid_price(price):

    return (
        np.isfinite(price)
        and price > 0
    )


def valid_exit_price(price):

    return (
        np.isfinite(price)
        and price >= 0
    )


# ====================================
# HEDGE TARGET
# ====================================

def get_hedge_target(row, direction):

    short_delta = row["short_delta"]

    if not np.isfinite(short_delta):
        return None

    if direction == "Short":

        option_delta = short_delta

    else:

        option_delta = -short_delta

    return int(
        np.rint(-option_delta)
    )


# ====================================
# INDIVIDUAL TRADE SIMULATION
# ====================================

def simulate_trade(history, direction, hedge_policy="Daily"):

    policies = {"Unhedged", "Static", "Daily", "Weekly",
                "Threshold 5", "Threshold 10", "Threshold 15", "Threshold 20"}
    if hedge_policy not in policies:
        raise ValueError(f"Unknown hedge policy: {hedge_policy}")

    history = history.sort_values(
        "date"
    ).reset_index(drop=True)

    # First session's close generates signal.
    # Execution occurs at next session's open.

    if len(history) < 3:

        return None, [], "Insufficient history"

    signal = history.iloc[0]

    entry = history.iloc[1]

    exit_date = signal["exit_date"]

    if entry["date"] >= exit_date:

        return None, [], "Invalid holding period"

    if not all([

        valid_price(entry["stock_open"]),

        valid_price(entry["call_open"]),

        valid_price(entry["put_open"])

    ]):

        return None, [], "Missing execution price"

    position_sign = (
        -1 if direction == "Short" else 1
    )

    entry_premium = (

        entry["call_open"]

        + entry["put_open"]

    ) * CONTRACT_MULTIPLIER

    entry_option_cost = (
        option_execution_cost()
    )

    option_cash_flow = (

        -position_sign * entry_premium

    )

    hedge_shares = get_hedge_target(
        signal,
        direction
    )

    if hedge_shares is None:

        return None, [], "Invalid initial hedge"

    if hedge_policy == "Unhedged":
        hedge_shares = 0

    initial_hedge_shares = hedge_shares

    initial_stock_cost = stock_execution_cost(
        hedge_shares,
        entry["stock_open"]
    )

    hedge_cash_flow = (

        -hedge_shares * entry["stock_open"]

    )

    total_stock_cost = initial_stock_cost

    total_option_cost = entry_option_cost

    hedge_turnover = abs(hedge_shares)

    rebalances = 0
    missed_rebalances = 0

    daily_records = []

    daily_records.append({
        "trade_id": signal["trade_id"],
        "direction": direction,
        "date": signal["date"],
        "stock_price": signal["stock_close"],
        "option_pnl": 0.0,
        "hedge_pnl": 0.0,
        "total_pnl": 0.0,
        "hedge_shares": 0,
        "stock_cost": 0.0,
        "option_cost": 0.0,
        "complete_mark": True,
        "pre_entry": True
    })

    # ====================================
    # DAILY POSITION MONITORING
    # ====================================

    for i in range(1, len(history)):

        row = history.iloc[i]

        previous = history.iloc[i - 1]

        date = row["date"]

        S = row["stock_close"]

        is_exit = date == exit_date

        # Rebalance at today's open using
        # only yesterday's closing Greeks.

        if i > 1 and (
            hedge_policy == "Daily"
            or hedge_policy.startswith("Threshold ")
            or (hedge_policy == "Weekly" and (i - 1) % 5 == 0)
        ):

            target = get_hedge_target(
                previous,
                direction
            )

            if (
                target is None
                or not valid_price(
                    row["stock_open"]
                )
            ):

                missed_rebalances += 1

            else:

                shares_to_trade = (
                    target - hedge_shares
                )

                threshold = (int(hedge_policy.split()[-1])
                             if hedge_policy.startswith("Threshold ") else 0)
                # Threshold applies to lagged, unrounded net delta.
                option_delta = previous["short_delta"] * (1 if direction == "Short" else -1)
                if shares_to_trade != 0 and abs(option_delta + hedge_shares) >= threshold:

                    execution_price = (
                        row["stock_open"]
                    )

                    cost = stock_execution_cost(
                        shares_to_trade,
                        execution_price
                    )

                    hedge_cash_flow -= (

                        shares_to_trade
                        * execution_price

                    )

                    total_stock_cost += cost

                    hedge_shares = target

                    hedge_turnover += abs(
                        shares_to_trade
                    )

                    rebalances += 1

        # Closing option valuation.

        complete_mark = (

            valid_exit_price(
                row["call_close"]
            )

            and valid_exit_price(
                row["put_close"]
            )

        )

        if complete_mark:

            option_value = (

                position_sign

                * (
                    row["call_close"]
                    + row["put_close"]
                )

                * CONTRACT_MULTIPLIER

            )

            option_pnl = (
                option_cash_flow
                + option_value
            )

        else:

            option_pnl = np.nan

        hedge_pnl = (

            hedge_cash_flow

            + hedge_shares * S

        )

        total_pnl = (

            option_pnl

            + hedge_pnl

            - total_option_cost

            - total_stock_cost

        )

        daily_records.append({

            "trade_id": signal["trade_id"],

            "direction": direction,

            "date": date,

            "stock_price": S,

            "option_pnl": option_pnl,

            "hedge_pnl": hedge_pnl,

            "total_pnl": total_pnl,

            "hedge_shares": hedge_shares,
            "intraday_hedge_shares": hedge_shares,

            "stock_cost": total_stock_cost,

            "option_cost": total_option_cost,

            "complete_mark": complete_mark,

            "stock_open": row["stock_open"],

            "call_close": row["call_close"],
            "put_close": row["put_close"],

            "call_iv": row["call_iv"],
            "put_iv": row["put_iv"],

            "call_hedge_iv": row["call_hedge_iv"],
            "put_hedge_iv": row["put_hedge_iv"],

            "short_delta": row["short_delta"],
            "short_gamma": row["short_gamma"],
            "short_vega": row["short_vega"],
            "short_theta": row["short_theta"],

            "call_vega": row["call_vega"],
            "put_vega": row["put_vega"],

            "hedge_iv_source": row["hedge_iv_source"],

            "pre_entry": False,

        })

        # ====================================
        # EXIT
        # ====================================

        if is_exit:

            exit_stock_cost = stock_execution_cost(
                hedge_shares,
                S
            )

            total_stock_cost += exit_stock_cost

            hedge_turnover += abs(hedge_shares)

            final_hedge_pnl = (

                hedge_cash_flow

                + hedge_shares * S

            )

            settlement = (

                row["remaining_dte"] == 0

            )

            # At expiration, intrinsic value
            # is treated as cash-equivalent
            # settlement in this prototype.

            if not settlement:

                total_option_cost += (
                    option_execution_cost()
                )

            total_cost = (

                total_stock_cost

                + total_option_cost

            )

            result = {

                "trade_id": signal["trade_id"],

                "direction": direction,

                "forecast_date":
                    signal["forecast_date"],

                "signal_date": signal["date"],

                "entry_date": entry["date"],

                "exit_date": date,

                "expiration":
                    signal["expiration"],

                "strike": signal["strike"],

                "forecast_volatility":
                    signal["forecast_volatility"],

                "signal_iv":
                    signal["straddle_iv"],

                "signal_edge":
                    signal["straddle_iv_edge"],

                "entry_premium":
                    entry_premium,

                "initial_hedge_shares":
                    initial_hedge_shares,

                "hedge_pnl":
                    final_hedge_pnl,

                "stock_cost":
                    total_stock_cost,

                "option_cost":
                    total_option_cost,

                "total_cost":
                    total_cost,

                "rebalances":
                    rebalances,

                "missed_rebalances":
                    missed_rebalances,

                "hedge_turnover":
                    hedge_turnover,

                "holding_sessions":
                    i,

                "settlement":
                    settlement,

                "scheduled_exit_date": signal.get(
                    "scheduled_exit_date",
                    signal["exit_date"]
                ),

                "fallback_exit": bool(
                    signal.get("fallback_exit", False)
                ),

            }

            if not complete_mark:

                result.update({

                    "status":
                        "UNRESOLVED EXIT",

                    "exit_premium":
                        np.nan,

                    "option_pnl":
                        np.nan,

                    "unhedged_pnl":
                        np.nan,

                    "net_pnl":
                        np.nan,

                    "return_on_premium":
                        np.nan

                })

                return (
                    result,
                    daily_records,
                    None
                )

            exit_premium = (

                row["call_close"]

                + row["put_close"]

            ) * CONTRACT_MULTIPLIER

            final_option_pnl = (

                position_sign

                * (
                    exit_premium
                    - entry_premium
                )

            )

            net_pnl = (

                final_option_pnl

                + final_hedge_pnl

                - total_cost

            )

            result.update({

                "status": "CLOSED",

                "exit_premium":
                    exit_premium,

                "option_pnl":
                    final_option_pnl,

                "unhedged_pnl":
                    final_option_pnl
                    - total_option_cost,

                "net_pnl":
                    net_pnl,

                "return_on_premium":
                    net_pnl / entry_premium

            })

            daily_records[-1].update({

                "total_pnl": net_pnl,

                "hedge_shares": 0,

                "stock_cost":
                    total_stock_cost,

                "option_cost":
                    total_option_cost

            })

            return (
                result,
                daily_records,
                None
            )

    raise RuntimeError(
        "Scheduled exit session missing."
    )


# ====================================
# STRATEGY BACKTEST
# ====================================

def run_strategy(df, direction):

    trades = []
    daily_records = []
    audit = []

    next_available_date = None

    groups = df.groupby(
        "trade_id",
        sort=False
    )

    for trade_id, history in groups:

        history = history.sort_values(
            "date"
        )

        signal = history.iloc[0]

        if not bool(signal["valid_iv"]):
            continue

        edge = signal["straddle_iv_edge"]

        if direction == "Short":

            qualifies = edge >= MIN_VOL_EDGE

        else:

            qualifies = edge <= -MIN_VOL_EDGE

        if not qualifies:
            continue

        if (

            next_available_date is not None

            and signal["date"]
            < next_available_date

        ):

            audit.append({

                "trade_id": trade_id,

                "direction": direction,

                "signal_date": signal["date"],

                "reason":
                    "Existing position"

            })

            continue

        # Check that the simulated entry is possible
        # before downloading additional exit data.

        if len(history) >= 3:

            execution = history.iloc[1]

            entry_possible = all([

                valid_price(execution["stock_open"]),

                valid_price(execution["call_open"]),

                valid_price(execution["put_open"])
            ])

            if entry_possible:

                try:

                    history = extend_history(
                        history,
                        data_cutoff=df["date"].max()
                    )

                except Exception as error:

                    print(
                        f"Fallback download failed: "
                        f"{error}"
                    )
        
        result, records, error = simulate_trade(
            history,
            direction
        )

        if result is None:

            audit.append({

                "trade_id": trade_id,

                "direction": direction,

                "signal_date": signal["date"],

                "reason": error

            })

            continue

        trades.append(result)

        daily_records.extend(records)

        print(

            f"{direction} | "

            f"{result['entry_date'].date()} | "

            f"Edge: "
            f"{edge * 100:+.2f} pts | "

            f"P&L: "
            f"${result['net_pnl']:+,.2f} | "

            f"{result['status']}"

        )

        next_available_date = result["exit_date"]

        if result["status"] != "CLOSED":

            print(

                "WARNING: Unresolved exit. "

                "Halting strategy to avoid "

                "assuming the position is closed."

            )

            break

    return (

        pd.DataFrame(trades),

        pd.DataFrame(daily_records),

        pd.DataFrame(audit)

    )


# ====================================
# PERFORMANCE EVALUATION
# ====================================

def summarize_performance(trades, direction):

    if trades.empty:

        return {
            "Strategy": direction,
            "Entered Trades": 0
        }

    closed = trades.loc[

        trades["status"] == "CLOSED"

    ].copy()

    unresolved = len(trades) - len(closed)

    if closed.empty:

        return {

            "Strategy": direction,

            "Entered Trades": len(trades),

            "Closed Trades": 0,

            "Unresolved Trades": unresolved

        }

    pnl = closed["net_pnl"].to_numpy()

    positive = pnl[pnl > 0]
    negative = pnl[pnl < 0]

    equity = np.concatenate([

        [INITIAL_CAPITAL],

        INITIAL_CAPITAL + np.cumsum(pnl)

    ])

    peak = np.maximum.accumulate(equity)

    drawdown = equity / peak - 1

    tail_count = max(

        1,

        int(np.ceil(len(pnl) * 0.05))

    )

    profit_factor = (

        positive.sum() / abs(negative.sum())

        if len(negative) > 0

        else np.inf

    )

    return {

        "Strategy": direction,

        "Entered Trades": len(trades),

        "Closed Trades": len(closed),

        "Unresolved Trades": unresolved,

        "Option P&L":
            closed["option_pnl"].sum(),

        "Hedge P&L":
            closed["hedge_pnl"].sum(),

        "Total Costs":
            closed["total_cost"].sum(),

        "Unhedged Net P&L":
            closed["unhedged_pnl"].sum(),

        "Delta-Hedged Net P&L":
            pnl.sum(),

        "Mean Trade P&L":
            pnl.mean(),

        "Median Trade P&L":
            np.median(pnl),

        "Win Rate (%)":
            np.mean(pnl > 0) * 100,

        "Best Trade":
            pnl.max(),

        "Worst Trade":
            pnl.min(),

        "CVaR 5% ($)":
            np.sort(pnl)[:tail_count].mean(),

        "Profit Factor":
            profit_factor,

        "Closed Trade Return (%)":
            pnl.sum() / INITIAL_CAPITAL * 100,

        "Closed Trade Drawdown (%)":
            drawdown.min() * 100,

        "Missed Rebalances":
            closed["missed_rebalances"].sum()

    }


# ====================================
# MAIN REPORT
# ====================================

def main():

    df = load_data()

    all_trades = []
    all_daily = []
    all_audits = []

    summaries = []

    for direction in DIRECTIONS:

        print(
            f"\n====== {direction.upper()} "
            "VOLATILITY BACKTEST ======"
        )

        trades, daily, audit = run_strategy(
            df,
            direction
        )

        summaries.append(
            summarize_performance(
                trades,
                direction
            )
        )

        all_trades.append(trades)
        all_daily.append(daily)
        all_audits.append(audit)

    summary = pd.DataFrame(summaries)

    trades = pd.concat(
        all_trades,
        ignore_index=True
    )

    daily = pd.concat(
        all_daily,
        ignore_index=True
    )

    audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    print(
        "\n====== STRATEGY PERFORMANCE ======"
    )

    print(
        summary.round(4).T.to_string()
    )

    if not trades.empty:

        print(
            "\n====== INDIVIDUAL TRADE RESULTS ======"
        )

        columns = [

            "direction",
            "signal_date",
            "entry_date",
            "exit_date",
            "entry_premium",
            "option_pnl",
            "hedge_pnl",
            "total_cost",
            "net_pnl",
            "status"

        ]

        print(

            trades[columns]

            .round(2)

            .to_string(index=False)

        )

    if not audit.empty:

        print(
            "\n====== SKIPPED SIGNALS ======"
        )

        print(

            audit.groupby(
                ["direction", "reason"]
            )

            .size()

            .to_string()

        )

    outputs = {

        "historical_backtest_summary":
            summary,

        "historical_backtest_trades":
            trades,

        "historical_backtest_daily":
            daily,

        "historical_backtest_audit":
            audit

    }

    for name, output in outputs.items():

        output.to_csv(

            BASE_DIR / f"{name}.csv",

            index=False

        )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
