
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

CONTRACT_MULTIPLIER = 100

COMPONENTS = [
    "delta_pnl",
    "gamma_pnl",
    "theta_pnl",
    "vega_pnl",
    "execution_pnl",
    "residual_pnl",
    "unattributed_pnl"
]


# ====================================
# LOAD DATA
# ====================================

def load_data():

    daily = pd.read_csv(
        BASE_DIR /
        "historical_backtest_daily.csv"
    )

    trades = pd.read_csv(
        BASE_DIR /
        "historical_backtest_trades.csv"
    )

    daily["date"] = pd.to_datetime(
        daily["date"]
    )

    for column in [
        "signal_date",
        "entry_date",
        "exit_date"
    ]:

        trades[column] = pd.to_datetime(
            trades[column]
        )

    return daily, trades


# ====================================
# INDIVIDUAL TRADE ATTRIBUTION
# ====================================

def attribute_trade(history, trade):

    history = history.sort_values(
        "date"
    ).reset_index(drop=True)

    direction = trade["direction"]

    position_sign = (
        1 if direction == "Short" else -1
    )

    rows = []

    previous_mark = None

    for i, row in history.iterrows():

        if bool(row["pre_entry"]):

            previous_mark = row
            continue

        # Missing option marks cannot produce
        # reliable daily option P&L attribution.

        if not np.isfinite(row["total_pnl"]):
            continue

        if previous_mark is None:

            previous_mark = row
            continue

        actual_change = (
            row["total_pnl"]
            - previous_mark["total_pnl"]
        )

        execution_pnl = -(
            row["stock_cost"]
            - previous_mark["stock_cost"]
            + row["option_cost"]
            - previous_mark["option_cost"]
        )

        days_elapsed = (
            row["date"]
            - previous_mark["date"]
        ).days

        stock_change = (
            row["stock_price"]
            - previous_mark["stock_price"]
        )

        # Entry-day P&L contains the difference
        # between opening execution prices
        # and closing valuations.

        # Do not attribute that movement using
        # pre-entry closing Greeks.

        entry_day = bool(
            previous_mark["pre_entry"]
        )

        required = [
            previous_mark["short_delta"],
            previous_mark["short_gamma"],
            previous_mark["short_theta"],
            previous_mark["call_vega"],
            previous_mark["put_vega"],
            previous_mark["call_hedge_iv"],
            previous_mark["put_hedge_iv"],
            row["call_hedge_iv"],
            row["put_hedge_iv"]
        ]

        valid_greeks = all(
            np.isfinite(x)
            for x in required
        )

        # Only attribute adjacent daily marks.
        # Multiple-session gaps have unknown
        # intermediate option exposures.

        adjacent = (
            i > 0
            and history.iloc[i - 1]["date"]
            == previous_mark["date"]
        )

        valid_attribution = (
            not entry_day
            and valid_greeks
            and adjacent
        )

        delta_pnl = 0.0
        gamma_pnl = 0.0
        theta_pnl = 0.0
        vega_pnl = 0.0
        residual_pnl = 0.0
        unattributed_pnl = 0.0

        if valid_attribution:

            # ====================================
            # DELTA ATTRIBUTION
            # ====================================

            option_delta = (
                position_sign
                * previous_mark["short_delta"]
            )

            # Account for the morning hedge
            # rebalance rather than assuming
            # yesterday's hedge stays unchanged.

            overnight_move = (
                row["stock_open"]
                - previous_mark["stock_price"]
            )

            intraday_move = (
                row["stock_price"]
                - row["stock_open"]
            )

            previous_hedge = (
                previous_mark["hedge_shares"]
            )

            current_hedge = row["hedge_shares"]

            # The backtest reports zero ending
            # hedge shares on the liquidation day.
            # Infer the actual intraday target
            # from the previous closing Greeks.

            if row["date"] == trade["exit_date"]:

                current_hedge = int(
                    np.rint(-option_delta)
                )

            delta_pnl = (

                option_delta * stock_change

                + previous_hedge
                * overnight_move

                + current_hedge
                * intraday_move
            )

            # ====================================
            # GAMMA ATTRIBUTION
            # ====================================

            gamma = (
                position_sign
                * previous_mark["short_gamma"]
            )

            gamma_pnl = (
                0.5
                * gamma
                * stock_change ** 2
            )

            # ====================================
            # THETA ATTRIBUTION
            # ====================================

            theta = (
                position_sign
                * previous_mark["short_theta"]
            )

            theta_pnl = (
                theta * days_elapsed
            )

            # ====================================
            # VEGA ATTRIBUTION
            # ====================================

            call_iv_change = (

                row["call_hedge_iv"]

                - previous_mark["call_hedge_iv"]

            ) * 100

            put_iv_change = (

                row["put_hedge_iv"]

                - previous_mark["put_hedge_iv"]

            ) * 100

            vega_pnl = (

                -position_sign
                * CONTRACT_MULTIPLIER
                * (

                    previous_mark["call_vega"]
                    * call_iv_change

                    + previous_mark["put_vega"]
                    * put_iv_change
                )
            )

            explained = (

                delta_pnl
                + gamma_pnl
                + theta_pnl
                + vega_pnl
                + execution_pnl
            )

            residual_pnl = (
                actual_change - explained
            )

        else:

            # Preserve the observed P&L even
            # when a reliable decomposition
            # is unavailable.

            unattributed_pnl = (
                actual_change
                - execution_pnl
            )

        rows.append({

            "trade_id": trade["trade_id"],

            "direction": direction,

            "date": row["date"],

            "days_elapsed": days_elapsed,

            "stock_change": stock_change,

            "actual_pnl": actual_change,

            "delta_pnl": delta_pnl,

            "gamma_pnl": gamma_pnl,

            "theta_pnl": theta_pnl,

            "vega_pnl": vega_pnl,

            "execution_pnl": execution_pnl,

            "residual_pnl": residual_pnl,

            "unattributed_pnl":
                unattributed_pnl,

            "valid_attribution":
                valid_attribution,

            "entry_day": entry_day,

            "hedge_iv_source":
                row["hedge_iv_source"]
        })

        previous_mark = row

    return pd.DataFrame(rows)


# ====================================
# ALL TRADES
# ====================================

def attribute_all_trades(daily, trades):

    outputs = []

    closed = trades.loc[
        trades["status"] == "CLOSED"
    ]

    for _, trade in closed.iterrows():

        history = daily.loc[

            (daily["trade_id"] == trade["trade_id"])

            & (

                daily["direction"]
                == trade["direction"]
            )
        ].copy()

        if history.empty:
            continue

        attribution = attribute_trade(
            history,
            trade
        )

        outputs.append(attribution)

    if not outputs:

        raise RuntimeError(
            "No attributable trades found."
        )

    return pd.concat(
        outputs,
        ignore_index=True
    )


# ====================================
# TRADE-LEVEL SUMMARY
# ====================================

def summarize_trades(attribution, trades):

    summary = (

        attribution.groupby(
            ["direction", "trade_id"]
        )

        [["actual_pnl"] + COMPONENTS]

        .sum()

        .reset_index()
    )

    coverage = (

        attribution.groupby(
            ["direction", "trade_id"]
        )

        ["valid_attribution"]

        .mean()

        .rename("attribution_coverage")

        .reset_index()
    )

    summary = summary.merge(
        coverage,
        on=["direction", "trade_id"]
    )

    summary = summary.merge(

        trades[[
            "direction",
            "trade_id",
            "entry_date",
            "exit_date",
            "net_pnl"
        ]],

        on=["direction", "trade_id"],

        how="left"
    )

    summary["reconstructed_pnl"] = (
        summary[COMPONENTS].sum(axis=1)
    )

    summary["accounting_error"] = (

        summary["actual_pnl"]

        - summary["reconstructed_pnl"]
    )

    summary["trade_reconciliation_error"] = (

        summary["actual_pnl"]

        - summary["net_pnl"]
    )

    return summary


# ====================================
# STRATEGY-LEVEL SUMMARY
# ====================================

def summarize_strategies(trade_summary):

    return (

        trade_summary.groupby("direction")

        [[
            "actual_pnl",
            *COMPONENTS,
            "reconstructed_pnl",
            "accounting_error",
            "trade_reconciliation_error"
        ]]

        .sum()

        .reset_index()
    )


# ====================================
# MAIN REPORT
# ====================================

def main():

    daily, trades = load_data()

    attribution = attribute_all_trades(
        daily,
        trades
    )

    trade_summary = summarize_trades(
        attribution,
        trades
    )

    strategy_summary = summarize_strategies(
        trade_summary
    )

    print(
        "\n====== STRATEGY P&L ATTRIBUTION ======"
    )

    print(

        strategy_summary

        .round(4)

        .to_string(index=False)
    )

    print(
        "\n====== INDIVIDUAL TRADE ATTRIBUTION ======"
    )

    print(

        trade_summary[[

            "direction",
            "trade_id",
            "actual_pnl",
            *COMPONENTS,
            "attribution_coverage",
            "trade_reconciliation_error"

        ]]

        .round(4)

        .to_string(index=False)
    )

    print(
        "\n====== ATTRIBUTION QUALITY ======"
    )

    print(

        f"Attributable intervals: "

        f"{attribution['valid_attribution'].sum()}"

        f"/{len(attribution)}"
    )

    print(

        f"Attribution coverage: "

        f"{attribution['valid_attribution'].mean():.2%}"
    )

    print(

        f"Maximum accounting error: "

        f"${trade_summary['accounting_error'].abs().max():.8f}"
    )

    print(

        f"Maximum trade reconciliation error: "

        f"${trade_summary['trade_reconciliation_error'].abs().max():.8f}"
    )

    valid = attribution.loc[
        attribution["valid_attribution"]
    ]

    print(

        f"Mean absolute Greek residual: "

        f"${valid['residual_pnl'].abs().mean():.2f}"
    )

    attribution.to_csv(

        BASE_DIR /
        "historical_daily_attribution.csv",

        index=False
    )

    trade_summary.to_csv(

        BASE_DIR /
        "historical_trade_attribution.csv",

        index=False
    )

    strategy_summary.to_csv(

        BASE_DIR /
        "historical_strategy_attribution.csv",

        index=False
    )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
