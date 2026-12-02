
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.historical.historical_options_backtest import (
    load_data,
    simulate_trade,
    summarize_performance,
    valid_price,
    MIN_VOL_EDGE,
    INITIAL_CAPITAL
)

from equity_derivatives.historical.historical_exit_fallback import (
    extend_history
)


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

STRATEGIES = {

    "Unconditional Short": {
        "direction": "Short",
        "selective": False
    },

    "GJR Short": {
        "direction": "Short",
        "selective": True
    },

    "Unconditional Long": {
        "direction": "Long",
        "selective": False
    },

    "GJR Long": {
        "direction": "Long",
        "selective": True
    }
}


# ====================================
# ENTRY VALIDATION
# ====================================

def qualifies_for_entry(
    signal,
    direction,
    selective
):

    if not bool(signal["valid_iv"]):
        return False

    if not selective:
        return True

    edge = signal["straddle_iv_edge"]

    if direction == "Short":

        return edge >= MIN_VOL_EDGE

    return edge <= -MIN_VOL_EDGE


def execution_available(history):

    if len(history) < 3:
        return False

    execution = history.iloc[1]

    return all([

        valid_price(execution["stock_open"]),

        valid_price(execution["call_open"]),

        valid_price(execution["put_open"])

    ])


# ====================================
# SIMULATE ALL CANDIDATE POSITIONS
# ====================================

def simulate_all_candidates(df):

    results = []
    audit = []

    cutoff = df["date"].max()

    groups = df.groupby(
        "trade_id",
        sort=False
    )

    total = groups.ngroups

    for count, (trade_id, history) in enumerate(
        groups,
        start=1
    ):

        history = history.sort_values(
            "date"
        ).reset_index(drop=True)

        signal = history.iloc[0]

        if count % 50 == 0:

            print(
                f"Simulating candidates: "
                f"{count}/{total}",
                flush=True
            )

        if not bool(signal["valid_iv"]):

            audit.append({
                "trade_id": trade_id,
                "reason": "Invalid signal IV"
            })

            continue

        if not execution_available(history):

            audit.append({
                "trade_id": trade_id,
                "reason": "Missing execution price"
            })

            continue

        try:

            history = extend_history(
                history,
                data_cutoff=cutoff
            )

        except Exception as error:

            audit.append({
                "trade_id": trade_id,
                "reason": (
                    f"Fallback error: {error}"
                )
            })

        # Simulate each direction once.
        # Reuse these results for all comparisons.

        for direction in ["Short", "Long"]:

            result, _, error = simulate_trade(
                history,
                direction
            )

            if result is None:

                audit.append({

                    "trade_id": trade_id,

                    "direction": direction,

                    "reason": error
                })

                continue

            result["selective_signal"] = (
                qualifies_for_entry(
                    signal,
                    direction,
                    selective=True
                )
            )

            results.append(result)

    return (
        pd.DataFrame(results),
        pd.DataFrame(audit)
    )


# ====================================
# NON-OVERLAPPING TRADE SELECTION
# ====================================

def select_non_overlapping(trades):

    trades = trades.sort_values(
        "signal_date"
    )

    selected = []

    next_available_date = None

    for _, trade in trades.iterrows():

        if (

            next_available_date is not None

            and trade["signal_date"]
            < next_available_date

        ):

            continue

        selected.append(
            trade.to_dict()
        )

        # Cannot assume unresolved positions
        # have been successfully liquidated.

        if trade["status"] != "CLOSED":

            break

        next_available_date = (
            trade["exit_date"]
        )

    return pd.DataFrame(
        selected,
        columns=trades.columns
    )


# ====================================
# INDEPENDENT SIGNAL METRICS
# ====================================

def summarize_independent(
    trades,
    strategy
):

    if trades.empty:

        return {
            "Strategy": strategy,
            "Signals": 0
        }

    closed = trades.loc[
        trades["status"] == "CLOSED"
    ]

    n = len(closed)

    if n == 0:

        return {
            "Strategy": strategy,
            "Signals": len(trades),
            "Closed Signals": 0,
            "Unresolved Signals": len(trades)
        }

    pnl = closed["net_pnl"].to_numpy()

    tail_count = max(
        1,
        int(np.ceil(n * 0.05))
    )

    positive = pnl[pnl > 0]
    negative = pnl[pnl < 0]

    std = (
        pnl.std(ddof=1)
        if n > 1
        else np.nan
    )

    return {

        "Strategy": strategy,

        "Signals": len(trades),

        "Closed Signals": n,

        "Unresolved Signals":
            len(trades) - n,

        "Mean P&L":
            pnl.mean(),

        "Median P&L":
            np.median(pnl),

        "Win Rate (%)":
            np.mean(pnl > 0) * 100,

        "Mean Option P&L":
            closed["option_pnl"].mean(),

        "Mean Hedge P&L":
            closed["hedge_pnl"].mean(),

        "Mean Costs":
            closed["total_cost"].mean(),

        "Mean Unhedged P&L":
            closed["unhedged_pnl"].mean(),

        "Best P&L":
            pnl.max(),

        "Worst P&L":
            pnl.min(),

        "CVaR 5% ($)":
            np.sort(pnl)[:tail_count].mean(),

        "P&L Standard Deviation":
            std,

        "P&L-to-Risk Ratio":
            pnl.mean() / std
            if np.isfinite(std) and std > 0
            else np.nan,

        "Profit Factor":
            positive.sum() / abs(negative.sum())
            if len(negative) > 0
            else np.inf
    }


# ====================================
# STRATEGY COMPARISON
# ====================================

def compare_strategies(candidates):

    independent_rows = []
    portfolio_rows = []

    selected_trades = []

    for strategy, settings in STRATEGIES.items():

        direction = settings["direction"]

        selective = settings["selective"]

        subset = candidates.loc[
            candidates["direction"] == direction
        ].copy()

        if selective:

            subset = subset.loc[
                subset["selective_signal"]
            ]

        independent_rows.append(

            summarize_independent(
                subset,
                strategy
            )
        )

        portfolio = select_non_overlapping(
            subset
        )

        summary = summarize_performance(
            portfolio,
            direction
        )

        summary["Strategy"] = strategy

        portfolio_rows.append(summary)

        portfolio["Strategy"] = strategy

        selected_trades.append(portfolio)

    return (

        pd.DataFrame(independent_rows),

        pd.DataFrame(portfolio_rows),

        pd.concat(
            selected_trades,
            ignore_index=True
        )
    )


# ====================================
# SIGNAL EDGE ANALYSIS
# ====================================

def evaluate_edge_buckets(candidates):

    df = candidates.loc[
        candidates["status"] == "CLOSED"
    ].copy()

    # Positive directional edge means the
    # model supports the chosen direction.

    df["directional_edge"] = np.where(

        df["direction"] == "Short",

        df["signal_edge"],

        -df["signal_edge"]
    )

    df["edge_bucket"] = pd.cut(

        df["directional_edge"],

        bins=[
            -np.inf,
            -0.05,
            0,
            0.025,
            0.05,
            0.075,
            0.10,
            np.inf
        ],

        labels=[
            "Below -5 pts",
            "-5 to 0 pts",
            "0 to 2.5 pts",
            "2.5 to 5 pts",
            "5 to 7.5 pts",
            "7.5 to 10 pts",
            "Above 10 pts"
        ],

        right=False
    )

    return (

        df.groupby(
            ["direction", "edge_bucket"],
            observed=True
        )

        .agg(

            Observations=(
                "net_pnl", "size"
            ),

            Mean_PnL=(
                "net_pnl", "mean"
            ),

            Median_PnL=(
                "net_pnl", "median"
            ),

            Win_Rate=(
                "net_pnl",
                lambda x: (x > 0).mean() * 100
            ),

            Worst_PnL=(
                "net_pnl", "min"
            ),

            Mean_Entry_Premium=(
                "entry_premium", "mean"
            )
        )

        .reset_index()
    )


# ====================================
# INCREMENTAL MODEL VALUE
# ====================================

def evaluate_incremental_value(candidates):

    rows = []

    for direction in ["Short", "Long"]:

        subset = candidates.loc[
            (candidates["direction"] == direction)
            & (candidates["status"] == "CLOSED")
        ]

        selected = subset.loc[
            subset["selective_signal"]
        ]

        rejected = subset.loc[
            ~subset["selective_signal"]
        ]

        if selected.empty or rejected.empty:
            continue

        rows.append({

            "Direction": direction,

            "Selected Signals": len(selected),

            "Rejected Signals": len(rejected),

            "Selected Mean P&L":
                selected["net_pnl"].mean(),

            "Rejected Mean P&L":
                rejected["net_pnl"].mean(),

            "Unconditional Mean P&L":
                subset["net_pnl"].mean(),

            "Incremental Mean P&L":
                selected["net_pnl"].mean()
                - subset["net_pnl"].mean(),

            "Selected Win Rate (%)":
                (selected["net_pnl"] > 0).mean()
                * 100,

            "Rejected Win Rate (%)":
                (rejected["net_pnl"] > 0).mean()
                * 100
        })

    return pd.DataFrame(rows)


# ====================================
# MAIN REPORT
# ====================================

def main():

    df = load_data()

    candidates, audit = simulate_all_candidates(
        df
    )

    if candidates.empty:

        raise RuntimeError(
            "No candidate trades simulated."
        )

    independent, portfolio, trades = (
        compare_strategies(candidates)
    )

    buckets = evaluate_edge_buckets(
        candidates
    )

    incremental = evaluate_incremental_value(
        candidates
    )

    print(
        "\n====== INDEPENDENT SIGNAL PERFORMANCE ======"
    )

    print(

        independent.reindex(columns=[

            "Strategy",
            "Signals",
            "Closed Signals",
            "Unresolved Signals",
            "Mean P&L",
            "Median P&L",
            "Win Rate (%)",
            "CVaR 5% ($)",
            "P&L-to-Risk Ratio"
        ])

        .round(4)
        .to_string(index=False)
    )

    print(
        "\n====== NON-OVERLAPPING PORTFOLIO ======"
    )

    print(

        portfolio.reindex(columns=[

            "Strategy",
            "Entered Trades",
            "Closed Trades",
            "Unresolved Trades",
            "Delta-Hedged Net P&L",
            "Mean Trade P&L",
            "Win Rate (%)",
            "Closed Trade Return (%)",
            "Closed Trade Drawdown (%)"
        ])

        .round(4)
        .to_string(index=False)
    )

    print(
        "\n====== INCREMENTAL MODEL VALUE ======"
    )

    print(
        incremental.round(4)
        .to_string(index=False)
    )

    print(
        "\n====== VOLATILITY EDGE BUCKETS ======"
    )

    print(
        buckets.round(4)
        .to_string(index=False)
    )

    if not audit.empty:

        print(
            "\n====== DATA AND EXECUTION AUDIT ======"
        )

        print(
            audit["reason"]
            .value_counts()
            .to_string()
        )

    outputs = {

        "strategy_comparison_candidates":
            candidates,

        "strategy_comparison_independent":
            independent,

        "strategy_comparison_portfolio":
            portfolio,

        "strategy_comparison_trades":
            trades,

        "strategy_comparison_buckets":
            buckets,

        "strategy_comparison_incremental":
            incremental,

        "strategy_comparison_audit":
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
