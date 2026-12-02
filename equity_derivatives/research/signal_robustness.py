
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.research.alternative_signal_backtest import (
    select_non_overlapping,
    summarize_strategy
)


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

MODEL = "GJR-GARCH"

COST_BUFFERS = [
    0.00,
    0.01,
    0.02,
    0.03
]

ENTRY_OFFSETS = range(21)

DEFAULT_BUFFER = 0.01

VIX_THRESHOLD = 0.20

RECENT_START = pd.Timestamp("2023-12-01")


# ====================================
# LOAD DATA
# ====================================

def load_data():

    df = pd.read_csv(
        BASE_DIR /
        "alternative_historical_signals.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        )

    df = df.loc[
        (df["model"] == MODEL)
        & (df["horizon"] == 21)
    ].copy()

    df = df.sort_values(
        "forecast_date"
    ).reset_index(drop=True)

    df["always_short"] = True

    df["vix_only"] = (
        df["vix"] >= VIX_THRESHOLD
    )

    return df


# ====================================
# STRATEGY DEFINITIONS
# ====================================

STRATEGIES = {

    "Unconditional Short":
        "always_short",

    "VIX Above 20":
        "vix_only",

    "GJR Point":
        "short_point",

    "GJR Probability":
        "short_probability",

    "GJR Combined":
        "short_combined"
}


# ====================================
# VARIANCE PAYOFF
# ====================================

def calculate_short_payoff(
    selected,
    cost_buffer
):

    df = selected.copy()

    strike_vol = (
        df["vix"] - cost_buffer
    ).clip(lower=0)

    df["gross_variance_edge"] = (
        df["implied_variance"]
        - df["realized_variance"]
    )

    df["net_variance_edge"] = (
        strike_vol ** 2
        - df["realized_variance"]
    )

    df["normalized_edge"] = (
        df["net_variance_edge"]
        / df["implied_variance"]
    )

    return df


# ====================================
# BENCHMARK COMPARISON
# ====================================

def compare_benchmarks(df):

    periods = {

        "Full Sample": df,

        "Earlier History": df.loc[
            df["realization_date"]
            < RECENT_START
        ],

        "Recent Evaluation": df.loc[
            df["forecast_date"]
            >= RECENT_START
        ]
    }

    rows = []
    trade_records = []

    for period, group in periods.items():

        for strategy, column in (
            STRATEGIES.items()
        ):

            candidates = group.loc[
                group[column]
            ]

            selected = select_non_overlapping(
                candidates
            )

            selected = calculate_short_payoff(
                selected,
                DEFAULT_BUFFER
            )

            metrics = summarize_strategy(
                selected,
                len(group)
            )

            rows.append({

                "Period": period,

                "Strategy": strategy,

                **metrics
            })

            selected["Strategy"] = strategy
            selected["Period"] = period

            trade_records.append(selected)

    return (
        pd.DataFrame(rows),
        pd.concat(
            trade_records,
            ignore_index=True
        )
    )


# ====================================
# LEAVE-ONE-OUT ANALYSIS
# ====================================

def leave_one_out_analysis(trades):

    rows = []

    full_sample = trades.loc[
        trades["Period"] == "Full Sample"
    ]

    for strategy, group in (
        full_sample.groupby("Strategy")
    ):

        edge = group[
            "normalized_edge"
        ].to_numpy()

        n = len(edge)

        if n < 2:
            continue

        original_mean = edge.mean()

        leave_one_out = (
            edge.sum() - edge
        ) / (n - 1)

        rows.append({

            "Strategy": strategy,

            "Signals": n,

            "Original Mean (%)":
                original_mean * 100,

            "Without Best Trade (%)":
                leave_one_out.min() * 100,

            "Without Worst Trade (%)":
                leave_one_out.max() * 100,

            "Median Edge (%)":
                np.median(edge) * 100,

            "Positive LOO Samples (%)":
                np.mean(
                    leave_one_out > 0
                ) * 100
        })

    return pd.DataFrame(rows)


# ====================================
# ENTRY-DATE SENSITIVITY
# ====================================

def evaluate_entry_offsets(df):

    rows = []

    for offset in ENTRY_OFFSETS:

        shifted = df.iloc[offset:]

        for strategy, column in (
            STRATEGIES.items()
        ):

            candidates = shifted.loc[
                shifted[column]
            ]

            selected = select_non_overlapping(
                candidates
            )

            selected = calculate_short_payoff(
                selected,
                DEFAULT_BUFFER
            )

            metrics = summarize_strategy(
                selected,
                len(shifted)
            )

            rows.append({

                "Offset": offset,

                "Strategy": strategy,

                **metrics
            })

    return pd.DataFrame(rows)


def summarize_offsets(offsets):

    return (
        offsets.groupby("Strategy")
        .agg(

            Mean_Signals=(
                "Signals", "mean"
            ),

            Mean_Edge=(
                "Mean Normalized Edge (%)",
                "mean"
            ),

            Median_Edge=(
                "Mean Normalized Edge (%)",
                "median"
            ),

            Worst_Offset=(
                "Mean Normalized Edge (%)",
                "min"
            ),

            Best_Offset=(
                "Mean Normalized Edge (%)",
                "max"
            ),

            Positive_Offsets=(
                "Mean Normalized Edge (%)",
                lambda x: (x > 0).mean() * 100
            ),

            Worst_CVaR=(
                "CVaR 5% (%)",
                "min"
            )
        )
        .reset_index()
    )


# ====================================
# TRANSACTION COST SENSITIVITY
# ====================================

def evaluate_cost_sensitivity(df):

    rows = []

    for strategy, column in (
        STRATEGIES.items()
    ):

        candidates = df.loc[
            df[column]
        ]

        # Keep entry dates fixed to isolate
        # the impact of the cost assumption.

        selected = select_non_overlapping(
            candidates
        )

        for cost_buffer in COST_BUFFERS:

            adjusted = calculate_short_payoff(
                selected,
                cost_buffer
            )

            metrics = summarize_strategy(
                adjusted,
                len(df)
            )

            rows.append({

                "Strategy": strategy,

                "Cost Buffer (pts)":
                    cost_buffer * 100,

                **metrics
            })

    return pd.DataFrame(rows)


# ====================================
# MATCHED-DATE BENCHMARK
# ====================================

def evaluate_regime_matched_benchmark(df):

    rows = []

    for strategy in [

        "GJR Point",
        "GJR Combined"
    ]:

        column = STRATEGIES[strategy]

        selected = select_non_overlapping(
            df.loc[df[column]]
        )

        selected = calculate_short_payoff(
            selected,
            DEFAULT_BUFFER
        )

        for regime, group in selected.groupby(
            "regime",
            observed=True
        ):

            benchmark = df.loc[
                df["regime"] == regime
            ]

            benchmark = calculate_short_payoff(
                benchmark,
                DEFAULT_BUFFER
            )

            strategy_edge = group[
                "normalized_edge"
            ].mean()

            benchmark_edge = benchmark[
                "normalized_edge"
            ].mean()

            rows.append({

                "Strategy": strategy,

                "Regime": regime,

                "Signals": len(group),

                "Benchmark Observations":
                    len(benchmark),

                "Strategy Edge (%)":
                    strategy_edge * 100,

                "Benchmark Edge (%)":
                    benchmark_edge * 100,

                "Incremental Edge (pts)":
                    (
                        strategy_edge
                        - benchmark_edge
                    ) * 100
            })

    return pd.DataFrame(rows)


# ====================================
# TAIL-RISK ANALYSIS
# ====================================

def inspect_tail_risk(trades):

    selected = trades.loc[
        trades["Period"] == "Full Sample"
    ]

    worst = (
        selected.sort_values(
            "normalized_edge"
        )
        .groupby("Strategy")
        .head(3)
        .copy()
    )

    for column in [

        "vix",
        "forecast_volatility",
        "realized_volatility",
        "normalized_edge"

    ]:

        worst[column] *= 100

    return worst[[

        "Strategy",
        "forecast_date",
        "realization_date",
        "regime",
        "vix",
        "forecast_volatility",
        "realized_volatility",
        "normalized_edge"
    ]]


# ====================================
# MAIN REPORT
# ====================================

def main():

    df = load_data()

    benchmarks, trades = compare_benchmarks(
        df
    )

    loo = leave_one_out_analysis(
        trades
    )

    offsets = evaluate_entry_offsets(
        df
    )

    offset_summary = summarize_offsets(
        offsets
    )

    costs = evaluate_cost_sensitivity(
        df
    )

    matched = evaluate_regime_matched_benchmark(
        df
    )

    tails = inspect_tail_risk(
        trades
    )

    performance_columns = [

        "Period",
        "Strategy",
        "Signals",
        "Net Variance Edge",
        "Positive Edge (%)",
        "Mean Normalized Edge (%)",
        "CVaR 5% (%)"
    ]

    print(
        "\n====== BENCHMARK COMPARISON ======"
    )

    print(
        benchmarks.reindex(
            columns=performance_columns
        )
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n====== LEAVE-ONE-OUT ANALYSIS ======"
    )

    print(
        loo.round(4)
        .to_string(index=False)
    )

    print(
        "\n====== ENTRY-DATE SENSITIVITY ======"
    )

    print(
        offset_summary.round(4)
        .to_string(index=False)
    )

    print(
        "\n====== COST SENSITIVITY ======"
    )

    print(
        costs[[
            "Strategy",
            "Cost Buffer (pts)",
            "Signals",
            "Mean Normalized Edge (%)",
            "Positive Edge (%)",
            "CVaR 5% (%)"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n====== REGIME-MATCHED BENCHMARK ======"
    )

    print(
        matched.round(4)
        .to_string(index=False)
    )

    print(
        "\n====== WORST HISTORICAL OUTCOMES ======"
    )

    print(
        tails.to_string(index=False)
    )

    outputs = {

        "robustness_benchmarks": benchmarks,

        "robustness_trades": trades,

        "robustness_leave_one_out": loo,

        "robustness_entry_offsets": offsets,

        "robustness_offset_summary":
            offset_summary,

        "robustness_cost_sensitivity": costs,

        "robustness_regime_matched": matched,

        "robustness_tail_risk": tails
    }

    for name, output in outputs.items():

        output.to_csv(
            BASE_DIR / f"{name}.csv",
            index=False
        )

    print("\nStatus: RESEARCH ONLY")


if __name__ == "__main__":

    main()
