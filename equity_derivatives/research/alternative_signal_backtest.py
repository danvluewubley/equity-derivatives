
import numpy as np
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

MODELS = [
    "GARCH",
    "GJR-GARCH",
    "EGARCH"
]

HORIZON = 21

MIN_VOL_EDGE = 0.05
MIN_PROBABILITY = 0.70

COST_BUFFER = 0.01

CALIBRATION_WINDOW = 252
MIN_OBSERVATIONS = 100

# Previously examined research period
RECENT_START = pd.Timestamp("2023-12-01")


# ====================================
# LOAD DATA
# ====================================

def load_data():

    df = pd.read_csv(
        BASE_DIR /
        "alternative_volatility_forecasts.csv"
    )

    for column in [
        "forecast_date",
        "realization_date"
    ]:

        df[column] = pd.to_datetime(
            df[column]
        )

    df = df.loc[
        (df["horizon"] == HORIZON)
        & df["model"].isin(MODELS)
    ].copy()

    df["implied_variance"] = (
        df["vix"] ** 2
    )

    df["predicted_vol_edge"] = (
        df["forecast_volatility"]
        - df["vix"]
    )

    df["predicted_variance_edge"] = (
        df["forecast_variance"]
        - df["implied_variance"]
    )

    df["actual_variance_edge"] = (
        df["realized_variance"]
        - df["implied_variance"]
    )

    df["log_error"] = np.log(
        df["realized_volatility"].clip(
            lower=1e-12
        )
        / df["forecast_volatility"].clip(
            lower=1e-12
        )
    )

    df["regime"] = pd.cut(
        df["vix"],
        bins=[
            0, 0.15, 0.20,
            0.25, 0.30, np.inf
        ],
        labels=[
            "Low",
            "Normal",
            "Elevated",
            "High",
            "Extreme"
        ]
    )

    return df.sort_values(
        ["model", "forecast_date"]
    ).reset_index(drop=True)


# ====================================
# PROBABILISTIC FORECASTS
# ====================================

def attach_probabilities(df):

    rows = []

    for model, group in df.groupby("model"):

        group = group.sort_values(
            "forecast_date"
        )

        for _, row in group.iterrows():

            historical = group.loc[
                group["realization_date"]
                <= row["forecast_date"]
            ].tail(CALIBRATION_WINDOW)

            if len(historical) < MIN_OBSERVATIONS:
                continue

            distribution = (
                row["forecast_volatility"]
                * np.exp(
                    historical["log_error"]
                    .to_numpy()
                )
            )

            iv = row["vix"]

            probability_long = np.mean(
                distribution > iv + COST_BUFFER
            )

            probability_short = np.mean(
                distribution < iv - COST_BUFFER
            )

            expected_variance_edge = (
                np.mean(distribution ** 2)
                - iv ** 2
            )

            record = row.to_dict()

            record.update({

                "probability_long":
                    probability_long,

                "probability_short":
                    probability_short,

                "expected_variance_edge":
                    expected_variance_edge,

                "calibration_observations":
                    len(historical)
            })

            rows.append(record)

    if not rows:
        raise RuntimeError(
            "Insufficient calibration history."
        )

    return pd.DataFrame(rows)


# ====================================
# GENERATE SIGNALS
# ====================================

def generate_signals(df):

    df = df.copy()

    df["long_point"] = (
        df["predicted_vol_edge"]
        >= MIN_VOL_EDGE
    )

    df["short_point"] = (
        df["predicted_vol_edge"]
        <= -MIN_VOL_EDGE
    )

    df["long_probability"] = (
        df["probability_long"]
        >= MIN_PROBABILITY
    )

    df["short_probability"] = (
        df["probability_short"]
        >= MIN_PROBABILITY
    )

    df["long_combined"] = (
        df["long_point"]
        & df["long_probability"]
        & (df["expected_variance_edge"] > 0)
    )

    df["short_combined"] = (
        df["short_point"]
        & df["short_probability"]
        & (df["expected_variance_edge"] < 0)
    )

    return df


# ====================================
# NON-OVERLAPPING SIGNALS
# ====================================

def select_non_overlapping(df):

    df = df.sort_values(
        "forecast_date"
    )

    selected_indices = []

    next_available_date = None

    for index, row in df.iterrows():

        if (
            next_available_date is None
            or row["forecast_date"]
            >= next_available_date
        ):

            selected_indices.append(index)

            next_available_date = (
                row["realization_date"]
            )

    return df.loc[
        selected_indices
    ].copy()


# ====================================
# VARIANCE-EDGE PROXY
# ====================================

def calculate_proxy_payoff(
    df,
    direction
):

    df = df.copy()

    # Convert the illustrative volatility
    # buffer into variance units.

    if direction == "Long":

        strike_vol = (
            df["vix"] + COST_BUFFER
        )

        df["gross_variance_edge"] = (
            df["realized_variance"]
            - df["implied_variance"]
        )

        df["net_variance_edge"] = (
            df["realized_variance"]
            - strike_vol ** 2
        )

    else:

        strike_vol = (
            df["vix"] - COST_BUFFER
        ).clip(lower=0)

        df["gross_variance_edge"] = (
            df["implied_variance"]
            - df["realized_variance"]
        )

        df["net_variance_edge"] = (
            strike_vol ** 2
            - df["realized_variance"]
        )

    # Normalize relative to initial implied
    # variance for cross-regime comparison.
    # This is NOT a return on option premium.

    df["normalized_edge"] = (
        df["net_variance_edge"]
        / df["implied_variance"]
    )

    return df


# ====================================
# PERFORMANCE METRICS
# ====================================

def summarize_strategy(
    selected,
    total_observations
):

    if selected.empty:

        return {
            "Signals": 0,
            "Signal Frequency (%)": 0
        }

    edge = selected[
        "net_variance_edge"
    ].to_numpy()

    normalized = selected[
        "normalized_edge"
    ].to_numpy()

    tail_count = max(
        1,
        int(np.ceil(len(edge) * 0.05))
    )

    worst_tail = np.sort(
        normalized
    )[:tail_count]

    std = np.std(
        normalized,
        ddof=1
    ) if len(normalized) > 1 else np.nan

    return {

        "Signals":
            len(selected),

        "Signal Frequency (%)":
            len(selected)
            / total_observations * 100,

        "Mean VIX (%)":
            selected["vix"].mean() * 100,

        "Mean Forecast (%)":
            selected["forecast_volatility"]
            .mean() * 100,

        "Mean Realized (%)":
            selected["realized_volatility"]
            .mean() * 100,

        "Gross Variance Edge":
            selected["gross_variance_edge"]
            .mean(),

        "Net Variance Edge":
            edge.mean(),

        "Positive Edge (%)":
            np.mean(edge > 0) * 100,

        "Mean Normalized Edge (%)":
            normalized.mean() * 100,

        "Worst Normalized Edge (%)":
            normalized.min() * 100,

        "CVaR 5% (%)":
            worst_tail.mean() * 100,

        "Edge-to-Risk Ratio":
            normalized.mean() / std
            if np.isfinite(std) and std > 0
            else np.nan
    }


# ====================================
# STRATEGY COMPARISON
# ====================================

def evaluate_strategies(df):

    rows = []
    trade_records = []

    signal_types = {
        "Point": "point",
        "Probability": "probability",
        "Combined": "combined"
    }

    periods = {

        "Full Sample": df,

        "Earlier History": df.loc[
            df["realization_date"] < RECENT_START
        ],

        "Recent Evaluation": df.loc[
            df["forecast_date"] >= RECENT_START
        ]
    }

    for period, period_data in periods.items():

        for model, group in period_data.groupby(
            "model"
        ):

            for direction in ["Long", "Short"]:

                for name, suffix in (
                    signal_types.items()
                ):

                    column = (
                        f"{direction.lower()}_{suffix}"
                    )

                    candidates = group.loc[
                        group[column]
                    ]

                    for overlapping in [
                        True, False
                    ]:

                        selected = (
                            candidates.copy()
                            if overlapping
                            else select_non_overlapping(
                                candidates
                            )
                        )

                        selected = (
                            calculate_proxy_payoff(
                                selected,
                                direction
                            )
                        )

                        metrics = summarize_strategy(
                            selected,
                            len(group)
                        )

                        rows.append({

                            "Period": period,

                            "Model": model,

                            "Direction": direction,

                            "Signal Type": name,

                            "Overlapping": overlapping,

                            **metrics
                        })

                        if not selected.empty:

                            selected["Period"] = period

                            selected["Direction"] = (
                                direction
                            )

                            selected["Signal Type"] = name

                            selected["Overlapping"] = (
                                overlapping
                            )

                            trade_records.append(
                                selected
                            )

    trades = (
        pd.concat(
            trade_records,
            ignore_index=True
        )
        if trade_records
        else pd.DataFrame()
    )

    return pd.DataFrame(rows), trades


# ====================================
# REGIME PERFORMANCE
# ====================================

def evaluate_regimes(trades):

    if trades.empty:
        return pd.DataFrame()

    selected = trades.loc[
        (trades["Period"] == "Full Sample")
        & (trades["Signal Type"] == "Combined")
        & (~trades["Overlapping"])
    ]

    rows = []

    for (
        model,
        direction,
        regime
    ), group in selected.groupby(
        ["model", "Direction", "regime"],
        observed=True
    ):

        rows.append({

            "Model": model,

            "Direction": direction,

            "Regime": regime,

            "Signals": len(group),

            "Mean Net Variance Edge":
                group["net_variance_edge"].mean(),

            "Positive Edge (%)":
                (
                    group["net_variance_edge"] > 0
                ).mean() * 100,

            "Mean Normalized Edge (%)":
                group["normalized_edge"].mean() * 100,

            "Worst Normalized Edge (%)":
                group["normalized_edge"].min() * 100
        })

    return pd.DataFrame(rows)


# ====================================
# MAIN REPORT
# ====================================

def main():

    data = load_data()

    data = attach_probabilities(data)

    data = generate_signals(data)

    summary, trades = evaluate_strategies(
        data
    )

    regimes = evaluate_regimes(trades)

    primary = summary.loc[
        (summary["Period"] == "Full Sample")
        & (~summary["Overlapping"])
    ]

    columns = [

        "Model",
        "Direction",
        "Signal Type",
        "Signals",
        "Net Variance Edge",
        "Positive Edge (%)",
        "Mean Normalized Edge (%)",
        "CVaR 5% (%)"
    ]

    print(
        "\n====== NON-OVERLAPPING SIGNAL PERFORMANCE ======"
    )

    print(
        primary.reindex(columns=columns)
        .round(4)
        .to_string(index=False)
    )

    recent = summary.loc[
        (summary["Period"] == "Recent Evaluation")
        & (~summary["Overlapping"])
    ]

    print(
        "\n====== RECENT SIGNAL PERFORMANCE ======"
    )

    print(
        recent.reindex(columns=columns)
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n====== COMBINED SIGNAL REGIME ANALYSIS ======"
    )

    print(
        regimes.round(4)
        .to_string(index=False)
    )

    data.to_csv(
        BASE_DIR /
        "alternative_historical_signals.csv",
        index=False
    )

    summary.to_csv(
        BASE_DIR /
        "alternative_signal_summary.csv",
        index=False
    )

    trades.to_csv(
        BASE_DIR /
        "alternative_signal_trades.csv",
        index=False
    )

    regimes.to_csv(
        BASE_DIR /
        "alternative_signal_regimes.csv",
        index=False
    )

    print("\nStatus: RESEARCH ONLY")

    return data, summary, trades, regimes


if __name__ == "__main__":

    main()
