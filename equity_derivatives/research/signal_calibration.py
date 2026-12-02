
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from equity_derivatives.paths import DATA_DIR, REPORTS_DIR

from equity_derivatives.research.probabilistic_signals import (
    load_forecasts,
    get_calibration_errors,
    construct_volatility_distribution
)


# ====================================
# CONFIGURATION
# ====================================

BASE_DIR = DATA_DIR

MODELS = [
    "GARCH",
    "EWMA",
    "ENSEMBLE"
]

HORIZONS = [7, 21]

VOLATILITY_THRESHOLDS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]

CALIBRATION_WINDOW = 252
MIN_OBSERVATIONS = 100

PROBABILITY_BINS = np.linspace(
    0, 1, 11
)


# ====================================
# WALK-FORWARD PROBABILITY FORECASTS
# ====================================

def generate_probability_forecasts(results):

    rows = []

    for horizon in HORIZONS:

        for model in MODELS:

            group = results.loc[
                (results["horizon"] == horizon)
                & (results["model"] == model)
            ].sort_values("forecast_date")

            for _, row in group.iterrows():

                forecast_date = row["forecast_date"]

                historical = group.loc[
                    group["realization_date"]
                    <= forecast_date
                ].tail(CALIBRATION_WINDOW)

                if len(historical) < MIN_OBSERVATIONS:
                    continue

                errors = get_calibration_errors(
                    results=results,
                    forecast_date=forecast_date,
                    horizon=horizon,
                    model=model
                )

                distribution = (
                    construct_volatility_distribution(
                        row["forecast_volatility"],
                        errors
                    )
                )

                for threshold in VOLATILITY_THRESHOLDS:

                    probability = np.mean(
                        distribution > threshold
                    )

                    actual = int(
                        row["realized_volatility"]
                        > threshold
                    )

                    # Historical event frequency
                    # serves as a naive benchmark.

                    baseline_probability = np.mean(
                        historical["realized_volatility"]
                        > threshold
                    )

                    rows.append({

                        "forecast_date":
                            forecast_date,

                        "realization_date":
                            row["realization_date"],

                        "horizon":
                            horizon,

                        "model":
                            model,

                        "threshold":
                            threshold,

                        "forecast_volatility":
                            row["forecast_volatility"],

                        "realized_volatility":
                            row["realized_volatility"],

                        "predicted_probability":
                            probability,

                        "baseline_probability":
                            baseline_probability,

                        "actual_outcome":
                            actual,

                        "calibration_observations":
                            len(errors)
                    })

    forecasts = pd.DataFrame(rows)

    if forecasts.empty:
        raise RuntimeError(
            "No valid probability forecasts."
        )

    return forecasts


# ====================================
# BRIER SCORE
# ====================================

def calculate_brier_score(
    probabilities,
    outcomes
):

    probabilities = np.asarray(probabilities)
    outcomes = np.asarray(outcomes)

    return np.mean(
        (probabilities - outcomes) ** 2
    )


# ====================================
# RELIABILITY TABLE
# ====================================

def calculate_reliability_table(forecasts):

    df = forecasts.copy()

    df["probability_bin"] = pd.cut(
        df["predicted_probability"],
        bins=PROBABILITY_BINS,
        include_lowest=True
    )

    reliability = (
        df.groupby(
            "probability_bin",
            observed=True
        )
        .agg(
            observations=(
                "actual_outcome", "size"
            ),
            mean_probability=(
                "predicted_probability", "mean"
            ),
            observed_frequency=(
                "actual_outcome", "mean"
            )
        )
        .reset_index()
    )

    reliability["calibration_error"] = (
        reliability["mean_probability"]
        - reliability["observed_frequency"]
    )

    reliability["absolute_error"] = (
        reliability["calibration_error"].abs()
    )

    return reliability


# ====================================
# EXPECTED CALIBRATION ERROR
# ====================================

def calculate_ece(reliability):

    weights = (
        reliability["observations"]
        / reliability["observations"].sum()
    )

    return np.sum(
        weights
        * reliability["absolute_error"]
    )


# ====================================
# MODEL EVALUATION
# ====================================

def evaluate_probability_forecasts(forecasts):

    rows = []

    for (horizon, model, threshold), group in (
        forecasts.groupby(
            ["horizon", "model", "threshold"]
        )
    ):

        brier = calculate_brier_score(
            group["predicted_probability"],
            group["actual_outcome"]
        )

        baseline_brier = calculate_brier_score(
            group["baseline_probability"],
            group["actual_outcome"]
        )

        brier_skill = (
            1 - brier / baseline_brier
            if baseline_brier > 0
            else np.nan
        )

        reliability = calculate_reliability_table(
            group
        )

        ece = calculate_ece(reliability)

        rows.append({

            "Horizon": horizon,

            "Model": model,

            "Threshold (%)":
                threshold * 100,

            "Observations":
                len(group),

            "Mean Predicted (%)":
                group["predicted_probability"].mean()
                * 100,

            "Actual Frequency (%)":
                group["actual_outcome"].mean()
                * 100,

            "Brier Score":
                brier,

            "Baseline Brier":
                baseline_brier,

            "Brier Skill Score":
                brier_skill,

            "ECE (%)":
                ece * 100
        })

    return (
        pd.DataFrame(rows)
        .sort_values([
            "Horizon",
            "Threshold (%)",
            "Brier Score"
        ])
        .reset_index(drop=True)
    )


# ====================================
# HIGH-CONFIDENCE SIGNAL ANALYSIS
# ====================================

def evaluate_confidence_thresholds(forecasts):

    rows = []

    confidence_levels = [
        0.60,
        0.70,
        0.80,
        0.90
    ]

    for (horizon, model, threshold), group in (
        forecasts.groupby([
            "horizon",
            "model",
            "threshold"
        ])
    ):

        for confidence in confidence_levels:

            selected = group.loc[
                group["predicted_probability"]
                >= confidence
            ]

            if selected.empty:
                continue

            rows.append({

                "Horizon": horizon,

                "Model": model,

                "Vol Threshold (%)":
                    threshold * 100,

                "Confidence Threshold (%)":
                    confidence * 100,

                "Signals":
                    len(selected),

                "Signal Frequency (%)":
                    len(selected) / len(group) * 100,

                "Mean Probability (%)":
                    selected[
                        "predicted_probability"
                    ].mean() * 100,

                "Observed Success (%)":
                    selected[
                        "actual_outcome"
                    ].mean() * 100,

                "Mean Realized Vol (%)":
                    selected[
                        "realized_volatility"
                    ].mean() * 100
            })

    return pd.DataFrame(rows)


# ====================================
# RELIABILITY DIAGRAM
# ====================================

def plot_reliability(
    forecasts,
    horizon,
    threshold=0.15
):

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    for model in MODELS:

        subset = forecasts.loc[
            (forecasts["horizon"] == horizon)
            & (forecasts["model"] == model)
            & np.isclose(
                forecasts["threshold"],
                threshold
            )
        ]

        if subset.empty:
            continue

        reliability = calculate_reliability_table(
            subset
        )

        # Avoid displaying very sparse bins.

        reliability = reliability.loc[
            reliability["observations"] >= 10
        ]

        ax.plot(
            reliability["mean_probability"],
            reliability["observed_frequency"],
            marker="o",
            label=model
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")

    ax.set_title(
        f"{horizon}-Day Probability Calibration\n"
        f"Realized Volatility > {threshold:.0%}"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"reliability_{horizon}d_{threshold:.0%}.png",
        dpi=150
    )

    plt.close(fig)


# ====================================
# MAIN REPORT
# ====================================

def report_signal_calibration():

    results = load_forecasts()

    forecasts = generate_probability_forecasts(
        results
    )

    summary = evaluate_probability_forecasts(
        forecasts
    )

    confidence = evaluate_confidence_thresholds(
        forecasts
    )

    print(
        "\n====== PROBABILITY CALIBRATION ======"
    )

    print(
        summary.round(4).to_string(index=False)
    )

    print(
        "\n====== HIGH-CONFIDENCE SIGNALS ======"
    )

    # Display only the 15% volatility threshold
    # to keep the terminal output manageable.

    display = confidence.loc[
        np.isclose(
            confidence["Vol Threshold (%)"],
            15
        )
    ]

    print(
        display.round(4).to_string(index=False)
    )

    for horizon in HORIZONS:

        plot_reliability(
            forecasts,
            horizon,
            threshold=0.15
        )

    forecasts.to_csv(
        BASE_DIR / "probability_forecasts.csv",
        index=False
    )

    summary.to_csv(
        BASE_DIR / "signal_calibration_summary.csv",
        index=False
    )

    confidence.to_csv(
        BASE_DIR / "confidence_analysis.csv",
        index=False
    )

    print("\nCalibration results saved.")

    return forecasts, summary, confidence


if __name__ == "__main__":

    report_signal_calibration()
