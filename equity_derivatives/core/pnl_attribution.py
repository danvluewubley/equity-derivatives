import numpy as np
import pandas as pd


def calculate_pnl_attribution(simulation):

    df = simulation.copy()

    # Changes in market conditions
    df["spot_change"] = df["spot_price"].diff()
    df["days_elapsed"] = df["day"].diff()

    # Use beginning-of-period Greek exposures
    df["previous_delta"] = df["residual_delta"].shift(1)
    df["previous_gamma"] = df["gamma"].shift(1)
    df["previous_theta"] = df["theta"].shift(1)
    df["previous_vega"] = df["vega"].shift(1)

    # Delta P&L, including stock hedge
    df["delta_pnl"] = (
        df["previous_delta"] * df["spot_change"]
    )

    # Gamma P&L
    df["gamma_pnl"] = (
        0.5
        * df["previous_gamma"]
        * df["spot_change"] ** 2
    )

    # Theta P&L
    df["theta_pnl"] = (
        df["previous_theta"] * df["days_elapsed"]
    )

    # Constant implied volatility for now
    df["vega_pnl"] = 0.0

    # Transaction cost contribution
    df["cost_pnl"] = (
        -df["transaction_costs"].diff()
    )

    # Initial entry cost
    df["entry_pnl"] = 0.0
    df.loc[df.index[0], "entry_pnl"] = (
        df.iloc[0]["option_pnl"]
    )

    df.loc[df.index[0], "cost_pnl"] = (
        -df.iloc[0]["transaction_costs"]
    )

    attribution_columns = [
        "delta_pnl",
        "gamma_pnl",
        "theta_pnl",
        "vega_pnl",
        "cost_pnl",
        "entry_pnl"
    ]

    # No Greek P&L before the first price movement
    df.loc[df.index[0], [
        "delta_pnl",
        "gamma_pnl",
        "theta_pnl"
    ]] = 0.0

    # Total explained P&L
    df["explained_pnl"] = (
        df[attribution_columns].sum(axis=1)
    )

    # Unexplained P&L / Taylor approximation error
    df["residual_pnl"] = (
        df["daily_pnl"] - df["explained_pnl"]
    )

    # Cumulative attribution
    for column in attribution_columns + [
        "explained_pnl",
        "residual_pnl"
    ]:
        df[f"cumulative_{column}"] = (
            df[column].cumsum()
        )

    return df


def summarize_pnl_attribution(attribution):

    summary = pd.Series({
        "delta_pnl": attribution["delta_pnl"].sum(),
        "gamma_pnl": attribution["gamma_pnl"].sum(),
        "theta_pnl": attribution["theta_pnl"].sum(),
        "vega_pnl": attribution["vega_pnl"].sum(),
        "entry_pnl": attribution["entry_pnl"].sum(),
        "cost_pnl": attribution["cost_pnl"].sum(),
        "explained_pnl": attribution["explained_pnl"].sum(),
        "residual_pnl": attribution["residual_pnl"].sum(),
        "actual_pnl": attribution["daily_pnl"].sum()
    })

    return summary


def validate_pnl_attribution(attribution):

    return np.allclose(
        attribution["daily_pnl"],
        attribution["explained_pnl"]
        + attribution["residual_pnl"]
    )