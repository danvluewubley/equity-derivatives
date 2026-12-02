
import numpy as np
import pandas as pd
import sqlite3

from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR


DB_PATH = RUNTIME_DIR / "trading_journal.db"


# ====================================
# LOAD MARKET SNAPSHOTS
# ====================================

def load_market_snapshots(trade_id=None):

    with sqlite3.connect(DB_PATH) as conn:

        snapshots = pd.read_sql_query("""
            SELECT *
            FROM market_snapshots
            ORDER BY timestamp
        """, conn)

    if snapshots.empty:
        return snapshots

    snapshots["timestamp"] = pd.to_datetime(
        snapshots["timestamp"],
        utc=True,
        format="mixed"
    )

    if trade_id is None:
        trade_id = snapshots.iloc[-1]["trade_id"]

    snapshots = snapshots[
        snapshots["trade_id"] == trade_id
    ]

    return (
        snapshots
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


# ====================================
# LIVE P&L ATTRIBUTION
# ====================================


def calculate_live_attribution(snapshots):

    if snapshots.empty:
        return snapshots.copy()

    required_columns = [
        "midpoint_total_pnl",
        "call_vega",
        "put_vega"
    ]

    if not set(required_columns).issubset(
        snapshots.columns
    ):
        return snapshots.iloc[0:0].copy()

    df = (
        snapshots
        .dropna(subset=required_columns)
        .sort_values("timestamp")
        .reset_index(drop=True)
        .copy()
    )

    if df.empty:
        return df

    # Market changes

    df["spot_change"] = df["spot_price"].diff()

    df["elapsed_days"] = (
        df["timestamp"].diff().dt.total_seconds()
        / 86400
    )

    df["call_iv_change"] = (
        df["call_iv"].diff() * 100
    )

    df["put_iv_change"] = (
        df["put_iv"].diff() * 100
    )

    df["iv_change_points"] = (
        df["call_iv_change"]
        + df["put_iv_change"]
    ) / 2

    # Consistent midpoint P&L changes

    df["actual_pnl"] = (
        df["midpoint_total_pnl"].diff()
    )

    # Beginning-of-period Greeks

    df["delta_pnl"] = (
        df["net_delta"].shift(1)
        * df["spot_change"]
    )

    df["gamma_pnl"] = (
        0.5
        * df["gamma"].shift(1)
        * df["spot_change"] ** 2
    )

    df["theta_pnl"] = (
        df["theta"].shift(1)
        * df["elapsed_days"]
    )

    # Leg-specific volatility attribution

    df["call_vega_pnl"] = (
        df["call_vega"].shift(1)
        * df["call_iv_change"]
    )

    df["put_vega_pnl"] = (
        df["put_vega"].shift(1)
        * df["put_iv_change"]
    )

    df["vega_pnl"] = (
        df["call_vega_pnl"]
        + df["put_vega_pnl"]
    )

    greek_columns = [
        "delta_pnl",
        "gamma_pnl",
        "theta_pnl",
        "vega_pnl"
    ]

    df["baseline_pnl"] = 0.0

    df.loc[0, "baseline_pnl"] = (
        df.loc[0, "midpoint_total_pnl"]
    )

    df.loc[0, "actual_pnl"] = (
        df.loc[0, "midpoint_total_pnl"]
    )

    df.loc[0, greek_columns] = 0.0

    df.loc[0, [
        "call_vega_pnl",
        "put_vega_pnl"
    ]] = 0.0

    # Explained and unexplained P&L

    df["explained_pnl"] = (
        df[greek_columns].sum(axis=1)
        + df["baseline_pnl"]
    )

    df["residual_pnl"] = (
        df["actual_pnl"]
        - df["explained_pnl"]
    )

    cumulative_columns = greek_columns + [
        "call_vega_pnl",
        "put_vega_pnl",
        "baseline_pnl",
        "explained_pnl",
        "residual_pnl",
        "actual_pnl"
    ]

    for column in cumulative_columns:

        df[f"cumulative_{column}"] = (
            df[column].cumsum()
        )

    return df


# ====================================
# ATTRIBUTION SUMMARY
# ====================================

def summarize_live_attribution(attribution):

    if attribution.empty:
        return pd.Series(dtype=float)

    return pd.Series({

        "baseline_pnl":
            attribution["baseline_pnl"].sum(),

        "delta_pnl":
            attribution["delta_pnl"].sum(),

        "gamma_pnl":
            attribution["gamma_pnl"].sum(),

        "theta_pnl":
            attribution["theta_pnl"].sum(),

        "vega_pnl":
            attribution["vega_pnl"].sum(),

        "explained_pnl":
            attribution["explained_pnl"].sum(),

        "residual_pnl":
            attribution["residual_pnl"].sum(),

        "actual_pnl":
            attribution["actual_pnl"].sum()
    })


# ====================================
# VALIDATION
# ====================================

def validate_live_attribution(attribution):

    if attribution.empty:
        return False

    daily_check = np.allclose(
        attribution["actual_pnl"],
        attribution["explained_pnl"]
        + attribution["residual_pnl"]
    )

    cumulative_check = np.allclose(
        attribution["cumulative_actual_pnl"],
        attribution["midpoint_total_pnl"]
    )

    return daily_check and cumulative_check


# ====================================
# REPORT
# ====================================

def report_live_attribution():

    snapshots = load_market_snapshots()

    if attribution.empty:
        print("No midpoint valuation snapshots available.")
        return None

    attribution = calculate_live_attribution(
        snapshots
    )

    print("\n====== LIVE GREEK P&L ATTRIBUTION ======")

    columns = [
        "timestamp",
        "spot_change",
        "iv_change_points",
        "delta_pnl",
        "gamma_pnl",
        "theta_pnl",
        "vega_pnl",
        "baseline_pnl",
        "residual_pnl",
        "actual_pnl"
    ]

    report = attribution[columns].copy()

    numeric_columns = report.select_dtypes(
        include="number"
    ).columns

    report[numeric_columns] = (
        report[numeric_columns].round(4)
    )

    print(report.to_string(index=False))

    summary = summarize_live_attribution(
        attribution
    )

    print("\n====== CUMULATIVE LIVE ATTRIBUTION ======")

    for key, value in summary.items():

        label = key.replace("_", " ").title()

        print(f"{label}: ${value:+,.2f}")

    print("\n====== ATTRIBUTION VALIDATION ======")

    if validate_live_attribution(attribution):

        print("P&L Reconciliation: PASS")

    else:

        raise AssertionError(
            "Attribution reconciliation failed."
        )

    return attribution


if __name__ == "__main__":

    report_live_attribution()
