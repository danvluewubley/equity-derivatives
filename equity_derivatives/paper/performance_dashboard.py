
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from equity_derivatives.live.live_pnl_attribution import (
    calculate_live_attribution,
    summarize_live_attribution
)

from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR


# ====================================
# CONFIGURATION
# ====================================

DB_PATH = RUNTIME_DIR / "trading_journal.db"

DELTA_THRESHOLD = 5

STOP_LOSS = -0.20
PROFIT_TARGET = 0.30


st.set_page_config(
    page_title="Volatility Trading Dashboard",
    layout="wide"
)


# ====================================
# DATA LOADING
# ====================================

def load_snapshots():

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query("""
            SELECT *
            FROM market_snapshots
            ORDER BY timestamp
        """, conn)

    if not df.empty:

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True,
            format="mixed"
        ).dt.tz_convert("America/New_York")

    return df


def load_execution_history():

    with sqlite3.connect(DB_PATH) as conn:

        fills = pd.read_sql_query("""
            SELECT *
            FROM fills
            ORDER BY timestamp
        """, conn)

    if not fills.empty:

        fills["timestamp"] = pd.to_datetime(
            fills["timestamp"],
            utc=True,
            format="mixed"
        ).dt.tz_convert("America/New_York")

    return fills


# ====================================
# CHART UTILITIES
# ====================================

def line_chart(df, columns, title, ylabel):

    fig = px.line(
        df,
        x="timestamp",
        y=columns,
        title=title
    )

    fig.update_layout(
        xaxis_title="Time (ET)",
        yaxis_title=ylabel,
        legend_title_text="",
        hovermode="x unified"
    )

    return fig


# ====================================
# DASHBOARD
# ====================================

st.title("Equity Derivatives Trading Desk")

st.caption(
    "SPY | Delta-Hedged Long Straddle | PAPER TRADING"
)

st.button("Refresh Dashboard")

try:

    snapshots = load_snapshots()
    fills = load_execution_history()

except Exception as error:

    st.error(f"Database unavailable: {error}")
    st.stop()


if snapshots.empty:

    st.warning(
        "No market snapshots available. "
        "Run live_monitor.py first."
    )

    st.stop()


# Select strategy lifecycle

trade_id = st.sidebar.selectbox(
    "Select Trade",
    snapshots["trade_id"].unique()[::-1]
)

df = snapshots[
    snapshots["trade_id"] == trade_id
].copy()

latest = df.iloc[-1]

entry_timestamp = pd.Timestamp(trade_id)

trade_fills = fills[
    fills["timestamp"] >= entry_timestamp
].copy()

later_trades = [
    pd.Timestamp(t)
    for t in snapshots["trade_id"].unique()
    if pd.Timestamp(t) > entry_timestamp
]

if later_trades:

    trade_fills = trade_fills[
        trade_fills["timestamp"] < min(later_trades)
    ]

initial_premium = -trade_fills.loc[
    (trade_fills["multiplier"] == 100)
    & (trade_fills["side"] == "buy"),
    "cash_flow"
].sum()


# ====================================
# PERFORMANCE METRICS
# ====================================

st.subheader("Strategy Overview")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "SPY Price",
    f"${latest['spot_price']:,.2f}"
)

c2.metric(
    "Total P&L",
    f"${latest['total_pnl']:+,.2f}"
)

c3.metric(
    "Return on Premium",
    f"{latest['return_on_premium']:+.2%}"
)

c4.metric(
    "Net Delta",
    f"{latest['net_delta']:.3f}"
)

c5.metric(
    "Remaining DTE",
    int(latest["remaining_dte"])
)

st.caption(
    f"Last snapshot: {latest['timestamp']}"
)

if pd.notna(latest.get("liquidation_total_pnl")):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Broker P&L",
        f"${latest['total_pnl']:+,.2f}"
    )

    c2.metric(
        "Midpoint P&L",
        f"${latest['midpoint_total_pnl']:+,.2f}"
    )

    c3.metric(
        "Liquidation P&L",
        f"${latest['liquidation_total_pnl']:+,.2f}"
    )

    c4.metric(
        "Estimated Liquidation Cost",
        f"${latest['estimated_liquidation_cost']:,.2f}"
    )


# ====================================
# RISK ALERTS
# ====================================

if latest["return_on_premium"] <= STOP_LOSS:

    st.error("STOP LOSS THRESHOLD BREACHED")

elif latest["return_on_premium"] >= PROFIT_TARGET:

    st.warning("PROFIT TARGET REACHED")

elif abs(latest["net_delta"]) >= DELTA_THRESHOLD:

    st.warning("DELTA HEDGE REQUIRED")

else:

    st.info("Within displayed risk thresholds")


# ====================================
# STRATEGY P&L
# ====================================

st.subheader("Profit & Loss")

if "liquidation_total_pnl" in df.columns:

    valuation_df = df.rename(columns={
        "total_pnl": "Broker P&L",
        "midpoint_total_pnl": "Midpoint P&L",
        "liquidation_total_pnl": "Liquidation P&L"
    })

    fig = line_chart(
        valuation_df,
        [
            "Broker P&L",
            "Midpoint P&L",
            "Liquidation P&L"
        ],
        "Strategy Valuation Comparison",
        "P&L ($)"
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

fig = line_chart(
    df,
    ["total_pnl", "option_pnl", "hedge_pnl"],
    "Cumulative Strategy P&L",
    "P&L ($)"
)

fig.add_hline(
    y=0,
    line_dash="dash"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ====================================
# DRAWDOWN
# ====================================

df["running_peak"] = (
    df["total_pnl"].cummax().clip(lower=0)
)

df["drawdown"] = (
    df["total_pnl"] - df["running_peak"]
)

st.plotly_chart(
    line_chart(
        df,
        ["drawdown"],
        "Strategy Drawdown",
        "Drawdown ($)"
    ),
    use_container_width=True
)


# ====================================
# DELTA MANAGEMENT
# ====================================

st.subheader("Delta Risk Management")

fig = line_chart(
    df,
    ["net_delta"],
    "Net Delta Over Time",
    "Share Equivalents"
)

fig.add_hline(
    y=DELTA_THRESHOLD,
    line_dash="dash",
    line_color="red"
)

fig.add_hline(
    y=-DELTA_THRESHOLD,
    line_dash="dash",
    line_color="red"
)

fig.add_hline(
    y=0,
    line_dash="dot"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.plotly_chart(
    line_chart(
        df,
        ["option_delta", "hedge_shares"],
        "Option Delta vs. Stock Hedge",
        "Share Equivalents"
    ),
    use_container_width=True
)


# ====================================
# VOLATILITY MONITORING
# ====================================

st.subheader("Volatility Analysis")

df["call_iv_pct"] = df["call_iv"] * 100
df["put_iv_pct"] = df["put_iv"] * 100

left, right = st.columns(2)

with left:

    st.plotly_chart(
        line_chart(
            df,
            ["spot_price"],
            "Underlying Price",
            "SPY ($)"
        ),
        use_container_width=True
    )

with right:

    st.plotly_chart(
        line_chart(
            df,
            ["call_iv_pct", "put_iv_pct"],
            "Implied Volatility",
            "IV (%)"
        ),
        use_container_width=True
    )


# ====================================
# PORTFOLIO GREEKS
# ====================================

st.subheader("Portfolio Greeks")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Gamma", f"{latest['gamma']:.4f}")
c2.metric("Vega", f"{latest['vega']:.2f}")
c3.metric("Theta", f"{latest['theta']:.2f}")
c4.metric("Rho", f"{latest['rho']:.4f}")

left, right = st.columns(2)

with left:

    st.plotly_chart(
        line_chart(df, ["gamma"], "Gamma Exposure", "Gamma"),
        use_container_width=True
    )

    st.plotly_chart(
        line_chart(df, ["theta"], "Theta Exposure", "$ / Day"),
        use_container_width=True
    )

with right:

    st.plotly_chart(
        line_chart(df, ["vega"], "Vega Exposure", "$ / IV Point"),
        use_container_width=True
    )

    st.plotly_chart(
        line_chart(df, ["rho"], "Rho Exposure", "$ / Rate Point"),
        use_container_width=True
    )


# ====================================
# EXECUTION HISTORY
# ====================================

st.subheader("Execution History")

st.dataframe(
    trade_fills,
    use_container_width=True,
    hide_index=True
)


# ====================================
# PERFORMANCE STATISTICS
# ====================================

st.subheader("Performance Statistics")

stats = {
    "Current P&L": latest["total_pnl"],
    "Peak Observed P&L": df["total_pnl"].max(),
    "Minimum Observed P&L": df["total_pnl"].min(),
    "Maximum Observed Drawdown": df["drawdown"].min(),
    "Average Absolute Delta": df["net_delta"].abs().mean(),
    "Maximum Absolute Delta": df["net_delta"].abs().max(),
    "Snapshots Recorded": len(df),
    "Stock Fills": len(
        trade_fills[trade_fills["symbol"] == "SPY"]
    )
}

st.dataframe(
    pd.DataFrame(
        stats.items(),
        columns=["Metric", "Value"]
    ).round(4),
    use_container_width=True,
    hide_index=True
)


# ====================================
# EXPORT DATA
# ====================================

st.download_button(
    "Export Market Snapshots",
    data=df.to_csv(index=False),
    file_name="market_snapshots.csv",
    mime="text/csv"
)

# ====================================
# LIVE GREEK P&L ATTRIBUTION
# ====================================

st.subheader("Greek P&L Attribution")

attribution = calculate_live_attribution(df)

st.caption(
    f"Valid attribution snapshots: {len(attribution)} "
    f"/ {len(df)} total snapshots"
)

if attribution.empty:
    st.info("No valid midpoint snapshots available.")
    st.stop()

elif len(attribution) < 2:
    st.info(
        "Waiting for additional midpoint valuation "
        "snapshots to calculate Greek contributions."
    )

summary = summarize_live_attribution(
    attribution
)

components = [
    "baseline_pnl",
    "delta_pnl",
    "gamma_pnl",
    "theta_pnl",
    "vega_pnl",
    "residual_pnl"
]

fig = go.Waterfall(
    x=[
        "Baseline",
        "Delta",
        "Gamma",
        "Theta",
        "Vega",
        "Residual",
        "Total P&L"
    ],
    measure=[
        "relative",
        "relative",
        "relative",
        "relative",
        "relative",
        "relative",
        "total"
    ],
    y=[
        summary[column]
        for column in components
    ] + [0]
)

waterfall = go.Figure(fig)

running_pnl = summary[components].cumsum()

axis_limit = max(
    abs(running_pnl).max() * 1.15,
    10
)

waterfall.update_layout(
    title="Cumulative Midpoint P&L Attribution",
    yaxis=dict(
        title="P&L ($)",
        range=[-axis_limit, axis_limit],
        zeroline=True,
        zerolinewidth=2,
        zerolinecolor="white"
    )
)

waterfall.add_hline(
    y=0,
    line_width=2,
    line_color="white"
)

st.plotly_chart(
    waterfall,
    use_container_width=True
)

st.plotly_chart(
    line_chart(
        attribution,
        [
            "cumulative_gamma_pnl",
            "cumulative_theta_pnl",
            "cumulative_vega_pnl",
            "cumulative_delta_pnl",
            "cumulative_residual_pnl"
        ],
        "Cumulative Greek Contributions",
        "P&L ($)"
    ),
    use_container_width=True
)