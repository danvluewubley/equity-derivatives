
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from equity_derivatives.core.marketprice import (
    get_latest_price,
    download_data
)

from equity_derivatives.core.options_data import (
    download_options_chain,
    options_chain_to_dataframe,
    filter_options_chain,
    calculate_chain_iv
)

from equity_derivatives.research.volatility import log_returns

from equity_derivatives.research.signals import (
    attach_volatility_forecast,
    calculate_volatility_spreads,
    generate_signals
)

from equity_derivatives.core.portfolio import (
    construct_long_straddle,
    calculate_portfolio_greeks,
    calculate_delta_hedge,
    calculate_hedge_rebalance,
    calculate_position_size
)

from equity_derivatives.research.hedge_simulation import simulate_delta_hedging

from equity_derivatives.core.pnl import (
    calculate_option_value,
    calculate_strategy_pnl
)

from equity_derivatives.core.pnl_attribution import (
    calculate_pnl_attribution,
    summarize_pnl_attribution,
    validate_pnl_attribution
)

from equity_derivatives.research.hedge_optimization import evaluate_hedge_thresholds

from equity_derivatives.research.monte_carlo import summarize_monte_carlo

from time import perf_counter

from equity_derivatives.research.vectorized_monte_carlo import (
    generate_trading_dates,
    run_vectorized_monte_carlo
)

from equity_derivatives.research.volatility_simulation import generate_correlated_paths

from equity_derivatives.paper.paper_trading import submit_paper_straddle


# ====================================
# 1. CONFIGURATION
# ====================================

TICKER = "SPY"

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.012

PORTFOLIO_NAV = 100_000
CONTRACT_MULTIPLIER = 100

# Signal parameters
MIN_VOL_EDGE = 0.05
MIN_MONEYNESS = 0.99
MAX_MONEYNESS = 1.01
MAX_RELATIVE_SPREAD = 0.03

# Position sizing limits
MAX_PREMIUM_PCT = 0.05
MAX_HEDGE_PCT = 0.10
MAX_THETA_PCT = 0.001
MAX_VEGA = 500
MAX_STRADDLES = 5

# Hedge parameters
DELTA_THRESHOLD = 5

# Execution assumptions
STOCK_SPREAD_BPS = 1.0
STOCK_SLIPPAGE_BPS = 0.5
COMMISSION_PER_SHARE = 0.0

# Program settings
DEBUG = False
RUN_TESTS = False
RUN_SIMULATION = True

# Deterministic simulation price path
SIMULATION_PRICE_PATH = np.array([
    1.000,
    1.010,
    1.005,
    0.990,
    0.980,
    1.000,
    1.015,
    1.000
])

RUN_HEDGE_OPTIMIZATION = True

DELTA_THRESHOLDS = [
    1, 2, 3, 5, 7, 10, 15, 20, 30
]

RUN_MONTE_CARLO = True

MC_SIMULATIONS = 10_000
MC_DAYS = 7
MC_SEED = 42
MC_DRIFT = 0.0

RUN_DYNAMIC_IV = True

LONG_RUN_IV = 0.20
IV_MEAN_REVERSION = 5.0
VOL_OF_VOL = 0.80
SPOT_IV_CORRELATION = -0.70

# Paper trading configuration
RUN_PAPER_TRADING = True
SUBMIT_PAPER_ORDERS = False

# ====================================
# 2. REPORTING UTILITIES
# ====================================

def print_section(title):
    print(f"\n====== {title} ======")


def print_metrics(metrics):

    for key, value in metrics.items():

        label = key.replace("_", " ").title()

        if isinstance(value, (float, np.floating)):
            print(f"{label}: {value:,.4f}")

        else:
            print(f"{label}: {value}")


# ====================================
# 3. MARKET ANALYSIS
# ====================================

def analyze_market():

    spot_price = get_latest_price(TICKER)

    chain = download_options_chain(TICKER)

    options = options_chain_to_dataframe(chain)

    print_section("MARKET OVERVIEW")

    print(f"Ticker: {TICKER}")
    print(f"Spot Price: ${spot_price:,.2f}")
    print(f"Original Contracts: {len(options)}")

    if options.empty:
        return spot_price, options

    filtered = filter_options_chain(
        options,
        spot_price
    )

    print(f"Filtered Contracts: {len(filtered)}")

    if filtered.empty:
        return spot_price, filtered

    analyzed = calculate_chain_iv(
        filtered,
        spot_price,
        RISK_FREE_RATE,
        DIVIDEND_YIELD
    )

    data = download_data(TICKER)

    today = datetime.now(
        ZoneInfo("America/New_York")
    ).date()

    index = pd.DatetimeIndex(data.index)

    if index.tz is not None:
        index = index.tz_convert(
            "America/New_York"
        )

    data = data.loc[
        index.date < today
    ].sort_index()

    returns = log_returns(data["close"])

    analyzed = attach_volatility_forecast(
        analyzed,
        returns
    )

    analyzed = calculate_volatility_spreads(
        analyzed
    )

    analyzed = generate_signals(
        analyzed,
        min_vol_edge=MIN_VOL_EDGE,
        min_moneyness=MIN_MONEYNESS,
        max_moneyness=MAX_MONEYNESS,
        max_relative_spread=MAX_RELATIVE_SPREAD
    )

    return spot_price, analyzed


# ====================================
# 4. MARKET REPORTING
# ====================================

def report_market(analyzed):

    print_section("VOLATILITY FORECASTS")

    print(
        analyzed[[
            "expiration_date",
            "DTE",
            "trading_days",
            "forecast_vol"
        ]]
        .drop_duplicates()
        .to_string(index=False)
    )

    print_section("TRADING SIGNAL SUMMARY")

    print(
        analyzed["signal"]
        .value_counts()
        .reindex(
            ["LONG_VOL", "SHORT_VOL", "NO_TRADE"],
            fill_value=0
        )
        .to_string()
    )

    print_section("VOLATILITY SPREAD SUMMARY")

    print(
        f"Average Long Edge: "
        f"{analyzed['long_vol_spread'].mean():.2%}"
    )

    print(
        f"Maximum Long Edge: "
        f"{analyzed['long_vol_spread'].max():.2%}"
    )

    print(
        f"Average Short Edge: "
        f"{analyzed['short_vol_spread'].mean():.2%}"
    )

    print(
        f"Maximum Short Edge: "
        f"{analyzed['short_vol_spread'].max():.2%}"
    )


# ====================================
# 5. MODEL DIAGNOSTICS
# ====================================

def report_diagnostics(analyzed):

    print_section("IV VALIDATION")

    valid = analyzed.dropna(
        subset=["bid_iv", "mid_iv", "ask_iv"]
    )

    iv_ordering = (
        (valid["bid_iv"] <= valid["mid_iv"]) &
        (valid["mid_iv"] <= valid["ask_iv"])
    )

    print(f"Total Contracts: {len(analyzed)}")

    print(
        f"Valid Mid IV: "
        f"{analyzed['mid_iv'].notna().sum()}"
    )

    print(
        f"Failed Mid IV: "
        f"{analyzed['mid_iv'].isna().sum()}"
    )

    print(f"Valid Bid/Mid/Ask IV: {len(valid)}")

    print(
        "IV Ordering Check:",
        iv_ordering.all() if not valid.empty
        else "No valid contracts"
    )

    iv_difference = (
        analyzed["mid_iv"]
        - analyzed["implied_volatility"]
    )

    print(
        f"Average IV Difference: "
        f"{iv_difference.mean():.2%}"
    )

    print(
        f"Mean Absolute IV Difference: "
        f"{iv_difference.abs().mean():.2%}"
    )

    print_section("TRADING CANDIDATES")

    candidates = analyzed[
        analyzed["signal"] != "NO_TRADE"
    ]

    print(
        candidates[[
            "symbol",
            "strike_price",
            "option_type",
            "forecast_vol",
            "bid_iv",
            "ask_iv",
            "long_vol_spread",
            "short_vol_spread",
            "signal"
        ]]
        .sort_values("strike_price")
        .to_string(index=False)
    )


# ====================================
# 6. PORTFOLIO CONSTRUCTION
# ====================================

def build_portfolio(analyzed, spot_price):

    straddle = construct_long_straddle(
        analyzed,
        spot_price
    )

    print_section("SELECTED STRADDLE")

    if straddle.empty:
        print("No eligible straddle found.")
        return

    print(
        straddle[[
            "symbol",
            "expiration_date",
            "strike_price",
            "option_type",
            "ask_price",
            "mid_iv",
            "long_vol_spread"
        ]].to_string(index=False)
    )

    entry_cost = (
        straddle["ask_price"].sum()
        * CONTRACT_MULTIPLIER
    )

    print(
        f"\nPremium Per Straddle: "
        f"${entry_cost:,.2f}"
    )

    # Calculate Greeks for one straddle

    unit_greeks = calculate_portfolio_greeks(
        straddle,
        spot_price,
        RISK_FREE_RATE,
        DIVIDEND_YIELD,
        multiplier=CONTRACT_MULTIPLIER
    )

    print_section("GREEKS PER STRADDLE")
    print_metrics(unit_greeks)

    # Determine position size

    sizing = calculate_position_size(
        straddle,
        unit_greeks,
        spot_price,
        portfolio_nav=PORTFOLIO_NAV,
        max_premium_pct=MAX_PREMIUM_PCT,
        max_hedge_pct=MAX_HEDGE_PCT,
        max_theta_pct=MAX_THETA_PCT,
        max_vega=MAX_VEGA,
        max_straddles=MAX_STRADDLES,
        multiplier=CONTRACT_MULTIPLIER
    )

    print_section("POSITION SIZING")
    print_metrics(sizing)

    position_size = sizing["position_size"]

    if position_size == 0:
        print("\nTrade rejected by risk limits.")
        return

    # Scale Greeks to actual position size

    portfolio_greeks = (
        unit_greeks * position_size
    )

    print_section("TOTAL OPTION GREEKS")
    print_metrics(portfolio_greeks)

    # Establish initial delta hedge

    hedge = calculate_delta_hedge(
        portfolio_greeks,
        spot_price
    )

    print_section("INITIAL DELTA HEDGE")
    print_metrics(hedge)

    hedge_budget = (
        PORTFOLIO_NAV * MAX_HEDGE_PCT
    )

    if hedge["hedge_notional"] > hedge_budget:
        print(
            "\nTrade rejected: "
            "hedge limit exceeded."
        )
        return

    # Optional hedge decision tests

    if RUN_TESTS:

        test_hedge_rebalancing(
            portfolio_greeks,
            spot_price
        )

    # Print final trade plan

    print_section("TRADE PLAN")

    print("Strategy: LONG STRADDLE")
    print(f"Straddles: {position_size}")
    print(f"Call Contracts: {position_size}")
    print(f"Put Contracts: {position_size}")

    print(
        f"Total Premium: "
        f"${sizing['total_premium']:,.2f}"
    )

    print(
        f"Hedge Shares: "
        f"{hedge['hedge_shares']}"
    )

    print(
        f"Hedge Action: "
        f"{hedge['hedge_action']}"
    )

    print(
        f"Residual Delta: "
        f"{hedge['residual_delta']:.4f}"
    )

    print("Status: RESEARCH ONLY")

        # ====================================
    # PAPER TRADING
    # ====================================

    if RUN_PAPER_TRADING:

        paper_order = submit_paper_straddle(
            straddle=straddle,
            submit=SUBMIT_PAPER_ORDERS
        )

        if paper_order is not None:
            print("Check paper order status before hedging.")

    # Run dynamic hedging and P&L simulation

    if RUN_SIMULATION:

        return test_hedge_simulation(
            straddle,
            spot_price,
            position_size
        )


# ====================================
# 7. HEDGE REBALANCING TESTS
# ====================================

def test_hedge_rebalancing(
    portfolio_greeks,
    spot_price
):

    for simulated_delta in [17.5, -8.2, 8.0]:

        simulated_greeks = (
            portfolio_greeks.copy()
        )

        simulated_greeks["delta"] = (
            simulated_delta
        )

        rebalance = calculate_hedge_rebalance(
            simulated_greeks,
            spot_price,
            current_hedge_shares=-6,
            delta_threshold=DELTA_THRESHOLD
        )

        print_section(
            f"SIMULATED DELTA: {simulated_delta}"
        )

        print_metrics(rebalance)


# ====================================
# 8. DYNAMIC HEDGING AND P&L
# ====================================

def test_hedge_simulation(
    straddle,
    spot_price,
    position_size
):


    # Construct deterministic spot price path

    price_path = (
        spot_price * SIMULATION_PRICE_PATH
    )

    # Simulate dynamic delta hedging

    simulation = simulate_delta_hedging(
        positions=straddle,
        price_path=price_path,
        r=RISK_FREE_RATE,
        q=DIVIDEND_YIELD,
        delta_threshold=DELTA_THRESHOLD,
        num_straddles=position_size,
        spread_bps=STOCK_SPREAD_BPS,
        slippage_bps=STOCK_SLIPPAGE_BPS,
        commission_per_share=COMMISSION_PER_SHARE,
        multiplier=CONTRACT_MULTIPLIER
    )

    if simulation.empty:
        print("No simulation results.")
        return simulation

    # Initial options premium paid at ask

    initial_premium = (
        straddle["ask_price"].sum()
        * CONTRACT_MULTIPLIER
        * position_size
    )

    pnl_records = []

    # Calculate option value at each timestep

    for _, row in simulation.iterrows():

        positions = straddle.copy()

        positions["T"] = (
            straddle["T"]
            - row["day"] / 365
        )

        option_value = calculate_option_value(
            positions=positions,
            spot_price=row["spot_price"],
            r=RISK_FREE_RATE,
            q=DIVIDEND_YIELD,
            num_straddles=position_size,
            multiplier=CONTRACT_MULTIPLIER
        )

        pnl = calculate_strategy_pnl(
            option_value=option_value,
            initial_premium=initial_premium,
            hedge_pnl=row["hedge_pnl"],
            transaction_costs=row["transaction_costs"]
        )

        pnl_records.append(pnl)

    # Attach P&L results to hedge simulation

    pnl_df = pd.DataFrame(pnl_records)

    for column in pnl_df.columns:

        simulation[column] = (
            pnl_df[column].to_numpy()
        )

    # Calculate incremental daily P&L

    simulation["daily_pnl"] = (
        simulation["total_pnl"].diff()
    )

    simulation.loc[
        simulation.index[0],
        "daily_pnl"
    ] = simulation.iloc[0]["total_pnl"]

    # Calculate return relative to portfolio NAV

    simulation["return_on_nav"] = (
        simulation["total_pnl"]
        / PORTFOLIO_NAV
    )

    # Calculate strategy drawdown in dollars
    # Include zero P&L before trade initiation

    running_peak = (
        simulation["total_pnl"]
        .cummax()
        .clip(lower=0)
    )

    simulation["drawdown"] = (
        simulation["total_pnl"]
        - running_peak
    )

    # ====================================
    # HEDGE REPORT
    # ====================================

    print_section("DELTA HEDGING SIMULATION")

    print(
        simulation[[
            "day",
            "spot_price",
            "option_delta",
            "shares_traded",
            "hedge_shares",
            "residual_delta"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # ====================================
    # GREEKS REPORT
    # ====================================

    print_section("PORTFOLIO GREEKS SIMULATION")

    print(
        simulation[[
            "day",
            "spot_price",
            "T",
            "gamma",
            "vega",
            "theta"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # ====================================
    # P&L REPORT
    # ====================================

    print_section("STRATEGY P&L")

    print(
        simulation[[
            "day",
            "spot_price",
            "option_value",
            "option_pnl",
            "hedge_pnl",
            "daily_pnl",
            "total_pnl"
        ]]
        .round(2)
        .to_string(index=False)
    )

    # ====================================
    # SIMULATION SUMMARY
    # ====================================

    final = simulation.iloc[-1]

    total_shares_traded = (
        simulation["shares_traded"]
        .abs()
        .sum()
    )

    number_of_rebalances = (
        simulation.iloc[1:]["shares_traded"]
        != 0
    ).sum()

    max_drawdown = (
        simulation["drawdown"].min()
    )

    unhedged_pnl = final["option_pnl"]

    hedged_pnl = final["total_pnl"]

    hedge_benefit = (
        hedged_pnl - unhedged_pnl
    )

    print_section("SIMULATION SUMMARY")

    print(
        f"Simulation Days: "
        f"{int(final['day'])}"
    )

    print(
        f"Initial SPY Price: "
        f"${spot_price:,.2f}"
    )

    print(
        f"Final SPY Price: "
        f"${final['spot_price']:,.2f}"
    )

    print(
        f"Underlying Return: "
        f"{final['spot_price'] / spot_price - 1:.2%}"
    )

    print(
        f"Initial Premium: "
        f"${initial_premium:,.2f}"
    )

    print(
        f"Final Option Value: "
        f"${final['option_value']:,.2f}"
    )

    print(
        f"Option P&L: "
        f"${final['option_pnl']:+,.2f}"
    )

    print(
        f"Hedge P&L: "
        f"${final['hedge_pnl']:+,.2f}"
    )

    print(
        f"Transaction Costs: "
        f"${final['transaction_costs']:,.2f}"
    )

    print(
        f"Total P&L: "
        f"${final['total_pnl']:+,.2f}"
    )

    print(
        f"Return on Premium: "
        f"{final['return_on_premium']:+.2%}"
    )

    print(
        f"Return on NAV: "
        f"{final['return_on_nav']:+.2%}"
    )

    print(
        f"Maximum Drawdown: "
        f"${max_drawdown:,.2f}"
    )

    print(
        f"Total Shares Traded: "
        f"{total_shares_traded:,.0f}"
    )

    print(
        f"Number of Rebalances: "
        f"{number_of_rebalances}"
    )

    # ====================================
    # HEDGED VS UNHEDGED COMPARISON
    # ====================================

    print_section("HEDGE PERFORMANCE")

    print(
        f"Unhedged Straddle P&L: "
        f"${unhedged_pnl:+,.2f}"
    )

    print(
        f"Delta-Hedged Straddle P&L: "
        f"${hedged_pnl:+,.2f}"
    )

    print(
        f"Net Hedging Contribution: "
        f"${hedge_benefit:+,.2f}"
    )

    # ====================================
    # GREEK P&L ATTRIBUTION
    # ====================================

    validate_simulation(simulation)

    attribution = calculate_pnl_attribution(simulation)

    print_section("DAILY GREEK P&L ATTRIBUTION")

    print(
        attribution[[
            "day",
            "delta_pnl",
            "gamma_pnl",
            "theta_pnl",
            "vega_pnl",
            "entry_pnl",
            "cost_pnl",
            "explained_pnl",
            "residual_pnl",
            "daily_pnl"
        ]]
        .round(2)
        .to_string(index=False)
    )

    summary = summarize_pnl_attribution(attribution)

    print_section("CUMULATIVE P&L ATTRIBUTION")
    print_metrics(summary)

    print_section("ATTRIBUTION VALIDATION")

    assert validate_pnl_attribution(attribution)

    print("P&L Reconciliation: PASS")

    # ====================================
    # HEDGE THRESHOLD OPTIMIZATION
    # ====================================

    if RUN_HEDGE_OPTIMIZATION:

        optimization = evaluate_hedge_thresholds(
            positions=straddle,
            price_path=price_path,
            r=RISK_FREE_RATE,
            q=DIVIDEND_YIELD,
            thresholds=DELTA_THRESHOLDS,
            num_straddles=position_size,
            spread_bps=STOCK_SPREAD_BPS,
            slippage_bps=STOCK_SLIPPAGE_BPS,
            commission_per_share=COMMISSION_PER_SHARE,
            multiplier=CONTRACT_MULTIPLIER
        )

        if not optimization.empty:

            print_section("HEDGE THRESHOLD COMPARISON")

            print(
                optimization.round(4)
                .to_string(index=False)
            )

            best = optimization.loc[
                optimization["total_pnl"].idxmax()
            ]

            print_section("HIGHEST P&L THRESHOLD")

            print_metrics(best)

    
    # ====================================
    # VECTORIZED MONTE CARLO
    # ====================================

    if RUN_MONTE_CARLO:

        start_time = perf_counter()

        forecast_vol = straddle["forecast_vol"].mean()
        initial_iv = straddle["mid_iv"].mean()

        start_date = datetime.now(
            ZoneInfo("America/New_York")
        ).date()

        dates = generate_trading_dates(
            start_date,
            MC_DAYS
        )

        # Generate correlated spot and IV paths

        price_paths, iv_paths = generate_correlated_paths(
            spot_price=spot_price,
            realized_vol=forecast_vol,
            initial_iv=initial_iv,
            long_run_iv=LONG_RUN_IV,
            kappa=IV_MEAN_REVERSION,
            vol_of_vol=VOL_OF_VOL,
            correlation=SPOT_IV_CORRELATION,
            days=MC_DAYS,
            simulations=MC_SIMULATIONS,
            mu=MC_DRIFT,
            seed=MC_SEED
        )

        # ====================================
        # MONTE CARLO CONFIGURATION
        # ====================================

        print_section("MONTE CARLO CONFIGURATION")

        print(f"Simulations: {MC_SIMULATIONS:,}")
        print(f"Straddles: {position_size}")
        print(f"Trading Days: {MC_DAYS}")
        print(f"Calendar Days: {(dates[-1] - dates[0]).days}")
        print(f"Forecast RV: {forecast_vol:.2%}")
        print(f"Initial IV: {initial_iv:.2%}")
        print(f"Long-Run IV: {LONG_RUN_IV:.2%}")
        print(f"IV Mean Reversion: {IV_MEAN_REVERSION:.2f}")
        print(f"Vol of Vol: {VOL_OF_VOL:.2f}")
        print(f"Spot-IV Correlation: {SPOT_IV_CORRELATION:.2f}")

        # ====================================
        # PATH DIAGNOSTICS
        # ====================================

        spot_returns = np.diff(
            np.log(price_paths),
            axis=1
        )

        iv_returns = np.diff(
            np.log(iv_paths),
            axis=1
        )

        observed_correlation = np.corrcoef(
            spot_returns.ravel(),
            iv_returns.ravel()
        )[0, 1]

        simulated_rv = np.sqrt(
            np.mean(spot_returns**2) * 252
        )

        print_section("PATH DIAGNOSTICS")

        print(f"Simulated RV: {simulated_rv:.2%}")
        print(f"Observed Spot-IV Correlation: {observed_correlation:.4f}")
        print(f"Mean Final IV: {iv_paths[:, -1].mean():.2%}")
        print(f"Median Final IV: {np.median(iv_paths[:, -1]):.2%}")
        print(f"Final IV Std: {iv_paths[:, -1].std():.2%}")

        print(
            f"5th Percentile IV: "
            f"{np.quantile(iv_paths[:, -1], 0.05):.2%}"
        )

        print(
            f"95th Percentile IV: "
            f"{np.quantile(iv_paths[:, -1], 0.95):.2%}"
        )

        # ====================================
        # SIMULATION SCENARIOS
        # ====================================

        mc_scenarios = {
            "CONSTANT IV": None
        }

        if RUN_DYNAMIC_IV:
            mc_scenarios["DYNAMIC IV"] = iv_paths

        scenario_summaries = {}

        for scenario, simulated_iv in mc_scenarios.items():

            mc_results = run_vectorized_monte_carlo(
                positions=straddle,
                price_paths=price_paths,
                dates=dates,
                r=RISK_FREE_RATE,
                q=DIVIDEND_YIELD,
                thresholds=DELTA_THRESHOLDS,
                num_straddles=position_size,
                spread_bps=STOCK_SPREAD_BPS,
                slippage_bps=STOCK_SLIPPAGE_BPS,
                commission_per_share=COMMISSION_PER_SHARE,
                multiplier=CONTRACT_MULTIPLIER,
                iv_paths=simulated_iv
            )

            mc_summary = summarize_monte_carlo(
                mc_results
            )

            scenario_summaries[scenario] = mc_summary

            print_section(f"MONTE CARLO: {scenario}")

            print(
                mc_summary.round(4)
                .to_string(index=False)
            )

            best = mc_summary.loc[
                mc_summary["pnl_to_risk"].idxmax()
            ]

            print_section(
                f"BEST THRESHOLD: {scenario}"
            )

            print_metrics(best)

        # ====================================
        # CONSTANT VS DYNAMIC IV COMPARISON
        # ====================================

        if RUN_DYNAMIC_IV:

            constant = scenario_summaries[
                "CONSTANT IV"
            ]

            dynamic = scenario_summaries[
                "DYNAMIC IV"
            ]

            comparison = constant.merge(
                dynamic,
                on="delta_threshold",
                suffixes=("_constant", "_dynamic")
            )

            comparison["pnl_change"] = (
                comparison["expected_pnl_dynamic"]
                - comparison["expected_pnl_constant"]
            )

            comparison["risk_change"] = (
                comparison["pnl_std_dynamic"]
                - comparison["pnl_std_constant"]
            )

            comparison["cvar_change"] = (
                comparison["cvar_95_dynamic"]
                - comparison["cvar_95_constant"]
            )

            print_section("IMPLIED VOLATILITY IMPACT")

            print(
                comparison[[
                    "delta_threshold",
                    "expected_pnl_constant",
                    "expected_pnl_dynamic",
                    "pnl_change",
                    "risk_change",
                    "cvar_change",
                    "pnl_to_risk_constant",
                    "pnl_to_risk_dynamic"
                ]]
                .round(4)
                .to_string(index=False)
            )

        elapsed_time = perf_counter() - start_time

        print(f"\nRuntime: {elapsed_time:.3f} seconds")

    return attribution


# ====================================
# 9. SIMULATION VALIDATION
# ====================================

def validate_simulation(simulation):

    print_section("SIMULATION VALIDATION")

    checks = {

        "Initial Hedge P&L": np.isclose(
            simulation.iloc[0]["hedge_pnl"],
            0
        ),

        "P&L Accounting": np.allclose(
            simulation["total_pnl"],
            simulation["option_pnl"]
            + simulation["hedge_pnl"]
            - simulation["transaction_costs"]
        ),

        "Delta Accounting": np.allclose(
            simulation["residual_delta"],
            simulation["option_delta"]
            + simulation["hedge_shares"]
        ),

        "Hedge Position Accounting": np.allclose(
            simulation["hedge_shares"],
            simulation["shares_traded"].cumsum()
        ),

        "Hedge Cash Flow Accounting": np.allclose(
            simulation["cumulative_hedge_cash"],
            simulation["hedge_cash_flow"].cumsum()
        ),

        "Hedge Mark-to-Market": np.allclose(
            simulation["hedge_pnl"],
            simulation["cumulative_hedge_cash"]
            + simulation["hedge_shares"]
            * simulation["spot_price"]
        ),

        "Daily P&L Accounting": np.isclose(
            simulation["daily_pnl"].sum(),
            simulation.iloc[-1]["total_pnl"]
        ),

        "Delta Threshold": (
            simulation["residual_delta"].abs()
            < DELTA_THRESHOLD
        ).all(),

        "Positive Gamma": (
            simulation["gamma"] > 0
        ).all(),

        "Positive Vega": (
            simulation["vega"] > 0
        ).all(),

        "Time Decay": (
            simulation["T"].diff().dropna() < 0
        ).all(),

        "Transaction Cost Accounting": np.allclose(
            simulation["transaction_costs"],
            simulation["daily_transaction_cost"].cumsum()
        ),

        "Net Hedge P&L Accounting": np.allclose(
            simulation["net_hedge_pnl"],
            simulation["hedge_pnl"]
            - simulation["transaction_costs"]
        ),

        "Nonnegative Execution Costs": (
            simulation["daily_transaction_cost"] >= 0
        ).all(),
    }

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name}: {status}")

    if all(checks.values()):

        print(
            "\nAll simulation validation checks passed."
        )

    else:

        raise AssertionError(
            "One or more simulation checks failed."
        )


# ====================================
# 10. MAIN EXECUTION
# ====================================

def main():

    print_section(
        "EQUITY DERIVATIVES TRADING ENGINE"
    )

    spot_price, analyzed = analyze_market()

    if analyzed.empty:

        print(
            "No contracts available for analysis."
        )

        return

    report_market(analyzed)

    if DEBUG:

        report_diagnostics(analyzed)

    build_portfolio(
        analyzed,
        spot_price
    )


if __name__ == "__main__":
    main()
