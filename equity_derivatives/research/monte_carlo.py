import numpy as np
import pandas as pd

from equity_derivatives.research.hedge_optimization import evaluate_hedge_thresholds


def generate_price_paths(
    spot_price,
    volatility,
    days=21,
    simulations=1000,
    mu=0.0,
    seed=42
):
    rng = np.random.default_rng(seed)

    dt = 1 / 252

    shocks = rng.standard_normal(
        (simulations, days)
    )

    log_returns = (
        (mu - 0.5 * volatility**2) * dt
        + volatility * np.sqrt(dt) * shocks
    )

    cumulative_returns = np.cumsum(
        log_returns,
        axis=1
    )

    paths = spot_price * np.exp(
        cumulative_returns
    )

    initial_prices = np.full(
        (simulations, 1),
        spot_price
    )

    return np.concatenate(
        [initial_prices, paths],
        axis=1
    )


def run_monte_carlo(
    positions,
    price_paths,
    r,
    q,
    thresholds=(1, 5, 10, 15, 20, 30),
    num_straddles=1,
    spread_bps=1.0,
    slippage_bps=0.5,
    commission_per_share=0.0,
    multiplier=100
):
    results = []

    for simulation_id, price_path in enumerate(
        price_paths
    ):

        result = evaluate_hedge_thresholds(
            positions=positions,
            price_path=price_path,
            r=r,
            q=q,
            thresholds=thresholds,
            num_straddles=num_straddles,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            commission_per_share=commission_per_share,
            multiplier=multiplier
        )

        if not result.empty:

            result["simulation_id"] = simulation_id

            results.append(result)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True
    )


def summarize_monte_carlo(results):

    summaries = []

    for threshold, group in results.groupby(
        "delta_threshold"
    ):

        pnl = group["total_pnl"]

        expected_pnl = pnl.mean()
        pnl_std = pnl.std()

        percentile_5 = pnl.quantile(0.05)

        # Average P&L of the worst 5% of simulations
        tail_count = max(
            1,
            int(np.ceil(len(pnl) * 0.05))
        )

        tail_pnl = pnl.nsmallest(tail_count).mean()

        summaries.append({

            "delta_threshold": threshold,

            "simulations": len(pnl),

            "expected_pnl": expected_pnl,

            "median_pnl": pnl.median(),

            "pnl_std": pnl_std,

            "probability_of_loss": (
                (pnl < 0).mean()
            ),

            "var_95": -percentile_5,

            "cvar_95": -tail_pnl,

            "expected_return": (
                group["return_on_premium"].mean()
            ),

            "pnl_to_risk": (
                expected_pnl / pnl_std
                if pnl_std > 0
                else np.nan
            ),

            "avg_execution_cost": (
                group["execution_costs"].mean()
            ),

            "avg_rebalances": (
                group["rebalances"].mean()
            ),

            "avg_abs_delta": (
                group["avg_abs_delta"].mean()
            ),

            "avg_max_drawdown": (
                group["max_drawdown"].mean()
            )
        })

    return pd.DataFrame(summaries)