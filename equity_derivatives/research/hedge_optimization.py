import numpy as np
import pandas as pd

from equity_derivatives.research.hedge_simulation import simulate_delta_hedging

from equity_derivatives.core.pnl import (
    calculate_option_value,
    calculate_strategy_pnl
)


def evaluate_hedge_thresholds(
    positions,
    price_path,
    r,
    q,
    thresholds=(1, 2, 3, 5, 7, 10, 15, 20, 30),
    num_straddles=1,
    spread_bps=1.0,
    slippage_bps=0.5,
    commission_per_share=0.0,
    multiplier=100
):

    results = []

    initial_premium = (
        positions["ask_price"].sum()
        * multiplier
        * num_straddles
    )

    for threshold in thresholds:

        simulation = simulate_delta_hedging(
            positions=positions,
            price_path=price_path,
            r=r,
            q=q,
            delta_threshold=threshold,
            num_straddles=num_straddles,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            commission_per_share=commission_per_share,
            multiplier=multiplier
        )

        if simulation.empty:
            continue

        pnl_records = []

        for _, row in simulation.iterrows():

            current_positions = positions.copy()

            current_positions["T"] = (
                positions["T"] - row["day"] / 365
            )

            option_value = calculate_option_value(
                positions=current_positions,
                spot_price=row["spot_price"],
                r=r,
                q=q,
                num_straddles=num_straddles,
                multiplier=multiplier
            )

            pnl = calculate_strategy_pnl(
                option_value=option_value,
                initial_premium=initial_premium,
                hedge_pnl=row["hedge_pnl"],
                transaction_costs=row["transaction_costs"]
            )

            pnl_records.append(pnl)

        pnl_df = pd.DataFrame(pnl_records)

        for column in pnl_df.columns:
            simulation[column] = pnl_df[column].to_numpy()

        # Calculate drawdown

        running_peak = (
            simulation["total_pnl"]
            .cummax()
            .clip(lower=0)
        )

        drawdown = (
            simulation["total_pnl"] - running_peak
        )

        final = simulation.iloc[-1]

        # Delta exposure before rebalancing

        previous_hedge = (
            simulation["hedge_shares"]
            .shift(1)
            .fillna(0)
        )

        pre_hedge_delta = (
            simulation["option_delta"]
            + previous_hedge
        )

        results.append({

            "delta_threshold": threshold,

            "option_pnl": final["option_pnl"],

            "gross_hedge_pnl": final["hedge_pnl"],

            "execution_costs": final["transaction_costs"],

            "net_hedge_pnl": final["net_hedge_pnl"],

            "total_pnl": final["total_pnl"],

            "return_on_premium": (
                final["return_on_premium"]
            ),

            "rebalances": (
                simulation.iloc[1:]["shares_traded"] != 0
            ).sum(),

            "shares_traded": (
                simulation["shares_traded"].abs().sum()
            ),

            "avg_abs_delta": (
                simulation["residual_delta"].abs().mean()
            ),

            "max_abs_delta": (
                simulation["residual_delta"].abs().max()
            ),

            "max_pre_hedge_delta": (
                pre_hedge_delta.abs().max()
            ),

            "max_drawdown": drawdown.min()
        })

    return pd.DataFrame(results)