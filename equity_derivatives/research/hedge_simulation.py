import numpy as np
import pandas as pd

from equity_derivatives.core.portfolio import (
    calculate_portfolio_greeks,
    calculate_delta_hedge,
    calculate_hedge_rebalance
)

from equity_derivatives.core.execution import calculate_execution


def simulate_delta_hedging(
    positions,
    price_path,
    r,
    q,
    delta_threshold=5,
    num_straddles=1,
    spread_bps=1.0,
    slippage_bps=0.5,
    commission_per_share=0.0,
    multiplier=100
):
    positions = positions.copy()
    initial_T = positions["T"].copy()

    current_hedge_shares = 0
    cumulative_hedge_cash = 0.0
    cumulative_transaction_costs = 0.0

    records = []

    for day, spot_price in enumerate(price_path):

        # Update time to expiration
        positions["T"] = initial_T - day / 365

        if (positions["T"] <= 0).any():
            break

        # Recalculate portfolio Greeks
        greeks = calculate_portfolio_greeks(
            positions,
            spot_price,
            r,
            q,
            multiplier=multiplier
        ) * num_straddles

        # Establish initial hedge
        if day == 0:

            hedge = calculate_delta_hedge(
                greeks,
                spot_price
            )

            shares_to_trade = hedge["hedge_shares"]

        # Rebalance existing hedge
        else:

            hedge = calculate_hedge_rebalance(
                greeks,
                spot_price,
                current_hedge_shares,
                delta_threshold
            )

            shares_to_trade = hedge["shares_to_trade"]

        # Model execution costs
        execution = calculate_execution(
            spot_price=spot_price,
            shares_to_trade=shares_to_trade,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            commission_per_share=commission_per_share
        )

        daily_transaction_cost = execution["total_cost"]

        cumulative_transaction_costs += (
            daily_transaction_cost
        )

        # Update stock position
        current_hedge_shares += shares_to_trade

        # Gross hedge cash flow at reference spot
        hedge_cash_flow = (
            -shares_to_trade * spot_price
        )

        cumulative_hedge_cash += hedge_cash_flow

        # Mark stock hedge to market
        hedge_market_value = (
            current_hedge_shares * spot_price
        )

        # Gross hedge P&L before execution costs
        hedge_pnl = (
            cumulative_hedge_cash
            + hedge_market_value
        )

        net_hedge_pnl = (
            hedge_pnl
            - cumulative_transaction_costs
        )

        records.append({
            "day": day,
            "spot_price": spot_price,
            "T": positions["T"].min(),

            "option_delta": greeks["delta"],
            "gamma": greeks["gamma"],
            "vega": greeks["vega"],
            "theta": greeks["theta"],

            "shares_traded": shares_to_trade,
            "hedge_shares": current_hedge_shares,

            "residual_delta": (
                greeks["delta"]
                + current_hedge_shares
            ),

            "execution_price": execution["execution_price"],
            "spread_cost": execution["spread_cost"],
            "slippage_cost": execution["slippage_cost"],
            "commission": execution["commission"],

            "daily_transaction_cost": daily_transaction_cost,

            "transaction_costs": cumulative_transaction_costs,

            "hedge_cash_flow": hedge_cash_flow,
            "cumulative_hedge_cash": cumulative_hedge_cash,

            "hedge_pnl": hedge_pnl,
            "net_hedge_pnl": net_hedge_pnl
        })

    return pd.DataFrame(records)