import numpy as np
import pandas as pd
from equity_derivatives.core.greeks import (call_delta, put_delta, gamma, vega, call_theta, put_theta, call_rho, put_rho)

def construct_long_straddle(options, spot_price):
    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be finite and positive.")

    if options.empty:
        return options.copy()

    eligible = options[
        options["signal"] == "LONG_VOL"
    ].copy()

    candidates = []

    for (expiration, strike), group in eligible.groupby(
        ["expiration_date", "strike_price"]
    ):
        calls = group[group["option_type"] == "call"]
        puts = group[group["option_type"] == "put"]

        if not calls.empty and not puts.empty:

            pair = pd.concat([
                calls.nsmallest(1, "relative_spread"),
                puts.nsmallest(1, "relative_spread")
            ])

            candidates.append({
                "distance": abs(strike - spot_price),
                "pair": pair
            })

    if not candidates:
        return options.iloc[0:0].copy()

    best = min(candidates, key=lambda x: x["distance"])

    return best["pair"].reset_index(drop=True)

def calculate_portfolio_greeks(
    positions, spot_price, r, q, multiplier=100
):
    totals = pd.Series({
        "delta": 0.0,
        "gamma": 0.0,
        "vega": 0.0,
        "theta": 0.0,
        "rho": 0.0
    })

    for _, row in positions.iterrows():
        S = spot_price
        K = row["strike_price"]
        T = row["T"]
        sigma = row["mid_iv"]
        option_type = row["option_type"]

        if option_type == "call":
            delta_value = call_delta(S, K, T, r, sigma, q)
            theta_value = call_theta(S, K, T, r, sigma, q)
            rho_value = call_rho(S, K, T, r, sigma, q)

        elif option_type == "put":
            delta_value = put_delta(S, K, T, r, sigma, q)
            theta_value = put_theta(S, K, T, r, sigma, q)
            rho_value = put_rho(S, K, T, r, sigma, q)

        else:
            raise ValueError(f"Invalid option type: {option_type}")

        totals["delta"] += delta_value * multiplier
        totals["gamma"] += gamma(S, K, T, r, sigma, q) * multiplier
        totals["vega"] += vega(S, K, T, r, sigma, q) * multiplier
        totals["theta"] += theta_value * multiplier
        totals["rho"] += rho_value * multiplier

    return totals

def calculate_delta_hedge(
    portfolio_greeks, spot_price, whole_shares=True
):
    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be finite and positive.")

    delta = portfolio_greeks["delta"]

    if not np.isfinite(delta):
        raise ValueError("Portfolio delta must be finite.")

    hedge_shares = -delta

    if whole_shares:
        hedge_shares = int(round(hedge_shares))

    residual_delta = delta + hedge_shares
    hedge_notional = abs(hedge_shares) * spot_price

    if hedge_shares > 0:
        hedge_action = "BUY"
    elif hedge_shares < 0:
        hedge_action = "SHORT"
    else:
        hedge_action = "NONE"

    return {
        "option_delta": delta,
        "hedge_shares": hedge_shares,
        "residual_delta": residual_delta,
        "hedge_notional": hedge_notional,
        "hedge_action": hedge_action
    }

def calculate_hedge_rebalance(
    portfolio_greeks,
    spot_price,
    current_hedge_shares,
    delta_threshold=5,
    whole_shares=True
):
    if not np.isfinite(current_hedge_shares):
        raise ValueError("Current hedge shares must be finite.")

    if not np.isfinite(delta_threshold) or delta_threshold <= 0:
        raise ValueError("Delta threshold must be finite and positive.")

    hedge = calculate_delta_hedge(
        portfolio_greeks,
        spot_price,
        whole_shares
    )

    delta = hedge["option_delta"]
    target_hedge_shares = hedge["hedge_shares"]

    current_net_delta = delta + current_hedge_shares

    rebalance_required = (
        abs(current_net_delta) >= delta_threshold
        and target_hedge_shares != current_hedge_shares
    )

    if rebalance_required:
        shares_to_trade = (
            target_hedge_shares - current_hedge_shares
        )
    else:
        shares_to_trade = 0

    new_hedge_shares = current_hedge_shares + shares_to_trade

    residual_delta = delta + new_hedge_shares

    trade_notional = abs(shares_to_trade) * spot_price

    if shares_to_trade > 0:
        trade_action = "BUY"
    elif shares_to_trade < 0:
        trade_action = "SELL"
    else:
        trade_action = "NONE"

    return {
        "option_delta": delta,
        "current_hedge_shares": current_hedge_shares,
        "current_net_delta": current_net_delta,
        "target_hedge_shares": target_hedge_shares,
        "new_hedge_shares": new_hedge_shares,
        "shares_to_trade": shares_to_trade,
        "rebalance_required": rebalance_required,
        "residual_delta": residual_delta,
        "trade_notional": trade_notional,
        "trade_action": trade_action
    }

def calculate_position_size(
    straddle,
    portfolio_greeks,
    spot_price,
    portfolio_nav=100000,
    max_premium_pct=0.05,
    max_hedge_pct=0.10,
    max_theta_pct=0.001,
    max_vega=500,
    max_straddles=5,
    multiplier=100
):
    if not np.isfinite(portfolio_nav) or portfolio_nav <= 0:
        raise ValueError("Portfolio NAV must be finite and positive.")

    if not np.isfinite(max_premium_pct) or max_premium_pct <= 0:
        raise ValueError("Max premium percentage must be finite and positive.")

    if not np.isfinite(max_hedge_pct) or max_hedge_pct <= 0:
        raise ValueError("Max hedge percentage must be finite and positive.")

    if not np.isfinite(max_theta_pct) or max_theta_pct <= 0:
        raise ValueError("Max theta percentage must be finite and positive.")

    if not np.isfinite(max_vega) or max_vega <= 0:
        raise ValueError("Max vega must be finite and positive.")

    if not np.isfinite(max_straddles) or max_straddles <= 0:
        raise ValueError("Max straddles must be finite and positive.")

    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be finite and positive.")

    if straddle.empty:
        return {
            "position_size": 0,
            "binding_constraint": "no_position",
            "total_premium": 0.0
        }

    premium_per_straddle = straddle["ask_price"].sum() * multiplier

    hedge_per_straddle = (
        abs(portfolio_greeks["delta"]) * spot_price
    )

    theta_per_straddle = abs(portfolio_greeks["theta"])
    vega_per_straddle = abs(portfolio_greeks["vega"])

    exposures = [
        premium_per_straddle,
        hedge_per_straddle,
        theta_per_straddle,
        vega_per_straddle
    ]

    if not np.isfinite(exposures).all():
        raise ValueError("Position exposures must be finite.")

    if premium_per_straddle <= 0:
        raise ValueError("Straddle premium must be positive.")

    def risk_limit(budget, exposure):
        if exposure == 0:
            return np.inf

        return int(np.floor(budget / exposure))

    limits = {
        "premium_limit": risk_limit(
            portfolio_nav * max_premium_pct,
            premium_per_straddle
        ),
        "hedge_limit": risk_limit(
            portfolio_nav * max_hedge_pct,
            hedge_per_straddle
        ),
        "theta_limit": risk_limit(
            portfolio_nav * max_theta_pct,
            theta_per_straddle
        ),
        "vega_limit": risk_limit(
            max_vega,
            vega_per_straddle
        ),
        "contract_limit": int(max_straddles)
    }

    position_size = min(limits.values())

    binding_constraint = min(limits, key=limits.get)

    return {
        **limits,
        "position_size": position_size,
        "binding_constraint": binding_constraint,
        "premium_per_straddle": premium_per_straddle,
        "total_premium": position_size * premium_per_straddle,
        "total_hedge_notional": position_size * hedge_per_straddle,
        "total_theta": position_size * portfolio_greeks["theta"],
        "total_vega": position_size * portfolio_greeks["vega"]
    }