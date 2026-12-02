
import numpy as np


# ====================================
# MIDPOINT MARK-TO-MARKET
# ====================================

def calculate_midpoint_pnl(
    positions,
    fills,
    spot_price,
    hedge_shares
):

    option_fills = fills[
        fills["multiplier"] == 100
    ]

    stock_fills = fills[
        fills["symbol"] == "SPY"
    ]

    option_cash_flow = (
        option_fills["cash_flow"].sum()
    )

    stock_cash_flow = (
        stock_fills["cash_flow"].sum()
    )

    option_market_value = (
        positions["quantity"]
        * positions["mid_price"]
        * 100
    ).sum()

    stock_market_value = (
        hedge_shares * spot_price
    )

    option_pnl = (
        option_cash_flow
        + option_market_value
    )

    hedge_pnl = (
        stock_cash_flow
        + stock_market_value
    )

    total_pnl = option_pnl + hedge_pnl

    return {
        "option_market_value": float(option_market_value),
        "stock_market_value": float(stock_market_value),
        "option_pnl": float(option_pnl),
        "hedge_pnl": float(hedge_pnl),
        "total_pnl": float(total_pnl)
    }


# ====================================
# LEG-SPECIFIC VEGA
# ====================================

def calculate_leg_vega(
    S,
    K,
    T,
    r,
    sigma,
    q,
    quantity=1,
    multiplier=100
):

    if min(S, K, T, sigma) <= 0:
        raise ValueError("Invalid pricing inputs.")

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * np.sqrt(T))

    normal_pdf = (
        np.exp(-0.5 * d1 ** 2)
        / np.sqrt(2 * np.pi)
    )

    vega = (
        S
        * np.exp(-q * T)
        * normal_pdf
        * np.sqrt(T)
    )

    # Dollar exposure per one volatility point

    return (
        vega
        * quantity
        * multiplier
        / 100
    )


def calculate_portfolio_leg_vegas(
    positions,
    spot_price,
    r=0.04,
    q=0.012
):

    vegas = {
        "call": 0.0,
        "put": 0.0
    }

    for _, position in positions.iterrows():

        vega = calculate_leg_vega(
            S=spot_price,
            K=position["strike_price"],
            T=position["T"],
            r=r,
            sigma=position["mid_iv"],
            q=q,
            quantity=position["quantity"]
        )

        vegas[position["option_type"]] += vega

    return {
        "call_vega": vegas["call"],
        "put_vega": vegas["put"],
        "total_vega": sum(vegas.values())
    }


def calculate_liquidation_pnl(
    positions,
    fills,
    stock_bid,
    stock_ask,
    hedge_shares
):

    if not 0 < stock_bid <= stock_ask:
        raise ValueError("Invalid stock quote.")

    option_cash_flow = fills.loc[
        fills["multiplier"] == 100,
        "cash_flow"
    ].sum()

    stock_cash_flow = fills.loc[
        fills["symbol"] == "SPY",
        "cash_flow"
    ].sum()

    option_liquidation_value = 0.0

    for _, position in positions.iterrows():

        quantity = position["quantity"]

        bid = position["bid_price"]
        ask = position["ask_price"]

        if not 0 <= bid <= ask:
            raise ValueError("Invalid option quote.")

        # Sell long options at bid.
        # Buy back short options at ask.

        liquidation_price = (
            bid if quantity > 0 else ask
        )

        option_liquidation_value += (
            quantity
            * liquidation_price
            * 100
        )

    # Close long stock at bid.
    # Cover short stock at ask.

    stock_liquidation_price = (
        stock_bid
        if hedge_shares >= 0
        else stock_ask
    )

    stock_liquidation_value = (
        hedge_shares
        * stock_liquidation_price
    )

    option_pnl = (
        option_cash_flow
        + option_liquidation_value
    )

    hedge_pnl = (
        stock_cash_flow
        + stock_liquidation_value
    )

    return {
        "option_pnl": float(option_pnl),
        "hedge_pnl": float(hedge_pnl),
        "total_pnl": float(option_pnl + hedge_pnl)
    }
