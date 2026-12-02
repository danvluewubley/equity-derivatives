import numpy as np


def calculate_execution(
    spot_price,
    shares_to_trade,
    spread_bps=1.0,
    slippage_bps=0.5,
    commission_per_share=0.0
):
    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Invalid spot price.")

    if not np.isfinite(shares_to_trade):
        raise ValueError("Invalid share quantity.")

    for cost in [spread_bps, slippage_bps, commission_per_share]:
        if not np.isfinite(cost) or cost < 0:
            raise ValueError("Execution costs must be finite and nonnegative.")

    if shares_to_trade == 0:
        return {
            "execution_price": spot_price,
            "trade_notional": 0.0,
            "spread_cost": 0.0,
            "slippage_cost": 0.0,
            "commission": 0.0,
            "total_cost": 0.0
        }

    quantity = abs(shares_to_trade)

    # Convert basis points into dollar costs per share
    half_spread = spot_price * spread_bps / 20_000
    slippage = spot_price * slippage_bps / 10_000

    # Buy above mid; sell below mid
    direction = np.sign(shares_to_trade)

    execution_price = (
        spot_price
        + direction * (half_spread + slippage)
    )

    spread_cost = quantity * half_spread
    slippage_cost = quantity * slippage
    commission = quantity * commission_per_share

    total_cost = (
        spread_cost
        + slippage_cost
        + commission
    )

    return {
        "execution_price": execution_price,
        "trade_notional": quantity * execution_price,
        "spread_cost": spread_cost,
        "slippage_cost": slippage_cost,
        "commission": commission,
        "total_cost": total_cost
    }