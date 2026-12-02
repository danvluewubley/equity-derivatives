from equity_derivatives.core.pricing import call_price, put_price


def calculate_option_value(
    positions,
    spot_price,
    r,
    q,
    num_straddles=1,
    multiplier=100
):
    total_value = 0.0

    for _, row in positions.iterrows():

        S = spot_price
        K = row["strike_price"]
        T = row["T"]
        sigma = row["mid_iv"]

        if row["option_type"] == "call":
            price = call_price(S, K, T, r, sigma, q)

        elif row["option_type"] == "put":
            price = put_price(S, K, T, r, sigma, q)

        else:
            raise ValueError("Invalid option type.")

        total_value += price * multiplier

    return total_value * num_straddles


def calculate_strategy_pnl(
    option_value,
    initial_premium,
    hedge_pnl,
    transaction_costs=0.0
):
    option_pnl = option_value - initial_premium

    total_pnl = (
        option_pnl
        + hedge_pnl
        - transaction_costs
    )

    return {
        "option_value": option_value,
        "option_pnl": option_pnl,
        "hedge_pnl": hedge_pnl,
        "transaction_costs": transaction_costs,
        "total_pnl": total_pnl,
        "return_on_premium": total_pnl / initial_premium
    }