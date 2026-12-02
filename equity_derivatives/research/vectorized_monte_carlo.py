
import numpy as np
import pandas as pd

from scipy.special import ndtr
import pandas_market_calendars as mcal


def generate_trading_dates(start_date, steps):

    calendar = mcal.get_calendar("NYSE")

    start = pd.Timestamp(start_date).normalize()

    schedule = calendar.schedule(
        start_date=start + pd.Timedelta(days=1),
        end_date=start + pd.Timedelta(days=steps * 3 + 30)
    )

    dates = pd.DatetimeIndex(
        [start] + list(schedule.index[:steps])
    )

    return dates


def vectorized_option_price_delta(
    S, K, T, r, sigma, q, option_type
):

    sqrt_T = np.sqrt(T)

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-r * T)

    if option_type == "call":

        price = (
            discounted_spot * ndtr(d1)
            - discounted_strike * ndtr(d2)
        )

        delta = np.exp(-q * T) * ndtr(d1)

    elif option_type == "put":

        price = (
            discounted_strike * ndtr(-d2)
            - discounted_spot * ndtr(-d1)
        )

        delta = (
            np.exp(-q * T)
            * (ndtr(d1) - 1)
        )

    else:
        raise ValueError("Invalid option type.")

    return price, delta


def calculate_vectorized_portfolio(
    positions,
    spot_prices,
    elapsed_days,
    r,
    q,
    num_straddles=1,
    multiplier=100,
    iv_scale=1.0
):

    option_value = np.zeros_like(
        spot_prices, dtype=float
    )

    option_delta = np.zeros_like(
        spot_prices, dtype=float
    )

    for _, row in positions.iterrows():

        T = row["T"] - elapsed_days / 365

        if T <= 0:
            raise ValueError(
                "Simulation reaches option expiration."
            )

        price, delta = vectorized_option_price_delta(
            S=spot_prices,
            K=row["strike_price"],
            T=T,
            r=r,
            sigma=row["mid_iv"] * iv_scale,
            q=q,
            option_type=row["option_type"]
        )

        option_value += price * multiplier
        option_delta += delta * multiplier

    return (
        option_value * num_straddles,
        option_delta * num_straddles
    )


def run_vectorized_monte_carlo(
    positions,
    price_paths,
    dates,
    r,
    q,
    thresholds=(1, 2, 3, 5, 7, 10, 15, 20, 30),
    num_straddles=1,
    spread_bps=1.0,
    slippage_bps=0.5,
    commission_per_share=0.0,
    multiplier=100,
    iv_paths=None
):

    price_paths = np.asarray(
        price_paths, dtype=float
    )

    dates = pd.DatetimeIndex(dates)

    if price_paths.ndim != 2:
        raise ValueError("Price paths must be two-dimensional.")

    if positions.empty:
        raise ValueError("No option positions supplied.")

    if not np.isfinite(price_paths).all() or (price_paths <= 0).any():
        raise ValueError("Prices must be finite and positive.")

    if len(dates) != price_paths.shape[1]:
        raise ValueError("Dates must match price path length.")

    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Dates must be strictly increasing.")

    if not np.isfinite(positions["mid_iv"]).all() or (
        positions["mid_iv"] <= 0
    ).any():
        raise ValueError("Implied volatility must be positive.")

    n_simulations, n_steps = price_paths.shape

    # Calculate elapsed calendar days for both scenarios
    elapsed_days = (
        dates - dates[0]
    ).days.to_numpy()

    # Handle constant or dynamic implied volatility
    if iv_paths is None:

        iv_scales = np.ones_like(price_paths)

    else:

        iv_paths = np.asarray(iv_paths, dtype=float)

        if iv_paths.shape != price_paths.shape:
            raise ValueError("IV and price path shapes must match.")

        if not np.isfinite(iv_paths).all() or (iv_paths <= 0).any():
            raise ValueError("IV must be finite and positive.")

        iv_scales = iv_paths / iv_paths[:, [0]]

    initial_premium = (
        positions["ask_price"].sum()
        * multiplier
        * num_straddles
    )

    if not np.isfinite(initial_premium) or initial_premium <= 0:
        raise ValueError("Initial premium must be positive.")

    # Precalculate option values and deltas.
    # These do not depend on hedge thresholds.

    option_values = np.zeros(
        (n_simulations, n_steps)
    )

    option_deltas = np.zeros(
        (n_simulations, n_steps)
    )

    for step in range(n_steps):

        option_values[:, step], option_deltas[:, step] = (
            calculate_vectorized_portfolio(
                positions=positions,
                spot_prices=price_paths[:, step],
                elapsed_days=elapsed_days[step],
                r=r,
                q=q,
                num_straddles=num_straddles,
                multiplier=multiplier,
                iv_scale=iv_scales[:, step]
            )
        )

    results = []

    for threshold in thresholds:

        hedge_shares = np.zeros(n_simulations)
        hedge_cash = np.zeros(n_simulations)
        cumulative_costs = np.zeros(n_simulations)

        rebalances = np.zeros(
            n_simulations, dtype=int
        )

        total_shares_traded = np.zeros(n_simulations)
        abs_delta_sum = np.zeros(n_simulations)
        max_abs_delta = np.zeros(n_simulations)
        max_pre_hedge_delta = np.zeros(n_simulations)

        peak_pnl = np.zeros(n_simulations)
        max_drawdown = np.zeros(n_simulations)

        for step in range(n_steps):

            S = price_paths[:, step]

            option_delta = option_deltas[:, step]

            current_net_delta = (
                option_delta + hedge_shares
            )

            max_pre_hedge_delta = np.maximum(
                max_pre_hedge_delta,
                np.abs(current_net_delta)
            )

            target_hedge = np.rint(
                -option_delta
            )

            if step == 0:

                shares_to_trade = (
                    target_hedge - hedge_shares
                )

            else:

                rebalance_required = (
                    np.abs(current_net_delta)
                    >= threshold
                )

                shares_to_trade = np.where(
                    rebalance_required,
                    target_hedge - hedge_shares,
                    0
                )

                rebalances += (
                    shares_to_trade != 0
                ).astype(int)

            # Execution costs

            quantity = np.abs(shares_to_trade)

            spread_cost = (
                quantity * S * spread_bps / 20_000
            )

            slippage_cost = (
                quantity * S * slippage_bps / 10_000
            )

            commission = (
                quantity * commission_per_share
            )

            daily_cost = (
                spread_cost
                + slippage_cost
                + commission
            )

            cumulative_costs += daily_cost

            # Update hedge positions and cash

            hedge_shares += shares_to_trade

            hedge_cash -= shares_to_trade * S

            total_shares_traded += quantity

            residual_delta = (
                option_delta + hedge_shares
            )

            abs_delta_sum += np.abs(
                residual_delta
            )

            max_abs_delta = np.maximum(
                max_abs_delta,
                np.abs(residual_delta)
            )

            # P&L accounting

            gross_hedge_pnl = (
                hedge_cash + hedge_shares * S
            )

            net_hedge_pnl = (
                gross_hedge_pnl
                - cumulative_costs
            )

            option_pnl = (
                option_values[:, step]
                - initial_premium
            )

            total_pnl = (
                option_pnl + net_hedge_pnl
            )

            # Drawdown tracking

            peak_pnl = np.maximum(
                peak_pnl,
                total_pnl
            )

            drawdown = total_pnl - peak_pnl

            max_drawdown = np.minimum(
                max_drawdown,
                drawdown
            )

        # Store final results for every path

        results.append(pd.DataFrame({

            "simulation_id": np.arange(
                n_simulations
            ),

            "delta_threshold": threshold,

            "option_pnl": option_pnl,

            "gross_hedge_pnl": gross_hedge_pnl,

            "execution_costs": cumulative_costs,

            "net_hedge_pnl": net_hedge_pnl,

            "total_pnl": total_pnl,

            "return_on_premium": (
                total_pnl / initial_premium
            ),

            "rebalances": rebalances,

            "shares_traded": total_shares_traded,

            "avg_abs_delta": (
                abs_delta_sum / n_steps
            ),

            "max_abs_delta": max_abs_delta,

            "max_pre_hedge_delta": max_pre_hedge_delta,

            "max_drawdown": max_drawdown
        }))

    return pd.concat(
        results,
        ignore_index=True
    )
