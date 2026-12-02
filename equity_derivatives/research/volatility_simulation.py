
import numpy as np


def generate_correlated_paths(
    spot_price,
    realized_vol,
    initial_iv,
    long_run_iv=0.20,
    kappa=5.0,
    vol_of_vol=0.80,
    correlation=-0.70,
    days=7,
    simulations=10_000,
    mu=0.0,
    seed=42
):
    if not -1 <= correlation <= 1:
        raise ValueError("Correlation must be between -1 and 1.")

    for value in [spot_price, realized_vol, initial_iv, long_run_iv]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Prices and volatility must be positive.")

    rng = np.random.default_rng(seed)

    dt = 1 / 252

    # Independent standard normal shocks
    z_spot = rng.standard_normal(
        (simulations, days)
    )

    z_independent = rng.standard_normal(
        (simulations, days)
    )

    # Correlated implied volatility shocks
    z_iv = (
        correlation * z_spot
        + np.sqrt(1 - correlation**2)
        * z_independent
    )

    # Initialize spot and implied volatility paths
    spot_paths = np.zeros(
        (simulations, days + 1)
    )

    iv_paths = np.zeros(
        (simulations, days + 1)
    )

    spot_paths[:, 0] = spot_price
    iv_paths[:, 0] = initial_iv

    log_long_run_iv = np.log(long_run_iv)

    for step in range(1, days + 1):

        # Geometric Brownian motion
        spot_paths[:, step] = (
            spot_paths[:, step - 1]
            * np.exp(
                (mu - 0.5 * realized_vol**2) * dt
                + realized_vol * np.sqrt(dt)
                * z_spot[:, step - 1]
            )
        )

        # Mean-reverting log implied volatility
        previous_log_iv = np.log(
            iv_paths[:, step - 1]
        )

        new_log_iv = (
            previous_log_iv
            + kappa
            * (log_long_run_iv - previous_log_iv)
            * dt
            + vol_of_vol * np.sqrt(dt)
            * z_iv[:, step - 1]
        )

        iv_paths[:, step] = np.exp(
            new_log_iv
        )

    return spot_paths, iv_paths
