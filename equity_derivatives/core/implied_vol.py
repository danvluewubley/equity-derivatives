from equity_derivatives.core.pricing import call_price, put_price
from equity_derivatives.core.greeks import vega
import numpy as np
from scipy.optimize import brentq

def implied_volatility(
    option_type, market_price, S, K, T, r, q,
    initial_guess=0.2, tol=1e-6, max_iterations=100
):
    if option_type not in ['call', 'put']:
        raise ValueError("option_type must be either 'call' or 'put'.")

    if T <= 0 or initial_guess <= 0:
        raise ValueError("Time and initial volatility must be positive.")

    lower_bound, upper_bound = price_bounds(option_type, S, K, T, r, q)

    if market_price < lower_bound or market_price >= upper_bound:
        raise ValueError("Market price is outside the theoretical bounds for the option.")

    if market_price == lower_bound:
        return 0.0

    sigma = initial_guess

    for i in range(max_iterations):
        if option_type == 'call':
            price = call_price(S, K, T, r, sigma, q)
        else:
            price = put_price(S, K, T, r, sigma, q)

        price_diff = price - market_price

        if abs(price_diff) < tol:
            return sigma

        vega_value = vega(S, K, T, r, sigma, q) * 100

        if abs(vega_value) < 1e-10:
            return brent_iv(option_type, market_price, S, K, T, r, q, tol=tol)

        sigma -= price_diff / vega_value

        if sigma <= 0 or np.isinf(sigma) or np.isnan(sigma):
            return brent_iv(option_type, market_price, S, K, T, r, q, tol=tol)

    return brent_iv(option_type, market_price, S, K, T, r, q, tol=tol)

def price_bounds(option_type, S, K, T, r, q):
    if option_type == 'call':
        lower_bound = max(0, S * np.exp(-q * T) - K * np.exp(-r * T))
        upper_bound = S * np.exp(-q * T)
    elif option_type == 'put':
        lower_bound = max(0, K * np.exp(-r * T) - S * np.exp(-q * T))
        upper_bound = K * np.exp(-r * T)
    else:
        raise ValueError("option_type must be either 'call' or 'put'.")

    return lower_bound, upper_bound

def brent_iv(option_type, market_price, S, K, T, r, q, tol=1e-10):

    if T <= 0:
        raise ValueError("Time to expiration must be positive.")

    if option_type not in ['call', 'put']:
        raise ValueError("option_type must be either 'call' or 'put'.")

    lower_bound, upper_bound = price_bounds(option_type, S, K, T, r, q)

    if market_price < lower_bound or market_price >= upper_bound:
        raise ValueError("Market price is outside theoretical bounds.")

    if market_price == lower_bound:
        return 0.0

    def objective(sigma):
        if option_type == 'call':
            return call_price(S, K, T, r, sigma, q) - market_price
        else:
            return put_price(S, K, T, r, sigma, q) - market_price

    lower = 0.0
    upper = 5.0

    if objective(lower) * objective(upper) > 0:
        raise ValueError("Implied volatility is outside the search bracket.")

    try:
        return brentq(objective, lower, upper, xtol=tol)

    except (ValueError, RuntimeError) as e:
        raise ValueError(f"Brent's method failed: {e}") from e