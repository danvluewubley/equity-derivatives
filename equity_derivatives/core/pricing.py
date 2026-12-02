import numpy as np
from scipy import stats

def calculate_d1_d2(S, K, T, r, sigma, q):
    parameter_check(S, K, T, r, sigma, q)

    if T == 0:
        raise ValueError("Time to expiration (T) must be positive for d1 and d2 calculation.")

    if sigma == 0:
        raise ValueError("Volatility (sigma) must be positive for d1 and d2 calculation.")

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def call_price(S, K, T, r, sigma, q):
    parameter_check(S, K, T, r, sigma, q)

    if T == 0:
        return max(0, S - K)

    if sigma == 0:
        return max(0, S * np.exp(-q * T) - K * np.exp(-r * T))

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)


def put_price(S, K, T, r, sigma, q):
    parameter_check(S, K, T, r, sigma, q)

    if T == 0:
        return max(0, K - S)

    if sigma == 0:
        return max(0, K * np.exp(-r * T) - S * np.exp(-q * T))

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * np.exp(-q * T) * stats.norm.cdf(-d1)

def parameter_check(S, K, T, r, sigma, q):
    if T < 0:
            raise ValueError("Time to expiration (T) must be positive.")
    if S <= 0 or K <= 0:
        raise ValueError("Stock price (S) and strike price (K) must be positive.")
    if sigma < 0:
        raise ValueError("Volatility (sigma) must be positive.")
    if q < 0:
        raise ValueError("Dividend yield (q) cannot be negative.")

def parity_check(S, K, T, r, sigma, q):
    call = call_price(S, K, T, r, sigma, q)
    put = put_price(S, K, T, r, sigma, q)
    lhs = call - put
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    return np.isclose(lhs, rhs)