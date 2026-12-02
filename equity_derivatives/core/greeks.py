import numpy as np
from scipy import stats
from equity_derivatives.core.pricing import calculate_d1_d2


def call_delta(S, K, T, r, sigma, q):
    return np.exp(-q * T) * stats.norm.cdf(calculate_d1_d2(S, K, T, r, sigma, q)[0])


def put_delta(S, K, T, r, sigma, q):
    return np.exp(-q * T) * (stats.norm.cdf(calculate_d1_d2(S, K, T, r, sigma, q)[0]) - 1)

def gamma(S, K, T, r, sigma, q):
    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)
    return (np.exp(-q * T) * stats.norm.pdf(d1)) / (S * sigma * np.sqrt(T))

def vega(S, K, T, r, sigma, q):
    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * stats.norm.pdf(d1) * np.sqrt(T) / 100

def call_theta(S, K, T, r, sigma, q):
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    term1 = - (S * stats.norm.pdf(d1) * sigma * np.exp(-q * T)) / (2 * np.sqrt(T))
    term2 = q * S * stats.norm.cdf(d1) * np.exp(-q * T)
    term3 = r * K * np.exp(-r * T) * stats.norm.cdf(d2)
    return (term1 + term2 - term3) / 365

def put_theta(S, K, T, r, sigma, q):
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    term1 = - (S * stats.norm.pdf(d1) * sigma * np.exp(-q * T)) / (2 * np.sqrt(T))
    term2 = q * S * stats.norm.cdf(-d1) * np.exp(-q * T)
    term3 = r * K * np.exp(-r * T) * stats.norm.cdf(-d2)
    return (term1 - term2 + term3) / 365

def call_rho(S, K, T, r, sigma, q):
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    return K * T * np.exp(-r * T) * stats.norm.cdf(d2) / 100

def put_rho(S, K, T, r, sigma, q):
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    return -K * T * np.exp(-r * T) * stats.norm.cdf(-d2) / 100
