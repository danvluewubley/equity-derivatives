import numpy as np
import pandas as pd
from arch import arch_model

def log_returns(prices):
    """
    Calculate daily logarithmic returns from prices.
    """
    return np.log(prices / prices.shift(1)).dropna()


def historical_volatility(returns, window=30):
    """
    Calculate annualized rolling volatility from daily log returns.

    Parameters:
    returns (pd.Series): Daily logarithmic returns.
    window (int): Number of trading days in the rolling window.
    """
    return returns.rolling(window=window).std() * np.sqrt(252)

def ewma_volatility(returns, lambda_=0.94):
    """
    Calculate annualized RiskMetrics EWMA volatility.

    Parameters:
    returns (pd.Series): Daily logarithmic returns.
    lambda_ (float): Variance decay factor.
    """
    if not 0 < lambda_ < 1:
        raise ValueError("Lambda must be between 0 and 1.")

    ewma_variance = returns.pow(2).ewm(
        alpha=1 - lambda_,
        adjust=False
    ).mean()

    return np.sqrt(ewma_variance * 252)

def garch_volatility(returns, p=1, q=1):
    """
    Calculate annualized conditional volatility
    using a GARCH(p, q) model.

    Parameters:
    returns (pd.Series): Daily logarithmic returns.
    p (int): Order of ARCH terms.
    q (int): Order of GARCH terms.
    """

    if p < 0 or q < 0 or p + q == 0:
        raise ValueError("Invalid GARCH orders.")

    model = arch_model(
        returns.dropna() * 100,
        mean="Zero",
        vol="GARCH",
        p=p,
        q=q,
        dist="normal"
    )

    garch_fit = model.fit(disp="off")

    if garch_fit.convergence_flag != 0:
        raise RuntimeError("GARCH model failed to converge.")

    garch_vol = garch_fit.conditional_volatility / 100

    print(garch_fit.summary())

    return garch_vol * np.sqrt(252)

def garch_forecast_volatility(returns, p=1, q=1, horizon=1):
    """
    Forecast future volatility using a GARCH(p, q) model.

    Parameters:
    returns (pd.Series): Daily logarithmic returns.
    p (int): Order of ARCH terms.
    q (int): Order of GARCH terms.
    horizon (int): Number of days to forecast.
    """

    if p < 0 or q < 0 or p + q == 0:
        raise ValueError("Invalid GARCH orders.")

    model = arch_model(
        returns.dropna() * 100,
        mean="Zero",
        vol="GARCH",
        p=p,
        q=q,
        dist="normal"
    )

    garch_fit = model.fit(disp="off")

    if garch_fit.convergence_flag != 0:
        raise RuntimeError("GARCH model failed to converge.")

    forecast = garch_fit.forecast(
        horizon=horizon,
        reindex=False
    )

    daily_variances = forecast.variance.iloc[-1] / 100**2

    return np.sqrt(daily_variances.mean() * 252)
