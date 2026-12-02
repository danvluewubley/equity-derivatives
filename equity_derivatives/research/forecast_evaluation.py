import numpy as np
import pandas as pd
from equity_derivatives.research.volatility import (
    historical_volatility,
    ewma_volatility,
    garch_forecast_volatility
)


def forward_realized_volatility(returns, horizon=21):
    """
    Calculate annualized realized volatility over
    the next H trading days.
    """
    if not isinstance(horizon, (int, np.integer)) or horizon <= 0:
        raise ValueError("Horizon must be a positive integer.")

    forward_variance = (
        returns.pow(2)
        .rolling(window=horizon)
        .mean()
        .shift(-horizon)
    )

    return np.sqrt(forward_variance * 252)


def walk_forward_evaluation(
    returns,
    forecast_func,
    horizon=21,
    min_train=252,
    step=5,
    **kwargs
):
    returns = returns.dropna()

    realized_vol = forward_realized_volatility(
        returns, horizon=horizon
    )

    results = []

    for i in range(min_train - 1, len(returns) - horizon, step):

        train = returns.iloc[:i + 1]

        forecasted_vol = forecast_func(train, **kwargs)

        results.append({
            "Date": returns.index[i],
            "Actual_RV": realized_vol.iloc[i],
            "Forecast": forecasted_vol
        })

    return pd.DataFrame(results).set_index("Date")

def rmse(actual, predicted):
    """
    Calculate the Root Mean Square Error (RMSE) between
    actual and predicted values.
    """
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have the same length.")

    return np.sqrt(np.mean((actual - predicted) ** 2))

def mae(actual, predicted):
    """
    Calculate the Mean Absolute Error (MAE) between
    actual and predicted values.
    """
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have the same length.")

    return np.mean(np.abs(actual - predicted))

def bias(actual, predicted):
    """
    Calculate the bias between actual and predicted values.
    """
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted arrays must have the same length.")

    return np.mean(predicted - actual)

def qlike(actual, predicted):
    if len(actual) != len(predicted):
        raise ValueError("Arrays must have the same length.")

    if np.any(actual <= 0) or np.any(predicted <= 0):
        raise ValueError("Volatility must be positive.")

    ratio = (actual ** 2) / (predicted ** 2)

    return np.mean(ratio - np.log(ratio) - 1)

def evaluate_models(evaluation):
    evaluation = evaluation.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    results = []
    actual = evaluation["Actual_RV"]

    for model in evaluation.columns:
        if model == "Actual_RV":
            continue

        predicted = evaluation[model]

        results.append({
            "Model": model,
            "RMSE": rmse(actual, predicted),
            "MAE": mae(actual, predicted),
            "Bias": bias(actual, predicted),
            "QLIKE": qlike(actual, predicted)
        })

    return (
        pd.DataFrame(results)
        .set_index("Model")
        .sort_values("QLIKE")
    )