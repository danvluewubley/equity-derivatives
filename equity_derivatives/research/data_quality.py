import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.research.alternative_volatility_models import (
    load_market_data
)

BASE_DIR = DATA_DIR


# ====================================
# LOAD HISTORICAL DATA
# ====================================

df = load_market_data()

df = df.sort_index()

actual_dates = pd.DatetimeIndex(
    df.index
).normalize()

nyse = mcal.get_calendar("NYSE")

schedule = nyse.schedule(
    start_date=actual_dates.min(),
    end_date=actual_dates.max()
)

expected_dates = pd.DatetimeIndex(
    schedule.index
).normalize()


# ====================================
# IDENTIFY MISSING SESSIONS
# ====================================

missing_dates = expected_dates.difference(
    actual_dates
)

unexpected_dates = actual_dates.difference(
    expected_dates
)

coverage = (
    len(actual_dates.intersection(expected_dates))
    / len(expected_dates)
)


print("\n====== HISTORICAL DATA QUALITY ======")

print(f"Start: {actual_dates.min().date()}")
print(f"End: {actual_dates.max().date()}")

print(f"Actual Observations: {len(actual_dates)}")
print(f"Expected Sessions: {len(expected_dates)}")

print(f"Missing Sessions: {len(missing_dates)}")
print(f"Unexpected Sessions: {len(unexpected_dates)}")

print(f"Data Coverage: {coverage:.2%}")


# ====================================
# ANNUAL COVERAGE
# ====================================

expected_annual = (
    pd.Series(expected_dates.year)
    .value_counts()
    .sort_index()
)

actual_annual = (
    pd.Series(
        actual_dates.intersection(expected_dates).year
    )
    .value_counts()
    .sort_index()
)

annual = pd.DataFrame({

    "Expected": expected_annual,

    "Actual": actual_annual

}).fillna(0)

annual["Missing"] = (
    annual["Expected"] - annual["Actual"]
)

annual["Coverage (%)"] = (
    annual["Actual"]
    / annual["Expected"]
    * 100
)

print("\n====== ANNUAL DATA COVERAGE ======")

print(annual.round(2).to_string())


# ====================================
# EXTREME RETURN DIAGNOSTICS
# ====================================

returns = df["returns"].dropna()

extreme_returns = returns.loc[
    returns.abs() > 0.05
].sort_values(
    key=lambda x: x.abs(),
    ascending=False
)

print("\n====== EXTREME DAILY RETURNS ======")

print(
    (extreme_returns.head(20) * 100)
    .round(2)
    .to_string()
)


# ====================================
# VIX COVERAGE
# ====================================

print("\n====== VIX DATA QUALITY ======")

print(
    f"Missing VIX Observations: "
    f"{df['vix'].isna().sum()}"
)


# ====================================
# EXPORT
# ====================================

pd.DataFrame({
    "missing_date": missing_dates
}).to_csv(
    BASE_DIR / "missing_trading_sessions.csv",
    index=False
)

annual.to_csv(
    BASE_DIR / "annual_data_coverage.csv"
)

print("\nData quality report saved.")