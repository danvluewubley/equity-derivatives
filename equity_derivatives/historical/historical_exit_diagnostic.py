import pandas as pd
from equity_derivatives.paths import DATA_DIR

from equity_derivatives.historical.historical_options_data import (
    download_option_bars,
    download_stock_history,
    build_option_symbol
)

strike = 656

expiration = pd.Timestamp("2026-05-08")

start = pd.Timestamp("2026-05-05")
end = expiration

call_symbol = build_option_symbol(
    "SPY", expiration, "C", strike
)

put_symbol = build_option_symbol(
    "SPY", expiration, "P", strike
)

stock = download_stock_history(start, end)

call = download_option_bars(
    call_symbol, start, end
)

put = download_option_bars(
    put_symbol, start, end
)

result = stock[["open", "close"]].rename(
    columns={
        "open": "stock_open",
        "close": "stock_close"
    }
)

for leg, bars in [
    ("call", call),
    ("put", put)
]:

    if bars.empty:

        result[f"{leg}_open"] = float("nan")
        result[f"{leg}_close"] = float("nan")

    else:

        result = result.join(
            bars[["open", "close"]].add_prefix(
                f"{leg}_"
            )
        )

result["intrinsic_value"] = (
    result["stock_close"] - strike
).abs()

result["remaining_dte"] = (
    expiration - result.index
).days

print(
    result.round(4).to_string()
)

result.to_csv(DATA_DIR / "historical_exit_diagnostic.csv")