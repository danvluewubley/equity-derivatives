
import numpy as np
import pandas as pd

from equity_derivatives.historical.historical_options_data import (
    download_option_bars,
    download_stock_history
)

from equity_derivatives.historical.historical_options_iv import (
    analyze_options
)


# ====================================
# PRICE VALIDATION
# ====================================

def complete_prices(row):

    return (
        np.isfinite(row["call_close"])
        and np.isfinite(row["put_close"])
        and row["call_close"] >= 0
        and row["put_close"] >= 0
    )


# ====================================
# EXTEND POSITION HISTORY
# ====================================

def extend_history(history, data_cutoff):

    history = history.sort_values(
        "date"
    ).copy()

    original = history.iloc[-1]

    scheduled_exit = pd.Timestamp(
        original["exit_date"]
    )

    expiration = pd.Timestamp(
        original["expiration"]
    )

    history["scheduled_exit_date"] = (
        scheduled_exit
    )

    history["fallback_exit"] = False

    if complete_prices(original):
        return history

    if scheduled_exit >= expiration:
        return history

    start = (
        scheduled_exit
        + pd.Timedelta(days=1)
    )

    end = min(
        expiration,
        pd.Timestamp(data_cutoff)
    )

    if start > end:
        return history

    print(
        f"Extending history: "
        f"{original['trade_id']} | "
        f"{start.date()} to {end.date()}"
    )

    stock = download_stock_history(
        start, end
    )

    call = download_option_bars(
        original["call_symbol"],
        start,
        end
    )

    put = download_option_bars(
        original["put_symbol"],
        start,
        end
    )

    additional = []

    # ====================================
    # BUILD ADDITIONAL DAILY OBSERVATIONS
    # ====================================

    for date, stock_row in stock.iterrows():

        record = original.to_dict()

        record.update({

            "date": date,

            "stock_open":
                stock_row["open"],

            "stock_close":
                stock_row["close"],

            "remaining_dte":
                (expiration - date).days,

            "fallback_exit": True
        })

        for leg, bars in [
            ("call", call),
            ("put", put)
        ]:

            for field in [
                "open", "high",
                "low", "close", "volume"
            ]:

                record[f"{leg}_{field}"] = (
                    bars.loc[date, field]

                    if (
                        date in bars.index
                        and field in bars.columns
                    )

                    else np.nan
                )

            record[f"{leg}_price_source"] = (
                "Daily Bar"

                if np.isfinite(
                    record[f"{leg}_close"]
                )

                else "Missing"
            )

        # Expiration settlement proxy.

        if date == expiration:

            S = record["stock_close"]
            K = record["strike"]

            record["call_close"] = max(
                S - K, 0
            )

            record["put_close"] = max(
                K - S, 0
            )

            record["call_price_source"] = (
                "Expiration Settlement"
            )

            record["put_price_source"] = (
                "Expiration Settlement"
            )

        record["straddle_close"] = (
            record["call_close"]
            + record["put_close"]
        )

        record["straddle_open"] = (
            record["call_open"]
            + record["put_open"]
        )

        record["complete_quote"] = (
            complete_prices(record)
        )

        additional.append(record)

        # First subsequent session with
        # both option marks available.

        if complete_prices(record):

            print(
                f"Fallback exit available: "
                f"{date.date()}"
            )

            break

    if not additional:
        return history

    extension = pd.DataFrame(
        additional
    )

    # Recalculate Greeks for additional
    # sessions rather than copying them.

    extension = analyze_options(
        extension
    )

    combined = pd.concat(

        [history, extension],

        ignore_index=True
    )

    actual_exit = combined.iloc[-1]["date"]

    combined["exit_date"] = actual_exit

    combined["fallback_exit"] = True

    return combined
