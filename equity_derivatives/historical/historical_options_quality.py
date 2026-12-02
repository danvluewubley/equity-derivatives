
import pandas as pd

from pathlib import Path
from equity_derivatives.paths import DATA_DIR

BASE_DIR = DATA_DIR


def main():

    df = pd.read_csv(
        BASE_DIR / "historical_option_prices.csv"
    )

    df["date"] = pd.to_datetime(df["date"])

    rows = []

    for trade_id, group in df.groupby("trade_id"):

        group = group.sort_values("date")

        first = group.iloc[0]
        last = group.iloc[-1]

        rows.append({

            "Trade ID": trade_id,

            "Entry Date": first["entry_date"],

            "Exit Date": last["exit_date"],

            "Strike": first["strike"],

            "Sessions": len(group),

            "Complete Sessions":
                group["complete_quote"].sum(),

            "Missing Call":
                (~group["call_available"]).sum(),

            "Missing Put":
                (~group["put_available"]).sum(),

            "Coverage (%)":
                group["complete_quote"].mean() * 100,

            "Entry Available":
                bool(first["entry_available"]),

            "Exit Available":
                bool(last["complete_quote"]),

            "Full History":
                bool(group["complete_quote"].all())
        })

    summary = pd.DataFrame(rows)

    print("\n====== HISTORICAL OPTIONS QUALITY ======")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n====== AGGREGATE COVERAGE ======")

    print(f"Total histories: {len(summary)}")

    print(
        f"Available entries: "
        f"{summary['Entry Available'].mean():.2%}"
    )

    print(
        f"Available exits: "
        f"{summary['Exit Available'].mean():.2%}"
    )

    print(
        f"Complete histories: "
        f"{summary['Full History'].mean():.2%}"
    )

    print(
        f"Daily price coverage: "
        f"{df['complete_quote'].mean():.2%}"
    )

    print("\n====== MISSING OPTION PRICES ======")

    missing = df.loc[
        ~df["complete_quote"]
    ]

    print(
        missing[[
            "trade_id",
            "date",
            "stock_close",
            "strike",
            "call_close",
            "put_close",
            "remaining_dte"
        ]].to_string(index=False)
    )

    summary.to_csv(
        BASE_DIR / "historical_options_quality.csv",
        index=False
    )

    missing.to_csv(
        BASE_DIR / "historical_options_missing.csv",
        index=False
    )


if __name__ == "__main__":

    main()
