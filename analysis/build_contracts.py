"""Join saved Kalshi quotes to the forecasts: one row per strikeout contract.

Kalshi's API terms do not allow sharing its price data, so neither the input
nor the output of this script is in the repo. To rerun the analysis, pull the
hourly candles from Kalshi's API yourself, save them as a CSV, and run:

    python analysis/build_contracts.py --candles PATH_TO_CSV

The candle file needs these columns, one row per market per hour:

    ticker, end_period_ts, yes_bid_close_cents, yes_ask_close_cents

Each market's candles should stop five minutes before the actual first pitch.
"""

import argparse
import re
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# Quotes are kept at these hours before first pitch, plus the closing quote.
HOURS = [19, 18, 13, 12, 7, 6, 4, 3, 2, 1]
MAX_SPREAD_CENTS = 30

# The newest usable quote at or before a cutoff. "Usable" means both sides are
# real prices and the spread is not so wide that the midpoint is meaningless.
LAST_QUOTE = """
WITH usable AS (
    SELECT c.ticker, c.yes_bid, c.yes_ask,
           ROW_NUMBER() OVER (
               PARTITION BY c.ticker ORDER BY c.end_ts DESC
           ) AS newest_first
    FROM candles AS c
    JOIN markets AS m ON m.ticker = c.ticker
    WHERE (:hours IS NULL OR c.end_ts <= m.first_pitch_ts - :hours * 3600)
      AND c.yes_bid BETWEEN 1 AND 99
      AND c.yes_ask BETWEEN 1 AND 99
      AND c.yes_ask - c.yes_bid BETWEEN 0 AND :max_spread
)
SELECT ticker, yes_bid, yes_ask FROM usable WHERE newest_first = 1
"""

# Kalshi drops accented letters ("Lopez" with an accent becomes LPEZ). One name
# is spelled without its accent in the MLB feed, so the rule cannot see it.
SPELLING = {"Ranger Suarez": "RSUREZ"}


def parse_ticker(ticker):
    """KXMLBKS-26JUL201910LADPHI-PHICSANCHEZ61-9 -> date, first pitch, code, 9."""
    _, event, pitcher, threshold = ticker.split("-")
    start = pd.to_datetime(event[:11].title(), format="%y%b%d%H%M")
    first_pitch = start.tz_localize("America/New_York")
    return {
        "ticker": ticker,
        "game_date": start.strftime("%Y-%m-%d"),
        "first_pitch_ts": int(first_pitch.timestamp()),
        "code": re.sub(r"\d+$", "", pitcher),
        "threshold": int(threshold),
    }


def name_codes(name):
    """Every way Kalshi might spell this pitcher: first initial + last name."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    codes = {SPELLING[name]} if name in SPELLING else set()
    for spelling in (name, folded):
        first, *rest = spelling.split()
        without_suffix = [part for part in rest if part.strip(".").lower() not in {"jr", "sr", "ii", "iii", "iv"}]
        for last in (rest, without_suffix):
            letters = re.sub("[^A-Z]", "", "".join(last).upper())
            codes.add(first[0].upper() + letters)
    return codes


def match_starts(markets, starts):
    """Pair each market with the start it is about, by date and name.

    The code begins with a two or three letter team, so the rest must match a
    pitcher exactly. A market matching no start, or two, stops the run.
    """
    by_date = {}
    for start in starts.itertuples():
        for code in name_codes(start.pitcher_name):
            by_date.setdefault(start.game_date, []).append((code, start.game_pk, start.pitcher_id))
    keys = markets[["game_date", "code"]].drop_duplicates()
    rows = []
    for key in keys.itertuples(index=False):
        found = {
            (game, pitcher)
            for code, game, pitcher in by_date.get(key.game_date, [])
            if key.code.endswith(code) and len(key.code) - len(code) in (2, 3)
        }
        if len(found) != 1:
            raise SystemExit(f"{key.game_date} {key.code}: matched {len(found)} starts")
        rows.append((key.game_date, key.code, *found.pop()))
    return markets.merge(pd.DataFrame(rows, columns=["game_date", "code", "game_pk", "pitcher_id"]))


def ladder(forecasts, prefix, name):
    """Reshape model_ge_1..14 style columns to one row per threshold."""
    wide = forecasts.set_index(["game_pk", "pitcher_id"]).filter(regex=f"^{prefix}_ge_")
    wide.columns = [int(column.rsplit("_", 1)[1]) for column in wide.columns]
    return wide.rename_axis(columns="threshold").stack().rename(name).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--out", default=HERE / "contracts.csv")
    args = parser.parse_args()

    candles = pd.read_csv(args.candles).rename(
        columns={
            "end_period_ts": "end_ts",
            "yes_bid_close_cents": "yes_bid",
            "yes_ask_close_cents": "yes_ask",
        }
    )[["ticker", "end_ts", "yes_bid", "yes_ask"]].dropna()
    markets = pd.DataFrame([parse_ticker(ticker) for ticker in candles.ticker.unique()])

    first = pd.read_csv(HERE / "forecasts/first_version.csv")
    final = pd.read_csv(HERE / "forecasts/final_version.csv")
    contracts = match_starts(markets, final)
    contracts = contracts.merge(final[["game_pk", "pitcher_id", "strikeouts"]])
    contracts["won"] = (contracts.strikeouts >= contracts.threshold).astype(int)
    for label, forecasts in (("first", first), ("final", final)):
        for source in ("model", "sim"):
            contracts = contracts.merge(ladder(forecasts, source, f"{source}_{label}"))

    with sqlite3.connect(":memory:") as db:
        candles.to_sql("candles", db, index=False)
        markets.to_sql("markets", db, index=False)
        db.execute("CREATE INDEX by_ticker ON candles (ticker, end_ts)")
        for hours in [None, *HOURS]:
            suffix = "close" if hours is None else f"{hours}h"
            quotes = pd.read_sql(LAST_QUOTE, db, params={"hours": hours, "max_spread": MAX_SPREAD_CENTS})
            quotes = quotes.rename(columns={"yes_bid": f"bid_{suffix}", "yes_ask": f"ask_{suffix}"})
            contracts = contracts.merge(quotes, how="inner" if hours is None else "left")

    contracts = contracts.drop(columns=["code", "first_pitch_ts"]).sort_values("ticker")
    contracts.to_csv(args.out, index=False)
    starts = contracts[["game_pk", "pitcher_id"]].drop_duplicates()
    print(f"{len(contracts):,} contracts from {len(starts):,} starts -> {args.out}")


if __name__ == "__main__":
    main()
