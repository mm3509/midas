"""
A screen of the companies that filed a 10-K or a 10-Q in a given month, as of a date after
that month (e.g. the companies that filed in January 2026, as of 2026-02-01).

For each company, one row with: the market price and the valuation (DCF, or residual
income for banks and insurers) as of as_of_date, and the change in the risk factors of its
latest filing in the month, compared with the comparable filing one year earlier (a 10-K
with last year's 10-K, a 10-Q with the 10-Q of the same quarter last year), with three
measures: Jaccard and cosine similarities, and the diff difference.

The valuations are saved to cache/valuations_<as_of_date>.csv (and reused), the screen to
cache/screen_<month>_as_of_<as_of_date>.csv.

Usage: python monthly_screen.py 2026-01 2026-02-01
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from midas.data.yahoo import load_equity_tickers
from midas.strategies.lazy_prices.signals import find_comparable_pair, list_risk_factor_files
from midas.text.similarity import cosine_similarity, diff_difference, jaccard_similarity
from midas.valuation.all_companies import value_all_companies

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
COLUMNS = ["ticker", "cik", "company", "market_price", "share_price", "low", "high",
           "jaccard", "cosine", "diff", "filing_date", "form", "report_date",
           "previous_filing_date", "error"]


def helper_read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def helper_in_month(timestamp, month):
    """
    >>> helper_in_month(pd.Timestamp("2026-01-15"), "2026-01"), helper_in_month(pd.Timestamp("2026-02-01"), "2026-01")
    (True, False)
    """
    return timestamp.strftime("%Y-%m") == month


def helper_measure_pair(task):
    """The three measures of change for one company; in a separate process (see below)."""
    cik, latest, previous = task
    latest_text = helper_read(latest[3])
    previous_text = helper_read(previous[3])
    return {"cik": cik, "form": latest[1], "report_date": latest[0].date(),
            "filing_date": latest[2].date(), "previous_filing_date": previous[2].date(),
            "jaccard": jaccard_similarity(latest_text, previous_text),
            "cosine": cosine_similarity(latest_text, previous_text),
            "diff": diff_difference(latest_text, previous_text)}


def compute_text_changes(month, as_of_date):
    """
    One row per company whose latest filing before as_of_date was filed in month, with
    the three measures of change in its risk factors. The diff takes a few seconds for a
    long 10-K, so the companies are measured in parallel on all the processor's cores.
    """
    tasks = []
    cik_to_files = list_risk_factor_files()
    for cik in cik_to_files:
        pair = find_comparable_pair(cik_to_files[cik], as_of_date)
        if pair is not None and helper_in_month(pair[0][2], month):
            tasks.append((cik, pair[0], pair[1]))
    with ProcessPoolExecutor() as executor:
        rows = list(executor.map(helper_measure_pair, tasks, chunksize=5))
    return pd.DataFrame(rows, columns=["cik", "form", "report_date", "filing_date", "previous_filing_date",
                                       "jaccard", "cosine", "diff"])


def build_monthly_screen(month, as_of_date):
    path = CACHE_DIR / f"screen_{month}_as_of_{as_of_date}.csv"
    if path.exists():
        print(f"Reading {path} (delete it to build the screen again)")
        return pd.read_csv(path)
    text_changes = compute_text_changes(month, as_of_date)
    print(f"{len(text_changes)} companies filed a comparable 10-K or 10-Q in {month}")

    companies = load_equity_tickers()[["ticker", "cik", "company"]]
    screen = companies.merge(text_changes, on="cik", how="inner")

    # Values only these companies; the valuations already in the cache are not redone.
    value_all_companies(as_of_date, screen["cik"].tolist())
    valuations = pd.read_csv(CACHE_DIR / f"valuations_{as_of_date}.csv", dtype={"ticker": str},
                             keep_default_na=False)
    valuations = valuations[["ticker", "market_price", "share_price", "low", "high", "error"]]
    for column in ["market_price", "share_price", "low", "high"]:
        # keep_default_na=False reads missing values as "": convert them to NaN
        valuations[column] = pd.to_numeric(valuations[column], errors="coerce")
    screen = screen.merge(valuations, on="ticker", how="left")[COLUMNS]
    screen.to_csv(path, index=False)
    print(f"Saved {len(screen)} companies to {path}")
    return screen


if "__main__" == __name__:
    build_monthly_screen(sys.argv[1] if len(sys.argv) > 1 else "2026-01",
                         sys.argv[2] if len(sys.argv) > 2 else "2026-02-01")
