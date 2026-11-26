"""
Combines the two models of the courses for every equity: the valuation (dcf.py, or
banks.py for banks and insurers) and the change in risk factors (Lazy Prices).

For each ticker of data/equity_tickers.csv, one row with: the market price on as_of_date,
the predicted share price and the sensitivity range (from cache/valuations_<as_of_date>.csv,
written by valuation/all_companies.py), and the Jaccard similarity between the risk
factors of the most recent filing filed before as_of_date and of the comparable filing
one year earlier. Saved to cache/screen_<as_of_date>.csv.

Usage: python screen.py 2026-11-21
"""

import sys
from pathlib import Path

import pandas as pd

from midas.data.yahoo import load_equity_tickers
from midas.strategies.lazy_prices.signals import find_comparable_pair, list_risk_factor_files
from midas.text.similarity import jaccard_similarity

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
VALUATION_COLUMNS = ["ticker", "model", "market_price", "share_price", "low", "high", "error"]


def helper_read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def compute_text_changes(ciks, as_of_date):
    """One row per CIK with the comparable filings and their Jaccard similarity."""
    cik_to_files = list_risk_factor_files()
    rows = []
    for i in range(len(ciks)):
        row = {"cik": ciks[i], "form": None, "latest_report_date": None, "latest_filing_date": None,
               "previous_report_date": None, "previous_filing_date": None, "jaccard": None}
        pair = find_comparable_pair(cik_to_files.get(ciks[i], []), as_of_date)
        if pair is not None:
            latest, previous = pair
            row["form"] = latest[1]
            row["latest_report_date"] = latest[0].date()
            row["latest_filing_date"] = latest[2].date()
            row["previous_report_date"] = previous[0].date()
            row["previous_filing_date"] = previous[2].date()
            row["jaccard"] = jaccard_similarity(helper_read(latest[3]), helper_read(previous[3]))
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(ciks)} companies", flush=True)
    return pd.DataFrame(rows)


def build_screen(as_of_date):
    companies = load_equity_tickers()[["ticker", "cik", "company"]]
    valuations_path = CACHE_DIR / f"valuations_{as_of_date}.csv"
    if valuations_path.exists():
        valuations = pd.read_csv(valuations_path, dtype={"ticker": str}, keep_default_na=False)
        companies = companies.merge(valuations[VALUATION_COLUMNS], on="ticker", how="left")
    else:
        print(f"No valuations for {as_of_date}: run valuation/all_companies.py {as_of_date} first")

    text_changes = compute_text_changes(companies["cik"].unique().tolist(), as_of_date)
    screen = companies.merge(text_changes, on="cik", how="left")
    screen.insert(3, "as_of_date", as_of_date)
    path = CACHE_DIR / f"screen_{as_of_date}.csv"
    screen.to_csv(path, index=False)
    print(f"Saved {len(screen)} companies to {path}")
    return screen


if "__main__" == __name__:
    build_screen(sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d"))
