"""
Values every equity in midas/data/equity_tickers.csv on as_of_date, with the
DCF (dcf.py) or, for banks, broker-dealers, and insurers, the residual income model
(banks.py), and saves one row per company to cache/valuations_<as_of_date>.csv.

The rows are saved as we go, and the Yahoo Finance downloads are cached: the script
can be stopped (Ctrl-C) and restarted, and running it again is fast.

Usage: python all_companies.py 2026-01-01
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from midas.data.yahoo import YahooRateLimitError, load_equity_tickers
from midas.valuation.banks import value_financial_company
from midas.valuation.dcf import download_prices, value_company

CACHE_DIR = Path(__file__).resolve().parents[3] / "cache"
SECONDS_AFTER_RATE_LIMIT = 300
VALUATION_FUNCTIONS = {"dcf": value_company, "financial": value_financial_company}


def value_all_companies(as_of_date, ciks=None):
    """Values every equity, or only those whose CIK is in ciks (a list or a set)."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"valuations_{as_of_date}.csv"
    done = set()
    if path.exists():
        done = set(pd.read_csv(path, dtype={"ticker": str}, keep_default_na=False)["ticker"])

    companies = load_equity_tickers()
    if ciks is not None:
        companies = companies[companies["cik"].isin(set(ciks))]
    for i in range(len(companies)):
        ticker = companies["ticker"].iloc[i]
        if ticker in done:
            continue
        model = companies["model"].iloc[i]
        row = {"ticker": ticker, "cik": companies["cik"].iloc[i], "company": companies["company"].iloc[i],
               "industry": companies["industry"].iloc[i], "model": model, "as_of_date": as_of_date,
               "share_price": None, "low": None, "high": None, "market_price": None, "error": ""}
        try:
            row["share_price"], row["low"], row["high"] = VALUATION_FUNCTIONS[model](ticker, as_of_date)
            row["market_price"] = float(download_prices(ticker, as_of_date)["Close"].iloc[-1])
            if np.isnan(row["share_price"]):
                row["error"] = "Missing values in the statements"
        except YahooRateLimitError:
            # Yahoo Finance limits the number of requests: wait, and do not save this company,
            # so that the next run values it again
            print(f"Rate limited, waiting {SECONDS_AFTER_RATE_LIMIT} seconds", flush=True)
            time.sleep(SECONDS_AFTER_RATE_LIMIT)
            continue
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:200]
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{i + 1}/{len(companies)} {ticker} ({model}): {row['share_price']} {row['error']}", flush=True)


if "__main__" == __name__:
    value_all_companies(sys.argv[1] if len(sys.argv) > 1 else "2026-01-01")
