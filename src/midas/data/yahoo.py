"""
Yahoo Finance, with a local cache in cache/yahoo/: each download is saved to disk the
first time, so that running the valuations again does not download anything.

A download that Yahoo Finance refuses because of its rate limit is never saved: it
raises YahooRateLimitError, and the next run downloads it again. Other failures (e.g.
a ticker without prices) are saved as empty results, so that they are not retried.

The financial statements are saved as downloaded today: the valuations keep only the
reports published before their as_of_date.

Usage: python yahoo.py    # saves the list of equities, equity_tickers.csv (a few hours)
"""

import pickle
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from midas.data.edgar import load_company_tickers

THIS_DIR = Path(__file__).resolve().parent
EQUITY_TICKERS_PATH = THIS_DIR / "equity_tickers.csv"
CACHE_DIR = Path(__file__).resolve().parents[3] / "cache" / "yahoo"
SECONDS_AFTER_RATE_LIMIT = 300

# Yahoo Finance industries of banks, broker-dealers, and insurers: they have no EBIT or
# working capital, and need the valuation in banks.py rather than the DCF.
FINANCIAL_INDUSTRY_PREFIXES = ["Banks", "Insurance -", "Capital Markets"]


class YahooRateLimitError(Exception):
    pass


def helper_cached(path, download, empty_result):
    """
    Returns the object saved at path; otherwise downloads it with download() and saves it.
    If the download fails for another reason than the rate limit, saves empty_result.
    """
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    try:
        result = download()
    except Exception as error:
        if "RateLimit" in type(error).__name__:
            raise YahooRateLimitError(f"{path.stem}: {error}") from error
        result = empty_result
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


def load_statements(ticker):
    """The annual income statement, cash flow statement, and balance sheet of ticker."""

    def download():
        stock = yf.Ticker(ticker)
        return {"financials": stock.financials, "cashflow": stock.cashflow, "balance_sheet": stock.balance_sheet}

    empty = {"financials": pd.DataFrame(), "cashflow": pd.DataFrame(), "balance_sheet": pd.DataFrame()}
    return helper_cached(CACHE_DIR / "statements" / f"{ticker}.pkl", download, empty)


def load_prices(ticker, start, end):
    """Daily prices (Close, Adj Close, ...) of ticker from start to end (excluded)."""

    def download():
        # raise_errors=True: yf.download() would hide a rate limit as an empty result
        prices = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, raise_errors=True)
        prices.index = prices.index.tz_localize(None).normalize()
        return prices

    return helper_cached(CACHE_DIR / "prices" / f"{ticker}_{start}_{end}.pkl", download, pd.DataFrame())


def load_info(ticker):
    """
    Yahoo Finance's type of security ("EQUITY", "ETF", "MUTUALFUND", ...), sector, and
    industry of ticker; empty strings if unknown.
    """

    def download():
        info = yf.Ticker(ticker).info
        return {"quote_type": info.get("quoteType", ""), "sector": info.get("sector", ""),
                "industry": info.get("industry", "")}

    empty = {"quote_type": "", "sector": "", "industry": ""}
    return helper_cached(CACHE_DIR / "info" / f"{ticker}.pkl", download, empty)


def is_financial(industry):
    """
    >>> is_financial("Banks - Regional"), is_financial("Insurance - Life"), is_financial("Semiconductors")
    (True, True, False)
    """
    for prefix in FINANCIAL_INDUSTRY_PREFIXES:
        if industry.startswith(prefix):
            return True
    return False


def build_equity_tickers():
    """
    Checks every ticker of the SEC list (edgar.company_tickers.csv) on Yahoo Finance and
    saves equity_tickers.csv: the tickers that Yahoo Finance classifies as "EQUITY", one per
    company (the first one the SEC lists, e.g. GOOGL for Alphabet), with the valuation model
    to use: "financial" for banks, broker-dealers, and insurers, "dcf" otherwise.

    One request per ticker, cached: the function can be stopped and restarted.
    """
    companies = load_company_tickers()
    infos = []
    i = 0
    while i < len(companies):
        try:
            infos.append(load_info(companies["ticker"].iloc[i]))
            i += 1
        except YahooRateLimitError:
            print(f"Rate limited, waiting {SECONDS_AFTER_RATE_LIMIT} seconds", flush=True)
            time.sleep(SECONDS_AFTER_RATE_LIMIT)
            continue
        if i % 500 == 0:
            print(f"{i}/{len(companies)} tickers", flush=True)

    companies = pd.concat([companies, pd.DataFrame(infos)], axis=1)
    equities = companies[companies["quote_type"] == "EQUITY"].drop_duplicates("cik").copy()
    models = []
    for industry in equities["industry"]:
        models.append("financial" if is_financial(industry) else "dcf")
    equities["model"] = models
    equities.to_csv(EQUITY_TICKERS_PATH, index=False)
    print(f"Saved {len(equities)} equities out of {len(companies)} tickers to {EQUITY_TICKERS_PATH}")


def load_equity_tickers():
    return pd.read_csv(EQUITY_TICKERS_PATH, dtype={"ticker": str}, keep_default_na=False)


if "__main__" == __name__:
    build_equity_tickers()
