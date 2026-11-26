"""
Downloads the daily prices of a list of tickers from Yahoo Finance between two dates
(both included), and saves them to a CSV file: one row per day, one column per ticker,
so that students can run a backtest by hand, e.g. in Excel.

By default, the prices are adjusted for dividends and splits ("Adj Close"): the return
from one day to another is then the total return of holding the stock. Use --column Close
for the prices as quoted on each day.

The downloads are cached in cache/yahoo/ (see midas.data.yahoo).

Usage:
    python download_prices.py 2026-03-02 2026-06-01 OXY CAT
    python download_prices.py 2026-03-02 2026-06-01 OXY CAT --column Close --output prices.csv
"""

import argparse

import pandas as pd

from midas.data import yahoo


def download_prices(tickers, start_date, end_date, column="Adj Close"):
    """
    A DataFrame of daily prices: one row per trading day from start_date to end_date (both
    included), one column per ticker.
    """
    # Yahoo Finance excludes the end date: ask for one more day.
    end_excluded = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).date()
    prices = {}
    for ticker in tickers:
        ticker_prices = yahoo.load_prices(ticker, pd.Timestamp(start_date).date(), end_excluded)
        if ticker_prices.empty:
            print(f"No prices for {ticker}")
            continue
        prices[ticker] = ticker_prices[column]
    table = pd.DataFrame(prices)
    table.index.name = "date"
    return table.round(4)


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description="Download daily prices from Yahoo Finance to a CSV file.")
    parser.add_argument("start_date", help="first day, e.g. 2026-03-02")
    parser.add_argument("end_date", help="last day (included), e.g. 2026-06-01")
    parser.add_argument("tickers", nargs="+", help="tickers, e.g. OXY CAT")
    parser.add_argument("--column", default="Adj Close", choices=["Adj Close", "Close", "Open", "High", "Low"])
    parser.add_argument("--output", help="CSV file (default: prices_<start date>_<end date>.csv)")
    arguments = parser.parse_args()

    table = download_prices(arguments.tickers, arguments.start_date, arguments.end_date, arguments.column)
    output = arguments.output or f"prices_{arguments.start_date}_{arguments.end_date}.csv"
    table.to_csv(output)
    print(f"Saved {len(table)} days of {arguments.column} prices for {len(table.columns)} tickers to {output}")
