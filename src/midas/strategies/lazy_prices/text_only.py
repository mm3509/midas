"""
The Lazy Prices strategy of Cohen, Malloy, and Nguyen (2020, Journal of Finance) with text
mining only, on public data, from 2014 to 2025 (lecture 22 of B8163).

At the end of each month, every company listed on the NYSE or Nasdaq with a price of at least
MIN_PRICE gets the similarity of the risk factors of its latest 10-K (filed in the last
SIGNAL_MONTHS months) with those of its 10-K one year earlier: the average of the Jaccard and
cosine similarities. The portfolio for the next month is long the top QUANTILE of similarity
(the "non-changers") and short the bottom QUANTILE (the "changers"), with equal weights in
each leg (+1/N and -1/N).

Data: the similarities of backtest_2014_2025.compute_similarities (from the 10-K on disk, see
midas.data.edgar and midas.text.risk_factors), the SEC's list of tickers, and the prices of
Yahoo Finance. Unlike backtest_2014_2025.py, it needs no WRDS account, but it has survivorship
bias: the tickers are those listed today.

Usage: python text_only.py [quantile]   (default: QUANTILE, i.e. quintiles)
"""

import sys
from pathlib import Path

import pandas as pd

from midas.strategies.lazy_prices.backtest_2014_2025 import (
    BENCHMARK,
    FIRST_MONTH,
    LAST_MONTH,
    SIGNAL_MONTHS,
    PrecomputedWeights,
    compute_similarities,
)

TICKERS_PATH = Path(__file__).resolve().parents[2] / "data" / "company_tickers.csv"
QUANTILE = 0.2
MIN_PRICE = 5  # penny stocks have extreme returns that dominate a portfolio
EXCHANGES = ["NYSE", "Nasdaq"]
# Daily returns above +100% or below -90% are usually data errors on Yahoo Finance (e.g. a
# reverse split that it did not adjust): they count as 0
MAX_DAILY_RETURN = 1
MIN_DAILY_RETURN = -0.9


def select_common_shares(tickers):
    """
    One ticker per company, common shares on EXCHANGES only: Yahoo writes preferred shares,
    warrants, units, and rights with a suffix (e.g. PCG-PE); class shares (e.g. BRK-B) are kept.

    >>> tickers = pd.DataFrame({"cik": [1, 1, 2, 3], "ticker": ["PCG-PE", "PCG", "BRK-B", "XYZ"],
    ...                         "exchange": ["NYSE", "NYSE", "NYSE", "OTC"]})
    >>> select_common_shares(tickers)["ticker"].tolist()
    ['PCG', 'BRK-B']
    """
    tickers = tickers[tickers["exchange"].isin(EXCHANGES)].dropna(subset=["ticker"])
    other_securities = tickers["ticker"].str.contains(r"-(?:P[A-Z]*|W[A-Z]*|UN?|RT?)$", regex=True)
    return tickers[~other_securities].drop_duplicates("cik")


def load_signals():
    """One row per 10-K: ticker, filing date, and average similarity."""
    similarities = compute_similarities(int(FIRST_MONTH[:4]) - 1, 2025)
    tickers = select_common_shares(pd.read_csv(TICKERS_PATH))
    signals = similarities.merge(tickers[["cik", "ticker"]], on="cik", how="inner")
    signals["similarity"] = (signals["jaccard"] + signals["cosine"]) / 2
    return signals[["ticker", "filing_date", "similarity"]]


def select_legs(signals, month_end, prices_at_month_end, quantile):
    """
    The tickers in the top and bottom quantile of similarity, with the 10-K known at month_end,
    among the stocks with a price of at least MIN_PRICE.

    >>> signals = pd.DataFrame({"ticker": ["A", "B", "C", "D", "E"],
    ...                         "filing_date": pd.to_datetime(["2024-03-01"] * 4 + ["2024-07-01"]),
    ...                         "similarity": [0.9, 0.8, 0.7, 0.2, 0.1]})
    >>> prices = pd.Series({"A": 50.0, "B": 3.0, "C": 20.0, "D": 10.0, "E": 10.0})
    >>> select_legs(signals, pd.Timestamp("2024-06-30"), prices, 0.34)
    (['A'], ['D'])
    """
    recent = signals[(signals["filing_date"] <= month_end)
                     & (signals["filing_date"] > month_end - pd.DateOffset(months=SIGNAL_MONTHS))]
    latest = recent.sort_values("filing_date").drop_duplicates("ticker", keep="last")
    tradable = prices_at_month_end[prices_at_month_end >= MIN_PRICE].index
    latest = latest[latest["ticker"].isin(tradable)]
    high = latest["similarity"] >= latest["similarity"].quantile(1 - quantile)
    low = latest["similarity"] <= latest["similarity"].quantile(quantile)
    return latest.loc[high, "ticker"].tolist(), latest.loc[low, "ticker"].tolist()


def build_weights(signals, prices, quantile):
    """Daily weights: the legs chosen at each month end, held from the next trading day to the next month end."""
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for month_end in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M").to_timestamp("M"):
        known = prices.loc[:month_end]
        if not len(known):
            continue
        longs, shorts = select_legs(signals, month_end, known.ffill().iloc[-1], quantile)
        held = (prices.index > month_end) & (prices.index <= month_end + pd.offsets.MonthEnd(1))
        if longs:
            weights.loc[held, longs] = 1 / len(longs)
        if shorts:
            weights.loc[held, shorts] = -1 / len(shorts)
    return weights


def remove_extreme_returns(returns):
    """
    >>> remove_extreme_returns(pd.Series([0.05, 39.0, -0.95, -0.2])).tolist()
    [0.05, 0.0, 0.0, -0.2]
    """
    extreme = (returns > MAX_DAILY_RETURN) | (returns < MIN_DAILY_RETURN)
    return returns.mask(extreme, 0)


def backtest(quantile=QUANTILE, prices=None):
    """Backtests the strategy; prices (one column per ticker) are downloaded from Yahoo Finance if None."""
    from midas.backtester import Backtester, helper_download_prices

    signals = load_signals()
    start = str((pd.Period(FIRST_MONTH, freq="M") + 1).start_time.date())
    end = str((pd.Period(LAST_MONTH, freq="M") + 1).end_time.date())
    if prices is None:
        tickers = sorted(signals["ticker"].unique())
        print(f"Downloading the prices of {len(tickers)} companies from Yahoo Finance...", flush=True)
        prices = helper_download_prices(tickers, start, end)
    prices = prices.where(prices > 0)  # Yahoo sometimes reports a price of 0
    returns = remove_extreme_returns(prices.pct_change(fill_method=None))

    strategy = PrecomputedWeights()
    strategy.set_weights(build_weights(signals, prices, quantile))
    print(f"\nLazy Prices, text mining only: long the top {quantile:.0%} of similarity, short the "
          f"bottom {quantile:.0%}, from {start} to {end}:")
    return Backtester(strategy, returns=returns.loc[start:end], benchmark=BENCHMARK)


if "__main__" == __name__:
    backtest(float(sys.argv[1]) if len(sys.argv) > 1 else QUANTILE)
