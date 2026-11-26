"""
The backtester of the B9156 lectures (backtester15.py), with prices from Yahoo Finance
through midas.data.yahoo (cached).

A strategy is an object with a method generate_positions(prices) that returns a DataFrame
of positions with the same index and columns as prices: e.g. 1 to hold a stock, -1 to
short it, 0 otherwise. Each day, the strategy return is the sum of the positions times the
returns, divided by the sum of the long positions, so that:
- a long-only strategy with positions of 1 holds its stocks in equal weights, as in the
  lectures;
- a long-short strategy with N positions of 1 and N of -1 earns the average return of its
  longs minus the average return of its shorts.
The weights are reset to equal every day (daily rebalancing).

Usage: see examples/lazy_prices.py
"""

import pandas as pd

from midas.data import yahoo
from midas.valuation.dcf import DAYS_IN_YEAR, convert_interest_rate


def daily_returns(prices):
    # Passing fill_method=None fills the first day with NaN and avoids a warning.
    return prices.pct_change(fill_method=None)


def helper_download_prices(tickers, start, end, column="Adj Close"):
    """Daily prices of tickers from start to end (both included), one column per ticker."""
    end_excluded = (pd.Timestamp(end) + pd.Timedelta(days=1)).date()
    prices = {}
    for ticker in tickers:
        ticker_prices = yahoo.load_prices(ticker, pd.Timestamp(start).date(), end_excluded)
        if not ticker_prices.empty:
            prices[ticker] = ticker_prices[column]
    return pd.DataFrame(prices)


class BacktestMetrics:
    def set_returns(self, returns):
        self.returns = returns
        self.compute_total_return()
        self.compute_st_dev()
        self.compute_annual_return()
        self.compute_max_drawdown()

    def compute_total_return(self):
        self.total_return = (1 + self.returns.fillna(0)).prod() - 1

    def compute_st_dev(self):
        daily_st_dev = self.returns.std()
        self.annual_st_dev = daily_st_dev * (DAYS_IN_YEAR ** 0.5)

    def compute_annual_return(self):
        self.annual_return = convert_interest_rate(self.total_return, len(self.returns.index), DAYS_IN_YEAR)

    def compute_max_drawdown(self):
        """
        >>> metrics = BacktestMetrics()
        >>> metrics.set_returns(pd.Series([0.50, -0.50]))
        >>> print(f"{metrics.max_drawdown:.1%}")
        50.0%
        >>> prices = pd.Series([100, 120, 90, 95, 130, 80])
        >>> metrics.set_returns(daily_returns(prices))
        >>> print(f"{metrics.max_drawdown:.1%}")
        38.5%
        """
        value = 1
        peak = 1
        self.max_drawdown = 0
        for daily_return in self.returns.fillna(0):
            value *= 1 + daily_return
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak
            if drawdown > self.max_drawdown:
                self.max_drawdown = drawdown

    def print_metrics(self):
        print(f"Total return: {self.total_return:.1%}")
        print(f"Annual return: {self.annual_return:.1%}")
        print(f"Annual st-dev: {self.annual_st_dev:.1%}")
        print(f"Maximum drawdown: {self.max_drawdown:.1%}")


class Backtester:

    def set_benchmark(self, ticker):
        self.benchmark_ticker = ticker

    def set_strategy(self, strategy):
        self.strategy = strategy

    def load_prices_from_yahoo(self, tickers, start, end):
        self.start = start
        self.end = end
        self.prices = helper_download_prices(tickers, start, end)
        self.individual_returns = daily_returns(self.prices)

    def compute_strategy_returns(self):
        """
        >>> backtester = Backtester()
        >>> backtester.prices = pd.DataFrame({"A": [100, 110], "B": [100, 95]})
        >>> backtester.individual_returns = daily_returns(backtester.prices)
        >>> class LongAShortB:
        ...     def generate_positions(self, prices):
        ...         return pd.DataFrame({"A": [1, 1], "B": [-1, -1]}, index=prices.index)
        >>> backtester.set_strategy(LongAShortB())
        >>> backtester.compute_strategy_returns()
        >>> print(f"{backtester.strategy_metrics.total_return:.1%}")
        15.0%
        """
        self.positions = self.strategy.generate_positions(self.prices)
        multiple_returns = self.positions * self.individual_returns  # Broadcasting
        long_positions = self.positions[self.positions > 0].sum(axis=1)
        strategy_returns = multiple_returns.sum(axis=1) / long_positions
        self.strategy_metrics = BacktestMetrics()
        self.strategy_metrics.set_returns(strategy_returns)

    def compute_benchmark_returns(self):
        benchmark_prices = helper_download_prices([self.benchmark_ticker], self.start, self.end)
        self.benchmark_metrics = BacktestMetrics()
        self.benchmark_metrics.set_returns(daily_returns(benchmark_prices[self.benchmark_ticker]))

    def run(self, run_benchmark=True):
        self.run_benchmark = run_benchmark
        if self.run_benchmark:
            self.compute_benchmark_returns()
        self.compute_strategy_returns()

    def print_results(self):
        print("Strategy results:")
        self.strategy_metrics.print_metrics()
        if self.run_benchmark:
            print(f"Benchmark results ({self.benchmark_ticker}):")
            self.benchmark_metrics.print_metrics()
