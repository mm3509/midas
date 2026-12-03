"""
The backtester of the B9156 lectures (backtester15.py), with prices from Yahoo Finance
through midas.data.yahoo (cached).

A strategy is an object with a method generate_positions(prices) that returns a DataFrame
of weights with the same index and columns as prices: the share of the portfolio in each
stock, negative for a short. Each day, the strategy return is the sum of the weights times
the returns, with no rescaling: the rest of the portfolio (1 minus the sum of the long
weights) is in cash, with a return of 0. For example:
- one stock with a weight of 1 is fully invested in it;
- 10 slots of 1/10, of which 7 are filled, is 70% invested and 30% in cash;
- a long-short strategy with N weights of 1/N and N of -1/N earns the average return of
  its longs minus the average return of its shorts.
The weights are reset every day (daily rebalancing). On a day without positions, the
strategy is out of the market and its return is 0.

If a strategy is in the market less than MIN_TIME_IN_MARKET of the days, print_results also
prints the metrics of its spells (runs of consecutive days in the market): their durations,
with a histogram, their returns, and the metrics of the days in the market only.

Usage, in one line: the backtest runs and prints its results when the Backtester is created.
    Backtester(strategy, returns=daily_returns)               # returns from e.g. CRSP
    Backtester(strategy, prices=prices)                       # prices from e.g. Excel
    Backtester(strategy, tickers=["AAPL"], start="2025-01-01", end="2025-12-31")  # Yahoo Finance
The benchmark is the SP500 by default: pass benchmark=None to skip it. The previous version,
with set_strategy, set_benchmark, load_prices_from_yahoo, and run, is in backtester_v1.py.
"""

import matplotlib.pyplot as plt
import pandas as pd

from midas.data import yahoo
from midas.utils import DAYS_IN_YEAR, convert_interest_rate

# Below this share of days in the market, print_results adds the metrics of the spells
MIN_TIME_IN_MARKET = 0.2
SP500 = "^GSPC"  # the default benchmark, on Yahoo Finance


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
        self.compute_sharpe_ratio()

    def compute_total_return(self):
        self.total_return = (1 + self.returns.fillna(0)).prod() - 1

    def compute_st_dev(self):
        daily_st_dev = self.returns.std()
        self.annual_st_dev = daily_st_dev * (DAYS_IN_YEAR ** 0.5)

    def compute_annual_return(self):
        self.annual_return = convert_interest_rate(self.total_return, len(self.returns.index), DAYS_IN_YEAR)

    def compute_sharpe_ratio(self):
        """
        Annualized, from daily returns, with a risk-free rate of 0.
        >>> metrics = BacktestMetrics()
        >>> metrics.set_returns(pd.Series([0.01, -0.01, 0.02, 0.00]))
        >>> print(f"{metrics.sharpe_ratio:.2f}")
        6.15
        """
        daily_st_dev = self.returns.std()
        if daily_st_dev == 0:
            self.sharpe_ratio = float("nan")  # constant returns: no risk to divide by
            return
        self.sharpe_ratio = self.returns.mean() / daily_st_dev * (DAYS_IN_YEAR ** 0.5)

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
        print(f"Sharpe ratio: {self.sharpe_ratio:.2f}")


def find_spells(in_market):
    """
    First and last day (both included) of each run of consecutive days in the market.
    >>> find_spells([False, True, True, False, True])
    [[1, 2], [4, 4]]
    >>> find_spells([False, False])
    []
    """
    spells = []
    start = None
    for i in range(len(in_market)):
        if in_market[i] and start is None:
            start = i
        if not in_market[i] and start is not None:
            spells.append([start, i - 1])
            start = None
    if start is not None:
        spells.append([start, len(in_market) - 1])
    return spells


class SpellMetrics:
    def set_returns(self, returns, in_market):
        """
        >>> spell_metrics = SpellMetrics()
        >>> returns = pd.Series([0, 0.10, 0.10, 0, -0.05])
        >>> spell_metrics.set_returns(returns, [False, True, True, False, True])
        >>> spell_metrics.durations
        [2, 1]
        >>> [round(float(r), 4) for r in spell_metrics.spell_returns]
        [0.21, -0.05]
        >>> spell_metrics.in_market_metrics.returns.tolist()
        [0.1, 0.1, -0.05]
        """
        self.spells = find_spells(list(in_market))
        self.durations = []
        self.spell_returns = []
        for spell in self.spells:
            spell_daily_returns = returns.iloc[spell[0]:spell[1] + 1]
            self.durations.append(spell[1] - spell[0] + 1)
            self.spell_returns.append((1 + spell_daily_returns).prod() - 1)
        self.in_market_metrics = BacktestMetrics()
        self.in_market_metrics.set_returns(returns[list(in_market)])

    def print_metrics(self):
        durations = pd.Series(self.durations, dtype=float)
        spell_returns = pd.Series(self.spell_returns, dtype=float)
        print(f"Spells in the market: {len(self.spells)}")
        if not self.spells:
            return
        print(f"Duration in days: mean {durations.mean():.1f}, median {durations.median():.0f}, "
              f"min {durations.min():.0f}, max {durations.max():.0f}")
        print(f"Return per spell: mean {spell_returns.mean():.2%}, median {spell_returns.median():.2%}, "
              f"positive in {(spell_returns > 0).mean():.1%} of the spells")
        print("Days in the market only (annualized as if in the market every day):")
        self.in_market_metrics.print_metrics()

    def plot_durations(self):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(self.durations, bins=30)
        ax.set(xlabel="Duration of the spell (trading days)", ylabel="Number of spells",
               title=f"Durations of the {len(self.spells)} spells in the market (benchmark: {self.benchmark_ticker})")
        plt.show()


class Backtester:

    def __init__(self, strategy, returns=None, prices=None, tickers=None, start=None, end=None,
                 benchmark=SP500, verbose=True):
        """
        Runs the backtest of strategy, either an object with a method generate_positions(prices)
        or a function strategy(prices), both returning the positions. Exactly one source of data:
        - returns: daily returns, one column per stock, one row per day (e.g. from CRSP);
        - prices: daily prices, one column per stock, one row per day (e.g. from Excel);
        - tickers, start, and end: daily prices from Yahoo Finance, both dates included.
        start and end default to the first and last days of the data.
        benchmark: a Yahoo Finance ticker, the SP500 by default, or None for no benchmark.
        verbose: if True, prints the results.

        >>> class HoldA:
        ...     def generate_positions(self, prices):
        ...         return pd.DataFrame({"A": [1, 1, 1]}, index=prices.index)
        >>> prices = pd.DataFrame({"A": [100, 110, 99]}, index=pd.date_range("2025-01-02", periods=3))
        >>> backtester = Backtester(HoldA(), prices=prices, benchmark=None, verbose=False)
        >>> print(f"{backtester.strategy_metrics.total_return:.1%}")
        -1.0%
        >>> Backtester(HoldA(), returns=daily_returns(prices), benchmark=None, verbose=False).start
        '2025-01-02'

        The same strategy as a function:
        >>> def hold_a(prices):
        ...     return pd.DataFrame({"A": [1, 1, 1]}, index=prices.index)
        >>> backtester = Backtester(hold_a, prices=prices, benchmark=None, verbose=False)
        >>> print(f"{backtester.strategy_metrics.total_return:.1%}")
        -1.0%
        """
        if returns is not None:
            self.individual_returns = returns
            self.prices = (1 + returns).cumprod()  # a price index, for the strategy
        elif prices is not None:
            self.prices = prices
            self.individual_returns = daily_returns(prices)
        elif tickers is not None:
            self.prices = helper_download_prices(tickers, start, end)
            self.individual_returns = daily_returns(self.prices)
        else:
            raise ValueError("Pass returns, prices, or tickers with start and end")

        if start is None:
            start = str(self.prices.index[0].date())
        if end is None:
            end = str(self.prices.index[-1].date())
        self.start = start
        self.end = end
        self.strategy = strategy
        self.benchmark_ticker = benchmark

        if self.benchmark_ticker is not None:
            self.compute_benchmark_returns()
        self.compute_strategy_returns()
        if verbose:
            self.print_results()

    def compute_strategy_returns(self):
        """
        >>> backtester = Backtester.__new__(Backtester)  # without running __init__
        >>> backtester.prices = pd.DataFrame({"A": [100, 110], "B": [100, 95]})
        >>> backtester.individual_returns = daily_returns(backtester.prices)
        >>> class LongAShortB:
        ...     def generate_positions(self, prices):
        ...         return pd.DataFrame({"A": [1, 1], "B": [-1, -1]}, index=prices.index)
        >>> backtester.strategy = LongAShortB()
        >>> backtester.benchmark_ticker = None
        >>> backtester.compute_strategy_returns()
        >>> print(f"{backtester.strategy_metrics.total_return:.1%}")
        15.0%

        Half in A, half in cash: half of A's return of 10%:
        >>> class HalfA:
        ...     def generate_positions(self, prices):
        ...         return pd.DataFrame({"A": [0.5, 0.5], "B": [0, 0]}, index=prices.index)
        >>> backtester.strategy = HalfA()
        >>> backtester.compute_strategy_returns()
        >>> print(f"{backtester.strategy_metrics.total_return:.1%}")
        5.0%
        """
        if hasattr(self.strategy, "generate_positions"):  # an object, e.g. of a class
            self.positions = self.strategy.generate_positions(self.prices)
        else:  # a function: prices in, positions out
            self.positions = self.strategy(self.prices)
        multiple_returns = self.positions * self.individual_returns  # Broadcasting
        # No rescaling by the sum of the positions: what is not invested is in cash
        strategy_returns = multiple_returns.sum(axis=1)
        # Out of the market (no position), the return is 0, not missing
        self.in_market = self.positions.abs().sum(axis=1) > 0
        strategy_returns = strategy_returns.where(self.in_market, 0)
        self.strategy_metrics = BacktestMetrics()
        self.strategy_metrics.set_returns(strategy_returns)
        self.time_in_market = self.in_market.mean()
        self.spell_metrics = SpellMetrics()
        self.spell_metrics.benchmark_ticker = self.benchmark_ticker
        self.spell_metrics.set_returns(strategy_returns, self.in_market)

    def compute_benchmark_returns(self):
        benchmark_prices = helper_download_prices([self.benchmark_ticker], self.start, self.end)
        self.benchmark_metrics = BacktestMetrics()
        self.benchmark_metrics.set_returns(daily_returns(benchmark_prices[self.benchmark_ticker]))

    def print_results(self):
        print("*" * 80)
        print("Strategy results:")
        self.strategy_metrics.print_metrics()
        print(f"Time in market: {self.time_in_market:.1%}")
        if self.time_in_market < MIN_TIME_IN_MARKET:
            self.spell_metrics.print_metrics()
            if self.spell_metrics.spells:
                self.spell_metrics.plot_durations()

        if self.benchmark_ticker is not None:
            print("*" * 80)
            print(f"Benchmark results ({self.benchmark_ticker}):")
            self.benchmark_metrics.print_metrics()
