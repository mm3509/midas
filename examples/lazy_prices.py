"""
The Lazy Prices long-short strategy of the final project, with the backtester: as of
AS_OF_DATE, the companies that filed a 10-K or a 10-Q in the previous month, NUM_COMPANIES
in each leg, held for HOLDING_MONTHS months.

Usage: PYTHONPATH=src python examples/lazy_prices.py
"""

import pandas as pd

from midas.backtester import Backtester
from midas.monthly_screen import build_monthly_screen
from midas.strategies.lazy_prices.portfolio import LazyPricesStrategy

AS_OF_DATE = "2026-01-01"
NUM_COMPANIES = 10
HOLDING_MONTHS = 3
BENCHMARK = "SPY"

filing_month = str(pd.Period(AS_OF_DATE, freq="M") - 1)
end_date = (pd.Timestamp(AS_OF_DATE) + pd.DateOffset(months=HOLDING_MONTHS) - pd.Timedelta(days=1)).date()

screen = build_monthly_screen(filing_month, AS_OF_DATE)
strategy = LazyPricesStrategy()
strategy.set_screen(screen, NUM_COMPANIES)
print(f"Long leg (quantile {strategy.long_quantile:.2f}): {' '.join(strategy.longs['ticker'])}")
print(f"Short leg (quantile {strategy.short_quantile:.2f}): {' '.join(strategy.shorts['ticker'])}")

backtester = Backtester()
backtester.set_benchmark(BENCHMARK)
backtester.load_prices_from_yahoo(strategy.tickers, AS_OF_DATE, end_date)
backtester.set_strategy(strategy)
backtester.run()
print(f"\nFrom {AS_OF_DATE} to {end_date}:")
backtester.print_results()
