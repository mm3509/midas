"""
Backtests the long-short portfolio of the final project month by month: for each month of
filings, the screen as of the first day of the next month (monthly_screen.py), the two legs
of NUM_COMPANIES companies (strategies/lazy_prices/portfolio.py), and the equal-weighted
returns of each leg over the next HOLDING_MONTHS months, with prices adjusted for dividends.

Each monthly screen is saved in the cache, so the script can be stopped and restarted.

Usage: python backtest_months.py 2026-01 2026-07
"""

import sys
from pathlib import Path

import pandas as pd

from midas.monthly_screen import build_monthly_screen
from midas.strategies.lazy_prices.portfolio import add_signals, compute_returns, find_leg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from download_prices import download_prices  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
NUM_COMPANIES = 10
HOLDING_MONTHS = 3


def backtest_month(month):
    as_of_date = (pd.Period(month) + 1).start_time
    screen = add_signals(build_monthly_screen(month, str(as_of_date.date())))
    longs, long_quantile = find_leg(screen, NUM_COMPANIES, "long")
    shorts, short_quantile = find_leg(screen, NUM_COMPANIES, "short")

    # From the as-of date (the first trading day on or after it) for HOLDING_MONTHS months
    start = as_of_date
    end = as_of_date + pd.DateOffset(months=HOLDING_MONTHS) - pd.Timedelta(days=1)
    long_returns = compute_returns(download_prices(longs["ticker"].tolist(), start.date(), end.date()))
    short_returns = compute_returns(download_prices(shorts["ticker"].tolist(), start.date(), end.date()))
    return {"month": month, "as_of_date": as_of_date.date(), "end_date": end.date(),
            "companies": len(screen), "long_quantile": round(long_quantile, 2), "num_longs": len(long_returns),
            "short_quantile": round(short_quantile, 2), "num_shorts": len(short_returns),
            "long_return": long_returns.mean(), "short_return": short_returns.mean(),
            "long_short_return": long_returns.mean() - short_returns.mean(),
            "longs": " ".join(long_returns.index), "shorts": " ".join(short_returns.index)}


def backtest_months(first_month, last_month):
    rows = []
    for month in pd.period_range(first_month, last_month, freq="M"):
        print(f"===== {month}", flush=True)
        rows.append(backtest_month(str(month)))
    results = pd.DataFrame(rows)
    path = CACHE_DIR / f"backtest_{first_month}_{last_month}.csv"
    results.to_csv(path, index=False)
    print(f"Saved to {path}")
    return results


if "__main__" == __name__:
    results = backtest_months(sys.argv[1] if len(sys.argv) > 1 else "2026-01",
                              sys.argv[2] if len(sys.argv) > 2 else "2026-07")
    print(results.drop(columns=["longs", "shorts"]).round(3).to_string(index=False))
