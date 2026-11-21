"""
Valuation of banks, broker-dealers, and insurers, with data from Yahoo Finance.

The DCF of dcf.py does not work for them: their debt (e.g. deposits) is their raw
material, not their financing, and they have no EBIT, capex, or working capital.
Instead, we value their equity directly with the residual income model:

    value = book equity + present value of the profits above the cost of equity

where the profit above the cost of equity in year t is (ROE - cost of equity) times the
book equity at the start of year t. A bank is worth more than its book value only if
its return on equity (ROE) beats its cost of equity.

As in dcf.py, almost the whole file is indented inside value_financial_company, and the
model uses only what investors knew on as_of_date.

Usage: python banks.py JPM 2026-01-01
"""

import sys

import pandas as pd

from midas.valuation.dcf import (
    NUM_YEARS,
    SHARES_NAME,
    US_GDP_GROWTH,
    YEAR_RANGE,
    compute_cost_of_equity,
    load_statements_as_of,
    scale,
)

NET_INCOME_NAME = "Net Income Common Stockholders"
BOOK_EQUITY_NAME = "Common Stock Equity"


def value_financial_company(ticker, as_of_date):
    """
    Returns three share prices for ticker on as_of_date (e.g. "2026-01-01"): the
    residual-income price, and the lowest and the highest prices of the sensitivity
    analysis (cost of equity and growth of book equity, each scaled from 90% to 110%).
    """
    financials, cashflow, balance_sheet = load_statements_as_of(ticker, as_of_date)
    net_income = financials[NET_INCOME_NAME]
    book_equity = balance_sheet[BOOK_EQUITY_NAME]
    if len(book_equity.dropna()) < 2:
        raise ValueError(f"Fewer than 2 annual reports before {as_of_date}")

    # Historical return on equity and growth of book equity, as in lecture 7 for the ratios
    return_on_equity = (net_income / book_equity).mean()
    book_growth_rate = book_equity.pct_change().mean()

    # Cost of equity, from a CAPM regression (lecture 9)
    cost_of_equity = compute_cost_of_equity(ticker, as_of_date)

    # Projected book equity: from the last report, growing at book_growth_rate
    def project_book_equity(growth_rate):
        last_book_equity = book_equity.dropna().iloc[-1]
        years = pd.Series([0] + YEAR_RANGE, index=[0] + YEAR_RANGE)
        return last_book_equity * (1 + growth_rate) ** years

    # Residual income: the profit above the cost of equity, on the book equity at the
    # start of each year
    def compute_residual_income(projected_book_equity, cost_of_equity):
        start_of_year_book_equity = projected_book_equity.shift(1).dropna()
        return (return_on_equity - cost_of_equity) * start_of_year_book_equity

    # Terminal value (lecture 8): the residual income after the last year, growing at
    # US_GDP_GROWTH forever
    def compute_terminal_value(projected_book_equity, cost_of_equity):
        next_residual_income = (return_on_equity - cost_of_equity) * projected_book_equity.iloc[-1]
        return next_residual_income * (1 + US_GDP_GROWTH) / (cost_of_equity - US_GDP_GROWTH)

    # Equity value: book equity, plus the present value of the residual incomes
    def compute_equity_value(cost_of_equity, growth_rate):
        projected_book_equity = project_book_equity(growth_rate)
        residual_income = compute_residual_income(projected_book_equity, cost_of_equity)
        present_value_ri = (residual_income / (1 + cost_of_equity) ** residual_income.index).sum()
        terminal_value = compute_terminal_value(projected_book_equity, cost_of_equity)
        present_value_tv = terminal_value / (1 + cost_of_equity) ** NUM_YEARS
        return projected_book_equity.iloc[0] + present_value_ri + present_value_tv

    shares_outstanding = balance_sheet[SHARES_NAME].iloc[-1]

    def compute_share_price(cost_of_equity, growth_rate):
        return compute_equity_value(cost_of_equity, growth_rate) / shares_outstanding

    share_price = compute_share_price(cost_of_equity, book_growth_rate)

    # Sensitivity analysis (lecture 11)
    share_prices = []
    for discount in scale(cost_of_equity):
        for growth in scale(book_growth_rate):
            share_prices.append(compute_share_price(discount, growth))

    return float(share_price), float(min(share_prices)), float(max(share_prices))


if "__main__" == __name__:
    ticker = sys.argv[1] if len(sys.argv) > 1 else "JPM"
    as_of_date = sys.argv[2] if len(sys.argv) > 2 else "2026-01-01"
    mid, low, high = value_financial_company(ticker, as_of_date)
    print(f"{ticker} on {as_of_date}: predicted share price ${mid:.2f} "
          f"(sensitivity analysis: ${low:.2f} to ${high:.2f})")
