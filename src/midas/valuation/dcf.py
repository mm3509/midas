"""
The DCF model of the B8163 lectures (7 to 11), with data from Yahoo Finance.

The code follows the lectures, but almost the whole file is indented inside the
function value_company(ticker, as_of_date): the functions of the lectures become
closures, which can use the ticker and the data downloaded for it, without passing
them as arguments.

The downloads are cached (midas.data.yahoo), so running the model again is fast.

To avoid look-ahead bias, the model uses only what investors knew on as_of_date:
annual reports published by then (REPORTING_LAG_DAYS after the fiscal year end),
and stock prices before that date. Yahoo Finance gives only about 4 years of annual
statements, so an early as_of_date leaves too few years.

Usage: python dcf.py NVDA 2026-01-01
"""

import sys

import numpy as np
import pandas as pd

from midas.data import yahoo

# Constants (lectures 7 to 10)
CAPM_YEARS = 5
DAYS_IN_YEAR = 252
US_GDP_GROWTH = 0.04
RISK_FREE_ANNUAL = 0.04
TAX_RATE = 0.21
NUM_YEARS = 5
YEAR_RANGE = list(range(1, NUM_YEARS + 1))
YEARS_SERIES = pd.Series(YEAR_RANGE, index=YEAR_RANGE)
MARKET_TICKER = "^GSPC"

# An annual report is filed within about 60 to 90 days after the fiscal year end.
REPORTING_LAG_DAYS = 90

# Financial statement line names (lecture 7)
EBIT_NAME = "EBIT"
TAX_NAME = "Tax Provision"
DEP_AND_AM_NAME = "Depreciation And Amortization"
DELTA_WC_NAME = "Change In Working Capital"
CAPEX_NAME = "Capital Expenditure"
SHARES_NAME = "Ordinary Shares Number"

# Sensitivity analysis (lecture 11): scale WACC and revenue growth from 90% to 110%
SCALE_LOW = 0.9
SCALE_HIGH = 1.1
SCALE_STEPS = 10



def convert_interest_rate(r1, days1, days2):
    """
    Assignment 1: converts an interest rate over days1 days to one over days2 days.

    >>> round(convert_interest_rate(0.04, 252, 1), 6)
    0.000156
    >>> convert_interest_rate(0.04, 252, 252)
    0.04
    """
    if days1 == days2:
        return r1
    return (1 + r1) ** (days2 / days1) - 1


def download_prices(ticker, as_of_date):
    """Daily prices over the CAPM_YEARS years before as_of_date (excluded)."""
    end = pd.Timestamp(as_of_date)
    start = end - pd.DateOffset(years=CAPM_YEARS)
    return yahoo.load_prices(ticker, start.date(), end.date())


def load_statements_as_of(ticker, as_of_date):
    """
    The income statement, cash flow statement, and balance sheet of ticker, one row per
    fiscal year, keeping only the annual reports published before as_of_date.
    """
    last_fiscal_year_end = pd.Timestamp(as_of_date) - pd.Timedelta(days=REPORTING_LAG_DAYS)
    statements = yahoo.load_statements(ticker)
    fixed = []
    for name in ["financials", "cashflow", "balance_sheet"]:
        statement = statements[name].T.sort_index()
        fixed.append(statement[statement.index <= last_fiscal_year_end])
    return fixed


def compute_cost_of_equity(ticker, as_of_date):
    """Cost of equity, from a CAPM regression on the CAPM_YEARS years before as_of_date (lecture 9)."""
    # A constant risk-free rate, converted to daily
    risk_free_daily = convert_interest_rate(RISK_FREE_ANNUAL, DAYS_IN_YEAR, 1)

    # Excess returns, from the adjusted prices (dividends and splits)
    def compute_excess_returns(ticker):
        prices = download_prices(ticker, as_of_date)["Adj Close"]
        returns = prices.pct_change().dropna()
        return returns - risk_free_daily

    excess_stock = compute_excess_returns(ticker)
    excess_market = compute_excess_returns(MARKET_TICKER)
    # Keep only the days with both returns, so that the two series have the same length
    both = pd.concat([excess_market, excess_stock], axis=1).dropna()
    coeff = np.polyfit(both.iloc[:, 0], both.iloc[:, 1], 1)
    beta = coeff[0]
    avg_market_excess_annual = convert_interest_rate(excess_market.mean(), 1, DAYS_IN_YEAR)
    return RISK_FREE_ANNUAL + beta * avg_market_excess_annual


def scale(rate):
    """Sensitivity analysis (lecture 11): rate scaled from SCALE_LOW to SCALE_HIGH."""
    rates = []
    for step in range(SCALE_STEPS + 1):
        rates.append(rate * (SCALE_LOW + (SCALE_HIGH - SCALE_LOW) * step / SCALE_STEPS))
    return rates


def value_company(ticker, as_of_date):
    """
    Returns three share prices for ticker on as_of_date (e.g. "2026-01-01"): the DCF
    price, and the lowest and the highest prices of the sensitivity analysis.
    """
    # The financial statements (lectures 7, 9, 10), keeping only the annual reports
    # published before as_of_date
    financials, cashflow, balance_sheet = load_statements_as_of(ticker, as_of_date)
    revenue = financials["Total Revenue"]
    if len(revenue.dropna()) < 2:
        raise ValueError(f"Fewer than 2 annual reports before {as_of_date}")

    # Historical ratios (lecture 7)
    def compute_historical_ratios():
        ratios = {}
        for component in [EBIT_NAME, TAX_NAME, DEP_AND_AM_NAME, DELTA_WC_NAME, CAPEX_NAME]:
            if component in [EBIT_NAME, TAX_NAME]:
                statement = financials
            else:
                statement = cashflow
            ratios[component] = statement[component] / revenue
        return pd.DataFrame(ratios)

    historical_ratios = compute_historical_ratios()
    average_ratios = historical_ratios.mean()

    # Fine-tuning the CAPEX ratio (lecture 7), for NVDA only: during the AI buildout,
    # the last YEARS_AI_BUILDOUT years of capex are more representative than the average.
    #
    # YEARS_AI_BUILDOUT = 2
    #
    # def fine_tune_capex():
    #     capex_ratios = historical_ratios[CAPEX_NAME]
    #     recent_capex_ratio = capex_ratios.tail(YEARS_AI_BUILDOUT).mean()
    #     capex_normal = [average_ratios[CAPEX_NAME]] * (NUM_YEARS - YEARS_AI_BUILDOUT)
    #     return [-0.3, recent_capex_ratio] + capex_normal
    #
    # capex_column = fine_tune_capex()

    # Projected ratios (lecture 7): the average ratios, the same every year
    def project_ratios():
        repeated = [average_ratios] * NUM_YEARS
        projected = pd.DataFrame(repeated, index=YEAR_RANGE)
        # With the capex fine-tuning above, for NVDA:
        # projected[CAPEX_NAME] = capex_column
        return projected

    projected_ratios = project_ratios()

    # Revenue growth and projected revenue (lecture 7)
    revenue_growth_rate = revenue.pct_change().mean()

    def project_revenue(growth_rate):
        last_revenue = revenue.iloc[-1]
        return last_revenue * (1 + growth_rate) ** YEARS_SERIES

    # Projected free cash flow (lecture 7)
    def project_fcf(projected_revenue):
        components = {}
        for name in projected_ratios.columns:
            components[name] = projected_ratios[name] * projected_revenue
        return (components[EBIT_NAME] + components[DEP_AND_AM_NAME]
                - components[TAX_NAME] + components[DELTA_WC_NAME] + components[CAPEX_NAME])

    # Cost of equity, from a CAPM regression (lecture 9)
    cost_of_equity = compute_cost_of_equity(ticker, as_of_date)

    # Cost of debt (lecture 9)
    total_debt = balance_sheet["Total Debt"].iloc[-1]

    def compute_cost_of_debt():
        # The last reported value: some companies stop reporting interest expense (e.g. AAPL)
        interest_expense = financials["Interest Expense"].dropna().iloc[-1]
        return abs(interest_expense) / total_debt

    cost_of_debt = compute_cost_of_debt()

    # WACC (lecture 9). The market capitalization on as_of_date: shares from the last
    # annual report, times the last closing price before as_of_date (not stock.info,
    # which gives today's values).
    shares_outstanding = balance_sheet[SHARES_NAME].iloc[-1]
    market_price = download_prices(ticker, as_of_date)["Close"].iloc[-1]
    market_cap = shares_outstanding * market_price

    def compute_wacc():
        E = market_cap
        D = total_debt
        return E / (D + E) * cost_of_equity + D / (D + E) * cost_of_debt * (1 - TAX_RATE)

    wacc = compute_wacc()

    # Terminal value (lecture 8)
    def compute_terminal_value(fcf, wacc):
        last_fcf = fcf.iloc[-1]
        return last_fcf * (1 + US_GDP_GROWTH) / (wacc - US_GDP_GROWTH)

    # Enterprise value (lecture 8)
    def compute_enterprise_value(fcf, wacc):
        terminal_value = compute_terminal_value(fcf, wacc)
        present_value_fcf = (fcf / (1 + wacc) ** YEARS_SERIES).sum()
        present_value_tv = terminal_value / (1 + wacc) ** NUM_YEARS
        return present_value_fcf + present_value_tv

    # From enterprise value to a share price (lecture 10)
    cash_and_equivalents = balance_sheet["Cash And Cash Equivalents"].iloc[-1]
    net_debt = total_debt - cash_and_equivalents

    def compute_share_price(wacc, growth_rate):
        projected_revenue = project_revenue(growth_rate)
        fcf = project_fcf(projected_revenue)
        enterprise_value = compute_enterprise_value(fcf, wacc)
        equity_value = enterprise_value - net_debt
        return equity_value / shares_outstanding

    share_price = compute_share_price(wacc, revenue_growth_rate)

    # Sensitivity analysis (lecture 11)
    share_prices = []
    for discount in scale(wacc):
        for growth in scale(revenue_growth_rate):
            share_prices.append(compute_share_price(discount, growth))

    return float(share_price), float(min(share_prices)), float(max(share_prices))


if "__main__" == __name__:
    ticker = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    as_of_date = sys.argv[2] if len(sys.argv) > 2 else "2026-01-01"
    mid, low, high = value_company(ticker, as_of_date)
    print(f"{ticker} on {as_of_date}: predicted share price ${mid:.2f} "
          f"(sensitivity analysis: ${low:.2f} to ${high:.2f})")
