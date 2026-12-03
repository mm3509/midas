"""
The long-short portfolio of the final project, from a monthly screen (monthly_screen.py):
long the companies with both a high margin of safety and a high similarity of their risk
factors, short those with both low, num_companies in each leg (as in the notebook
examples/valuation_vs_similarity.ipynb). LazyPricesStrategy runs it with the backtester.
"""

import pandas as pd

# Margins of safety outside this range come from models that clearly fail for the company:
# below -1, the predicted share price is negative; above 5, it is more than 6 times the market price.
MIN_MARGIN = -1
MAX_MARGIN = 5
QUANTILE_STEP = 0.01


def add_signals(screen):
    """
    Adds the diff similarity (rescaled with all the companies), the average similarity of
    the three measures, and the margin of safety; keeps the companies with a plausible margin.
    """
    screen = screen.copy()
    largest_difference = screen["diff"].max()
    screen["diff_similarity"] = (largest_difference - screen["diff"]) / largest_difference
    screen["average_similarity"] = (screen["jaccard"] + screen["cosine"] + screen["diff_similarity"]) / 3
    screen["margin_of_safety"] = (screen["share_price"] - screen["market_price"]) / screen["market_price"]
    in_range = (screen["margin_of_safety"] >= MIN_MARGIN) & (screen["margin_of_safety"] <= MAX_MARGIN)
    return screen[in_range]


def select_leg(companies, quantile, leg):
    """
    The companies in the bottom (short) or top (long) quantile of both distributions.

    >>> companies = pd.DataFrame({"margin_of_safety": [-0.5, -0.2, 0.1, 0.4, 0.9],
    ...                           "average_similarity": [0.3, 0.5, 0.7, 0.9, 0.95]})
    >>> len(select_leg(companies, 0.2, "short")), len(select_leg(companies, 0.2, "long"))
    (1, 1)
    """
    if leg == "short":
        margin_limit = companies["margin_of_safety"].quantile(quantile)
        similarity_limit = companies["average_similarity"].quantile(quantile)
        return companies[(companies["margin_of_safety"] <= margin_limit)
                         & (companies["average_similarity"] <= similarity_limit)]
    margin_limit = companies["margin_of_safety"].quantile(1 - quantile)
    similarity_limit = companies["average_similarity"].quantile(1 - quantile)
    return companies[(companies["margin_of_safety"] >= margin_limit)
                     & (companies["average_similarity"] >= similarity_limit)]


def find_leg(companies, num_companies, leg):
    """Increases the quantile until the leg has at least num_companies companies; returns (leg, quantile)."""
    quantile = QUANTILE_STEP
    selected = select_leg(companies, quantile, leg)
    while len(selected) < num_companies and quantile < 0.5:
        quantile += QUANTILE_STEP
        selected = select_leg(companies, quantile, leg)
    return selected, quantile


def compute_returns(prices):
    """
    The return of each ticker from the first to the last day with a price.

    >>> compute_returns(pd.DataFrame({"A": [10, 11, 12], "B": [20, None, 15]})).round(2).to_dict()
    {'A': 0.2, 'B': -0.25}
    """
    returns = {}
    for ticker in prices.columns:
        ticker_prices = prices[ticker].dropna()
        if len(ticker_prices) >= 2:
            returns[ticker] = ticker_prices.iloc[-1] / ticker_prices.iloc[0] - 1
    return pd.Series(returns, dtype=float)


class LazyPricesStrategy:
    """
    Holds the two legs from the as-of date of the screen, every day of the backtest: a weight
    of 1/N in each of the N longs and -1/N in each of the N shorts.
    """

    def set_screen(self, screen, num_companies):
        companies = add_signals(screen)
        self.longs, self.long_quantile = find_leg(companies, num_companies, "long")
        self.shorts, self.short_quantile = find_leg(companies, num_companies, "short")
        self.tickers = self.longs["ticker"].tolist() + self.shorts["ticker"].tolist()

    def generate_positions(self, prices):
        positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        for ticker in prices.columns:
            if ticker in self.longs["ticker"].values:
                positions[ticker] = 1 / len(self.longs)
            elif ticker in self.shorts["ticker"].values:
                positions[ticker] = -1 / len(self.shorts)
        return positions
