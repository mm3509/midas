"""
Drop trading: buy after a large drop that stabilized, sell after a recovery.

TODO: from ~/code/backtester/drop_trading.py and the assignment 8-9 solutions.

Usage, from ~/code/midas: PYTHONPATH=src python src/midas/strategies/drop_trading.py
"""

import pandas as pd

from midas.data import crsp, sp500
from midas.strategies.assignment_8_solution_drop_signal import buy_signal, helper_compute_max_drawdown
from midas.strategies.assignment_9_solution_sell_signal import sell_signal, RECOVERY_TRAILING_WINDOW, RECOVERY_SINCE_BUY

# Buy signal: a drop of more than LONG_MIN_DRAWDOWN over LONG_WINDOW days, which
# stabilized, with a drawdown below SHORT_MAX_DRAWDOWN over the last SHORT_WINDOW days
LONG_WINDOW = 20
LONG_MIN_DRAWDOWN = 0.1
SHORT_WINDOW = LONG_WINDOW // 4  # an integer, to slice the prices
SHORT_MAX_DRAWDOWN = LONG_MIN_DRAWDOWN / 5

# Sell signal: an annualized return above MIN_ANNUAL_RETURN over the last MIN_HOLDING_WINDOW days
MIN_HOLDING_WINDOW = 5
MIN_ANNUAL_RETURN = 0.1

# Backtest
SP500 = "^GSPC"
NASDAQ100 = "QQQ"

RECOVERY = None  # None means: pass a price to gauge comparison
RECOVERY = RECOVERY_SINCE_BUY
RECOVERY = RECOVERY_TRAILING_WINDOW

MARKET = NASDAQ100
MARKET = SP500

START = "1980-01-01"
END = "2025-12-31"  # included

# SP500 stocks from CRSP: always NUM_STOCKS stocks, those with the largest drops. CRSP's
# daily returns start on 2006-12-08: the first LONG_WINDOW days only compute the signals.
NUM_STOCKS = 10
# After a sale, a stock cannot be bought again on that day nor the next BLOCK_DAYS days
BLOCK_DAYS = 5
SP500_STOCKS_START = "2006-12-08"


def helper_find_first_true(signal):
    """
    >>> helper_find_first_true([False, True, True])
    1
    >>> print(helper_find_first_true([False, False]))
    None
    """
    for i in range(len(signal)):
        if signal[i]:
            return i
    return None


def generate_positions(prices, long_window, long_min_drawdown, short_window, short_max_drawdown,
                       min_holding_window, min_annual_return, recovery=RECOVERY_TRAILING_WINDOW):
    """
    Buys at the close of a day with a buy signal, and sells at the close of the first day
    with a sell signal after the purchase. The backtester multiplies the position of a day by
    the return of that day, so the position is 1 from the day after the purchase to the day
    of the sale (included), and 0 otherwise. Without a sale, it holds until the last day.

    A drop from 100 to 79 that stabilizes: buy on day 3, sell on day 5 when the price
    recovers to 80:
    >>> generate_positions([100, 90, 80, 79, 79.5, 80, 81, 82], 4, 0.1, 2, 0.02, 2, 0.10)
    [0, 0, 0, 0, 1, 1, 0, 0]

    Without a recovery, it holds until the last day:
    >>> generate_positions([100, 90, 80, 79, 79.5, 79, 78], 4, 0.1, 2, 0.02, 2, 0.10)
    [0, 0, 0, 0, 1, 1, 1]

    Without a drop, it never buys:
    >>> generate_positions([100, 101, 102, 103], 3, 0.1, 2, 0.02, 2, 0.10)
    [0, 0, 0, 0]
    """
    buy = buy_signal(prices, long_window, long_min_drawdown, short_window, short_max_drawdown)

    positions = []
    i = 0
    while i < len(prices):
        positions.append(0)
        if buy[i]:
            holding_period = helper_holding_period(prices, i, long_window, min_holding_window,
                                                   min_annual_return, recovery)
            positions.extend([1] * holding_period)
            i += holding_period
        i += 1

    return positions


def helper_holding_period(prices, i, long_window, min_holding_window, min_annual_return, recovery):
    """
    Number of days from the purchase at the close of day i to the sale (included). Without a
    sale, it holds until the last day with a price: a stock that stops trading (e.g. after a
    delisting) has missing prices, and is sold on its last day with a price.
    >>> helper_holding_period([100, 90, 80, 79, 79.5, 80, 81, 82], 3, 4, 2, 0.10, RECOVERY_TRAILING_WINDOW)
    2
    >>> nan = float("nan")
    >>> helper_holding_period([100, 90, 80, 79, 79.5, 79, 78, nan, nan], 3, 4, 2, 0.10, RECOVERY_TRAILING_WINDOW)
    3
    """
    if recovery is None:
        recovery = max(prices[i - long_window:i - 1])

    last_day = i
    while last_day + 1 < len(prices) and not pd.isna(prices[last_day + 1]):
        last_day += 1

    sell = sell_signal(prices[i:last_day + 1], min_holding_window, min_annual_return, recovery=recovery)
    holding_period = helper_find_first_true(sell)
    if holding_period is None:  # no sale before the last day with a price
        holding_period = last_day - i
    return holding_period


def rolling_max_drawdown(prices, window):
    """
    Maximum drawdown over the window days that end on each day, for each column of prices;
    missing (NaN) until the window is full, or if a price is missing in the window.
    >>> prices = pd.DataFrame({"A": [100, 90, 95, 80]})
    >>> rolling_max_drawdown(prices, 2)["A"].round(3).tolist()
    [nan, 0.1, 0.0, 0.158]
    """
    return prices.rolling(window).apply(helper_compute_max_drawdown, raw=True)


def generate_positions_top_drops(prices, members, num_stocks, long_window, long_min_drawdown,
                                 short_window, short_max_drawdown, min_holding_window,
                                 min_annual_return, block_days, recovery=RECOVERY_TRAILING_WINDOW):
    """
    prices: a DataFrame with one column per stock; members: a DataFrame of the same shape,
    True if the stock is in the index on that day. The portfolio has num_stocks slots, each
    with a weight of 1 / num_stocks. Each day, at the close:
    - sells the stocks that recovered (the sell signal, as in generate_positions), and
      blocks them on that day and the next block_days days;
    - fills the empty slots with the stocks with the largest drops among the candidates:
      the constituents of the index that day (members), not held, not blocked, that fell
      more than long_min_drawdown over the long window, and not more than
      short_max_drawdown over the short window (they stabilized). If there are not enough
      candidates, the remaining slots stay in cash until the next day.
    Raises ValueError if the index has fewer stocks than slots.

    On day 3, A fell 21% over 4 days and B 9%; C did not fall. With a minimum drop of 10%,
    only A is a candidate: buy it, with a weight of 1/2, and keep the other slot in cash.
    A recovers and is sold on day 5:
    >>> days = pd.date_range("2020-01-01", periods=10)
    >>> prices = pd.DataFrame({"A": [100, 90, 80, 79, 79.5, 80, 81, 82, 83, 84],
    ...                        "B": [100, 95, 92, 91, 91, 91.2, 91.1, 91.3, 92, 93],
    ...                        "C": [100, 100, 100, 100, 99.5, 99.8, 99.9, 100, 100.1, 100.2]},
    ...                       index=days)
    >>> members = pd.DataFrame(True, index=days, columns=prices.columns)
    >>> positions = generate_positions_top_drops(prices, members, 2, 4, 0.1, 2, 0.02, 2, 0.10, 5)
    >>> positions.sum(axis=1).tolist()
    [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]

    With a minimum drop of 5%, B is a candidate too:
    >>> positions = generate_positions_top_drops(prices, members, 2, 4, 0.05, 2, 0.02, 2, 0.10, 5)
    >>> positions["B"].tolist()
    [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]

    The block: D falls 20%, is bought on day 5 and sold on day 6. It is still down 19.5%
    over 6 days, so without the block it is bought again on day 7; with a block of 5 days,
    the slot stays in cash:
    >>> d_prices = pd.DataFrame({"D": [100, 100, 100, 100, 80, 80, 80.5, 80.5, 80.5, 80.5, 80.5, 80.5]},
    ...                         index=pd.date_range("2020-01-01", periods=12))
    >>> d_members = pd.DataFrame(True, index=d_prices.index, columns=d_prices.columns)
    >>> generate_positions_top_drops(d_prices, d_members, 1, 6, 0.1, 2, 0.02, 1, 0.10, 0)["D"].tolist()
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    >>> generate_positions_top_drops(d_prices, d_members, 1, 6, 0.1, 2, 0.02, 1, 0.10, 5)["D"].tolist()
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    Fewer stocks in the index than slots:
    >>> generate_positions_top_drops(prices, members, 4, 4, 0.1, 2, 0.02, 2, 0.10, 5)
    Traceback (most recent call last):
    ...
    ValueError: On 2020-01-04, only 3 stocks in the index for 4 slots
    """
    long_drawdowns = rolling_max_drawdown(prices, long_window)
    short_drawdowns = rolling_max_drawdown(prices, short_window)
    weight = 1 / num_stocks

    positions = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    sale_days = {}  # for each stock held, the day of its sale (included)
    blocked_until = {}  # for each stock sold, the last day it cannot be bought
    for i in range(long_window - 1, len(prices)):
        for stock in list(sale_days):
            if sale_days[stock] <= i:  # sold at the close of day i
                blocked_until[stock] = sale_days[stock] + block_days
                del sale_days[stock]

        day = prices.index[i]
        if members.loc[day].sum() < num_stocks:
            raise ValueError(f"On {day.date()}, only {members.loc[day].sum()} stocks in the "
                             f"index for {num_stocks} slots")

        num_to_buy = num_stocks - len(sale_days)
        if num_to_buy == 0:
            continue

        blocked = []
        for stock in blocked_until:
            if i <= blocked_until[stock]:
                blocked.append(stock)

        dropped = long_drawdowns.loc[day] > long_min_drawdown
        stabilized = short_drawdowns.loc[day] < short_max_drawdown
        candidates = long_drawdowns.loc[day][members.loc[day] & dropped & stabilized]
        candidates = candidates.drop(list(sale_days) + blocked, errors="ignore")

        # If there are fewer candidates than empty slots, the rest stays in cash
        for stock in candidates.sort_values(ascending=False).index[:num_to_buy]:
            holding_period = helper_holding_period(prices[stock].tolist(), i, long_window,
                                                   min_holding_window, min_annual_return, recovery)
            positions.iloc[i + 1:i + holding_period + 1, positions.columns.get_loc(stock)] = weight
            sale_days[stock] = i + holding_period

    return positions


class DropTradingStrategy:

    def generate_positions(self, prices):
        """
        One column of positions for each column of prices, with the global parameters.
        A drop from 100 to 88 that stabilizes: buy on day 19, sell on day 25 when the price
        recovers to 90; on day 26, a new buy signal, but no day left to hold:
        """
        positions = prices.copy()
        for column in prices.columns:
            positions[column] = generate_positions(prices[column].tolist(),
                                                   LONG_WINDOW, LONG_MIN_DRAWDOWN,
                                                   SHORT_WINDOW, SHORT_MAX_DRAWDOWN,
                                                   MIN_HOLDING_WINDOW, MIN_ANNUAL_RETURN,
                                                   recovery=RECOVERY)
        return positions


class TopDropsStrategy:

    def set_members(self, members):
        self.members = members

    def generate_positions(self, prices):
        return generate_positions_top_drops(prices, self.members, NUM_STOCKS, LONG_WINDOW,
                                            LONG_MIN_DRAWDOWN, SHORT_WINDOW, SHORT_MAX_DRAWDOWN,
                                            MIN_HOLDING_WINDOW, MIN_ANNUAL_RETURN, BLOCK_DAYS,
                                            recovery=RECOVERY)


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')

    # Backtest on an index
    from midas.backtester import Backtester

    print(f"From {START} to {END}:")
    Backtester(DropTradingStrategy(), tickers=[MARKET], start=START, end=END, benchmark=MARKET)

    # Backtest on the SP500 stocks, with CRSP: every stock that was in the index since
    # SP500_STOCKS_START (no survivorship bias), bought only while in the index (no
    # look-ahead bias)
    returns = crsp.load_sp500_daily_returns(SP500_STOCKS_START, END)
    members = sp500.load_membership(returns.index, returns.columns)
    strategy = TopDropsStrategy()
    strategy.set_members(members)
    print(f"\n{NUM_STOCKS} SP500 stocks with the largest drops, from {SP500_STOCKS_START} to {END}:")
    backtester = Backtester(strategy, prices=crsp.returns_to_prices(returns), benchmark=MARKET)
    num_held = (backtester.positions > 0).sum(axis=1).iloc[LONG_WINDOW:]
    print(f"Stocks held per day: {num_held.min()} to {num_held.max()}; "
          f"{num_held.eq(NUM_STOCKS).mean():.1%} of the days with all {NUM_STOCKS} slots invested")
