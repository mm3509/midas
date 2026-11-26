"""
Drop trading: buy after a large drop that stabilized, sell after a recovery.

TODO: from ~/code/backtester/drop_trading.py and the assignment 8-9 solutions.

Usage, from ~/code/midas: PYTHONPATH=src python src/midas/strategies/drop_trading.py
"""

import pandas as pd

from midas.strategies.assignment_8_solution_drop_signal import buy_signal, helper_window_max_drawdown
from midas.strategies.assignment_9_solution_sell_signal import sell_signal, RECOVERY_TRAILING_WINDOW, RECOVERY_SINCE_BUY

# Buy signal: a drop of more than LONG_MIN_DRAWDOWN over LONG_WINDOW days, which
# stabilized, with a drawdown below SHORT_MAX_DRAWDOWN over the last SHORT_WINDOW days
LONG_WINDOW = 20
LONG_MIN_DRAWDOWN = 0.15
SHORT_WINDOW = LONG_WINDOW // 4  # an integer, to slice the prices
SHORT_MAX_DRAWDOWN = LONG_MIN_DRAWDOWN / 5

# Buy signal for several stocks: an excess drop, i.e. the drawdown of the stock minus the
# drawdown of the market over LONG_WINDOW days, above LONG_MIN_EXCESS_DRAWDOWN
LONG_MIN_EXCESS_DRAWDOWN = 0.15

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

# Companies funded by Y Combinator, with the Yahoo Finance ticker of the public ones
# Public companies funded by Y Combinator, from ycombinator.json. Excluded: CLVR (Clever
# Leaves, not clever.com; corrupt prices), NRIX (Nurix, not nurx.com), GENI (Genius Sports,
# not genius.com), AI.TO (Atrium Mortgage, not atrium.co), MZ and GOAT (no prices: private).
YCOMBINATOR_TICKERS = ["ABNB", "CART", "DASH", "DBX", "DNA", "COIN", "RDDT", "GTLB", "RGTI",
                       "AMPL", "PD", "WEAV"]
YCOMBINATOR_START = "2018-01-01"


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


def excess_buy_signal(prices, market_prices, long_window, long_min_excess_drawdown,
                      short_window, short_max_drawdown):
    """
    Like buy_signal, but the drop is in excess of the market's: the drawdown of the stock
    minus the drawdown of the market over the long window must exceed long_min_excess_drawdown.
    The stabilization criterion is unchanged.

    A flat market: the excess drop is the drop of the stock, as in buy_signal:
    >>> excess_buy_signal([100, 90, 80, 79, 79.5], [100] * 5, 4, 0.1, 2, 0.02)
    [False, False, False, True, True]

    The market drops as much as the stock: no excess drop, no buy:
    >>> excess_buy_signal([100, 90, 80, 79, 79.5], [100, 90, 80, 79, 79.5], 4, 0.1, 2, 0.02)
    [False, False, False, False, False]

    The stock drops 21%, the market 15%: an excess drop of 6%, below 10%:
    >>> excess_buy_signal([100, 90, 80, 79, 79.5], [100, 95, 85, 86, 86], 4, 0.1, 2, 0.02)
    [False, False, False, False, False]
    """
    signal = []
    for i in range(len(prices)):
        if i < long_window - 1:
            signal.append(False)
            continue
        excess_drawdown = (helper_window_max_drawdown(prices, i, long_window)
                           - helper_window_max_drawdown(market_prices, i, long_window))
        dropped = long_min_excess_drawdown < excess_drawdown
        stabilized = helper_window_max_drawdown(prices, i, short_window) < short_max_drawdown
        signal.append(dropped and stabilized)
    return signal


def helper_first_stock_to_buy(prices, buy, i):
    """
    The first stock, in the order of the columns of prices, with a buy signal and a price on day i.
    >>> prices = pd.DataFrame({"A": [100, 100], "B": [100, 90], "C": [100, 80]})
    >>> helper_first_stock_to_buy(prices, {"A": [False, False], "B": [False, True], "C": [False, True]}, 1)
    'B'
    >>> print(helper_first_stock_to_buy(prices, {"A": [False, False], "B": [False, True], "C": [False, True]}, 0))
    None
    """
    for column in prices.columns:
        if buy[column][i] and not pd.isna(prices[column].iloc[i]):
            return column
    return None


def generate_positions_one_stock(prices, market_prices, long_window, long_min_excess_drawdown,
                                 short_window, short_max_drawdown, min_holding_window,
                                 min_annual_return, recovery=RECOVERY_TRAILING_WINDOW):
    """
    prices: a DataFrame with one column per stock; market_prices: a list of the market's
    prices on the same days. Fully invested in at most one stock: on a day out of the
    market, buys the first stock with an excess-drop buy signal (in the order of the
    columns), and holds it until its sale; buy signals of other stocks are ignored meanwhile.
    Positions as in generate_positions: 1 from the day after the purchase to the day of the sale.

    B drops first: buy B on day 3 and sell it on day 5; A's buy signals on days 4 and 5 come
    while holding B, so they are ignored; then C drops: buy C on day 9 and sell it on day 11:
    >>> prices = pd.DataFrame({"A": [100, 100, 90, 80, 79, 79.5, 79.2, 79.4, 80, 81, 82, 83],
    ...                        "B": [100, 90, 80, 79, 79.5, 80, 81, 82, 83, 84, 85, 86],
    ...                        "C": [100, 100, 100, 100, 100, 100, 100, 90, 80, 79, 79.5, 80]})
    >>> flat_market = [100] * 12
    >>> positions = generate_positions_one_stock(prices, flat_market, 4, 0.1, 2, 0.02, 2, 0.10)
    >>> positions["A"].tolist()
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    >>> positions["B"].tolist()
    [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    >>> positions["C"].tolist()
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    If the market drops like B, B's drop is not in excess of the market's. On day 4, A's
    excess drop is only 21% - 12% = 9%; on day 5, it is 12% - 1% = 11%: buy A on day 5,
    and sell it on day 8:
    >>> market = [100, 90, 80, 79, 79.5, 80, 81, 82, 83, 84, 85, 86]
    >>> positions = generate_positions_one_stock(prices, market, 4, 0.1, 2, 0.02, 2, 0.10)
    >>> positions["A"].tolist()
    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    >>> positions["B"].tolist()
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    """
    buy = {}
    for column in prices.columns:
        buy[column] = excess_buy_signal(prices[column].tolist(), market_prices, long_window,
                                        long_min_excess_drawdown, short_window, short_max_drawdown)

    positions = pd.DataFrame(0, index=prices.index, columns=prices.columns)
    i = 0
    while i < len(prices):
        stock = helper_first_stock_to_buy(prices, buy, i)
        if stock is not None:
            holding_period = helper_holding_period(prices[stock].tolist(), i, long_window,
                                                   min_holding_window, min_annual_return, recovery)
            positions.iloc[i + 1:i + holding_period + 1, positions.columns.get_loc(stock)] = 1
            i += holding_period
        i += 1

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


class OneStockDropTradingStrategy:

    def set_market_prices(self, market_prices):
        self.market_prices = market_prices

    def generate_positions(self, prices):
        # The market's prices on the days of the stocks' prices
        market_prices = self.market_prices.reindex(prices.index).tolist()
        return generate_positions_one_stock(prices, market_prices, LONG_WINDOW,
                                            LONG_MIN_EXCESS_DRAWDOWN, SHORT_WINDOW,
                                            SHORT_MAX_DRAWDOWN, MIN_HOLDING_WINDOW,
                                            MIN_ANNUAL_RETURN, recovery=RECOVERY)


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')

    # Backtest on an index
    from midas.backtester import Backtester, helper_download_prices

    backtester = Backtester()
    backtester.set_benchmark(MARKET)
    backtester.load_prices_from_yahoo([MARKET], START, END)
    backtester.set_strategy(DropTradingStrategy())
    backtester.run()
    print(f"From {START} to {END}:")
    backtester.print_results()

    # Backtest on the public companies funded by Y Combinator, at most one at a time
    backtester = Backtester()
    backtester.set_benchmark(MARKET)
    backtester.load_prices_from_yahoo(YCOMBINATOR_TICKERS, YCOMBINATOR_START, END)
    strategy = OneStockDropTradingStrategy()
    strategy.set_market_prices(helper_download_prices([MARKET], YCOMBINATOR_START, END)[MARKET])
    backtester.set_strategy(strategy)
    backtester.run()
    print(f"\n{len(YCOMBINATOR_TICKERS)} companies funded by Y Combinator, from {YCOMBINATOR_START} to {END}:")
    backtester.print_results()
    traded = backtester.positions.sum()
    print("Days held, by company:")
    print(traded[traded > 0].sort_values(ascending=False).to_string())
