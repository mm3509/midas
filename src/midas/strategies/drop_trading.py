"""
Drop trading: buy after a large drop that stabilized, sell after a recovery.

TODO: from ~/code/backtester/drop_trading.py and the assignment 8-9 solutions.

Usage, from ~/code/midas: PYTHONPATH=src python src/midas/strategies/drop_trading.py
"""

from midas.strategies.assignment_8_solution_drop_signal import buy_signal
from midas.strategies.assignment_9_solution_sell_signal import sell_signal, RECOVERY_TRAILING_WINDOW, RECOVERY_SINCE_BUY

# Buy signal: a drop of more than LONG_MIN_DRAWDOWN over LONG_WINDOW days, which
# stabilized, with a drawdown below SHORT_MAX_DRAWDOWN over the last SHORT_WINDOW days
LONG_WINDOW = 20
LONG_MIN_DRAWDOWN = 0.15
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
            if recovery is None:
                recovery_local = max(prices[i - long_window:i - 1])
            else:
                recovery_local = recovery
            sell = sell_signal(prices[i:], min_holding_window, min_annual_return, recovery=recovery_local)
            holding_period = helper_find_first_true(sell)
            if holding_period is None:  # no sale before the last day
                holding_period = len(prices) - 1 - i
            positions.extend([1] * holding_period)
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

    backtester = Backtester()
    backtester.set_benchmark(MARKET)
    backtester.load_prices_from_yahoo([MARKET], START, END)
    backtester.set_strategy(DropTradingStrategy())
    backtester.run()
    print(f"From {START} to {END}:")
    backtester.print_results()
