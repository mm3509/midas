"""
Drop trading: buy after a large drop that stabilized, sell after a recovery.

TODO: from ~/code/backtester/drop_trading.py and the assignment 8-9 solutions.

Usage, from ~/code/midas: PYTHONPATH=src python src/midas/strategies/drop_trading.py
"""

import utils

from assignment_8_solution_drop_signal import buy_signal
from assignment_9_solution_sell_signal import sell_signal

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


def generate_positions(prices):
    """
    Buys at the close of a day with a buy signal, and sells at the close of the first day
    with a sell signal after the purchase. The backtester multiplies the position of a day by
    the return of that day, so the position is 1 from the day after the purchase to the day
    of the sale (included), and 0 otherwise. Without a sale, it holds until the last day.

    A drop from 100 to 88 that stabilizes: buy on day 19, sell on day 25 when the price
    recovers to 90; on day 26, a new buy signal, but no day left to hold:
    >>> prices = [100] * 15 + [88] * 10 + [90] * 2
    >>> generate_positions(prices)[15:]
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]

    Without a recovery, it holds until the last day:
    >>> generate_positions([100] * 15 + [88] * 10)[15:]
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

    Without a drop, it never buys:
    >>> sum(generate_positions([100] * 30))
    0
    """
    buy = buy_signal(prices, LONG_WINDOW, LONG_MIN_DRAWDOWN, SHORT_WINDOW, SHORT_MAX_DRAWDOWN)

    positions = []
    i = 0
    while i < len(prices):
        positions.append(0)
        if buy[i]:
            sell = sell_signal(prices[i:], MIN_HOLDING_WINDOW, MIN_ANNUAL_RETURN)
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
        One column of positions for each column of prices.
        >>> import pandas as pd
        >>> prices = pd.DataFrame({SP500: [100] * 15 + [88] * 10 + [90] * 2})
        >>> strategy = DropTradingStrategy()
        >>> strategy.generate_positions(prices)[SP500].tolist()[15:]
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
        """
        positions = prices.copy()
        for column in prices.columns:
            positions[column] = generate_positions(prices[column].tolist())
        return positions


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')

    # Backtest on the SP500 index
    from midas.backtester import Backtester

    backtester = Backtester()
    backtester.set_benchmark(SP500)
    backtester.load_prices_from_yahoo([SP500], START, END)
    backtester.set_strategy(DropTradingStrategy())
    backtester.run()
    print(f"From {START} to {END}:")
    backtester.print_results()

    positions = backtester.positions[SP500]
    num_trades = ((positions == 1) & (positions.shift(1, fill_value=0) == 0)).sum()
    print(f"Time in market: {positions.mean():.1%}, {num_trades} trades")
