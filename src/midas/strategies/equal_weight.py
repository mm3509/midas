"""
Equal weight (1/N) of the SP500 constituents of each day: the replication of the
equal-weight SP500 (refactored from ~/code/backtester/sp500_replication.py), with the
survivorship and look-ahead biases as options.

Usage, from ~/code/midas: PYTHONPATH=src python src/midas/strategies/equal_weight.py
"""

import pandas as pd

from midas.data import crsp, sp500

BENCHMARK_TICKER = "^SP500EW"  # equal-weight SP500, without dividends
START = "2006-12-08"  # first day of ^SP500EW on Yahoo Finance
END = "2025-12-31"  # included; CRSP's latest data


class EqualWeightStrategy:

    def set_returns(self, returns):
        self.returns = returns

    def set_biases(self, survivorship_biased, look_ahead_biased):
        self.survivorship_biased = survivorship_biased
        self.look_ahead_biased = look_ahead_biased

    def generate_positions(self, prices):
        """
        A weight of 1/N in each of the N constituents of the day with a return.
        >>> returns = pd.DataFrame({1: [0.01, 0.02], 2: [float("nan"), 0.01]},
        ...                        index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
        >>> strategy = EqualWeightStrategy()
        >>> strategy.set_returns(returns)
        >>> strategy.membership = pd.DataFrame(True, index=returns.index, columns=returns.columns)
        >>> strategy.generate_positions(None).values.tolist()
        [[1.0, 0.0], [0.5, 0.5]]
        """
        if not hasattr(self, "membership"):
            self.membership = sp500.load_membership(self.returns.index, self.returns.columns,
                                                    self.survivorship_biased, self.look_ahead_biased)
        # Hold a member only on days it has a return, e.g. not before its IPO
        held = self.membership & self.returns.notna()
        return held.astype(float).div(held.sum(axis=1), axis=0).fillna(0)


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')

    from midas.backtester import Backtester

    returns = crsp.load_sp500_daily_returns(START, END)
    for survivorship_biased in [False, True]:
        for look_ahead_biased in [False, True]:
            strategy = EqualWeightStrategy()
            strategy.set_returns(returns)
            strategy.set_biases(survivorship_biased, look_ahead_biased)
            print(f"\nsurvivorship_biased={survivorship_biased}, look_ahead_biased={look_ahead_biased}")
            unbiased = not survivorship_biased and not look_ahead_biased
            Backtester(strategy, prices=crsp.returns_to_prices(returns),
                       benchmark=BENCHMARK_TICKER if unbiased else None)
