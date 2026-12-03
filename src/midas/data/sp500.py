"""
The constituents of the SP500 on each day, from CRSP (refactored from
~/code/backtester/sp500_replication.py).

CRSP's history has one row per spell in the index: the permno, the first day, and the last
day (included). On a given day, the constituents are the permnos with a spell that covers it.

Two biases to avoid in a backtest, which the arguments of build_membership can turn on for
teaching:
- survivorship bias: keeping only the stocks still in the index on the last day;
- look-ahead bias: counting a stock as a member before the day it joined the index.
"""

import pandas as pd

from midas.data.crsp import PERMNO, MEMBERSHIP_START_DATE, MEMBERSHIP_END_DATE, load_sp500_history


def constituents(history, day):
    """
    The permnos in the SP500 on day, both ends of a spell included.
    >>> history = pd.DataFrame({PERMNO: [1, 2, 3],
    ...                         MEMBERSHIP_START_DATE: pd.to_datetime(["2020-01-02", "2020-01-03", "2019-01-02"]),
    ...                         MEMBERSHIP_END_DATE: pd.to_datetime(["2020-01-02", "2020-12-31", "2019-12-31"])})
    >>> constituents(history, pd.Timestamp("2020-01-02"))
    [1]
    >>> constituents(history, pd.Timestamp("2020-01-03"))
    [2]
    """
    in_index = (history[MEMBERSHIP_START_DATE] <= day) & (day <= history[MEMBERSHIP_END_DATE])
    return sorted(history.loc[in_index, PERMNO].tolist())


def build_membership(history, days, permnos, survivorship_biased=False, look_ahead_biased=False):
    """
    A DataFrame with one row per day and one column per permno: True if the stock is in the
    SP500 on that day (constituents of that day).
    >>> history = pd.DataFrame({PERMNO: [1, 2],
    ...                         MEMBERSHIP_START_DATE: pd.to_datetime(["2020-01-02", "2020-01-03"]),
    ...                         MEMBERSHIP_END_DATE: pd.to_datetime(["2020-01-02", "2020-12-31"])})
    >>> days = pd.to_datetime(["2020-01-02", "2020-01-03"])
    >>> build_membership(history, days, [1, 2]).values.tolist()
    [[True, False], [False, True]]

    Survivorship bias: only stock 2 is still in the index on the last day:
    >>> build_membership(history, days, [1, 2], survivorship_biased=True).values.tolist()
    [[False, False], [False, True]]

    Look-ahead bias: stock 2 counts as a member from the first day:
    >>> build_membership(history, days, [1, 2], look_ahead_biased=True).values.tolist()
    [[True, True], [False, True]]
    """
    if survivorship_biased:
        survivors = constituents(history, days[-1])
        history = history[history[PERMNO].isin(survivors)]
    if look_ahead_biased:
        history = history.copy()
        history[MEMBERSHIP_START_DATE] = days[0]

    membership = pd.DataFrame(False, index=days, columns=permnos)
    for day in days:
        membership.loc[day] = membership.columns.isin(constituents(history, day))
    return membership


def load_membership(days, permnos, survivorship_biased=False, look_ahead_biased=False):
    return build_membership(load_sp500_history(), days, permnos, survivorship_biased, look_ahead_biased)
