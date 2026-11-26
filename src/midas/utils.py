"""
Utilities shared by the valuation and the backtests: the number of trading days in a year
and the conversion of interest rates between periods.
"""

DAYS_IN_YEAR = 252  # trading days


def convert_interest_rate(r1, days1, days2):
    """
    Assignment 1: converts an interest rate over days1 days to one over days2 days.
    >>> convert_interest_rate(0.05, 360, 1)
    0.000135...
    >>> convert_interest_rate(0.05, 360, 30)
    0.004074...
    >>> convert_interest_rate(0.05, 360, 180)
    0.024695...
    >>> round(convert_interest_rate(0.04, 252, 1), 6)
    0.000156
    >>> convert_interest_rate(0.04, 252, 252)
    0.04
    """
    if days1 == days2:
        return r1
    return (1 + r1) ** (days2 / days1) - 1
