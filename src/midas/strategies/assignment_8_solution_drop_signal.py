def helper_compute_max_drawdown(prices):
    """
    >>> helper_compute_max_drawdown([100, 120, 90, 95, 130, 80])
    0.3846...
    >>> helper_compute_max_drawdown([100, 110, 120])
    0
    >>> helper_compute_max_drawdown([100, 50])
    0.5
    """
    max_drawdown = 0
    peak = prices[0]
    for price in prices:
        if price > peak:
            peak = price
        drawdown = (peak - price) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    return max_drawdown


def helper_window_max_drawdown(prices, i, window):
    """Maximum drawdown over the window prices that end on day i (included)."""
    return helper_compute_max_drawdown(prices[i - window + 1:i + 1])


def buy_signal(prices, long_window, long_min_drawdown, short_window, short_max_drawdown):
    """
    >>> buy_signal([100, 90, 80, 79, 79.5], 4, 0.1, 2, 0.02)
    [False, False, False, True, True]
    >>> buy_signal([100, 90, 80, 70, 60], 4, 0.1, 2, 0.02)
    [False, False, False, False, False]
    >>> buy_signal([100, 101, 102, 103], 3, 0.1, 2, 0.02)
    [False, False, False, False]
    >>> buy_signal([100, 90], 3, 0.1, 2, 0.02)
    [False, False]
    """
    signal = []
    for i in range(len(prices)):
        if i < long_window - 1:
            signal.append(False)
            continue
        dropped = long_min_drawdown < helper_window_max_drawdown(prices, i, long_window)
        stabilized = helper_window_max_drawdown(prices, i, short_window) < short_max_drawdown
        signal.append(dropped and stabilized)
    return signal


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')
