import utils


def sell_signal(prices, window, min_annual_return):
    """
    >>> sell_signal([100, 90, 80, 79, 79.5, 80, 81], 2, 0.10)
    [False, False, False, False, False, True, True]
    >>> sell_signal([100, 101, 100.5, 100.2], 2, 0.5)
    [False, False, True, False]
    >>> sell_signal([100, 100.01, 100.02], 1, 0.10)
    [False, False, False]
    """
    signal = []
    for i in range(len(prices)):
        this_signal = False

        if window <= i:
            gain = (prices[i] / prices[i - window]) - 1
            annual_return = utils.convert_interest_rate(gain, window, utils.DAYS_IN_YEAR)
            this_signal = annual_return > min_annual_return

        signal.append(this_signal)
    return signal


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')
