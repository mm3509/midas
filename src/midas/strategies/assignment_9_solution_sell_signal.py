from numpy import float64

from midas import utils


RECOVERY_TRAILING_WINDOW = "trailing"
RECOVERY_SINCE_BUY = "buy"


def sell_signal(prices, min_window, min_annual_return, recovery=None):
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
        if i < min_window:
            signal.append(False)
            continue

        if isinstance(recovery, (int, float, float64)):
            signal.append(recovery < prices[i])
            continue

        if recovery == RECOVERY_TRAILING_WINDOW:
            reference = prices[i - min_window]
            window = min_window
        elif recovery == RECOVERY_SINCE_BUY:
            reference = prices[i]
            window = i
        else:
            assert False, "unknown recovery type: " + recovery

        gain = prices[i] / reference - 1
        annual_return = utils.convert_interest_rate(gain, window, utils.DAYS_IN_YEAR)
        signal.append(annual_return > min_annual_return)

    return signal


def sell_signal_recovery(prices, min_window, min_annual_return):

    signal = []
    for i in range(len(prices)):
        this_signal = False

        if min_window <= i:
            gain = (prices[i] / prices[0]) - 1


if '__main__' == __name__:
    import doctest
    tests_failed, tests_run = doctest.testmod(optionflags=doctest.ELLIPSIS)
    if 0 < tests_run:
        assert 0 == tests_failed, 'Some doc-tests failed, exiting...'
        print('Your doc-tests pass, congratulations!')
    else:
        print('Unable to run doc-tests, please see Miguel!')
