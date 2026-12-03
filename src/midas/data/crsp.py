"""
CRSP (through WRDS): the SP500 membership and the daily returns of its members.

From ~/code/backtester/wrds.py and crsp.py. To avoid survivorship bias, the daily returns
cover every stock that was in the SP500 at some point since the start date, including the
ones that left the index or stopped trading. To avoid look-ahead bias, use the constituents
of each day (midas.data.sp500), not today's list of members.
"""

import pandas as pd

from midas.data.wrds import cached_query

PERMNO = "permno"  # CRSP's identifier of a security
MEMBERSHIP_START_DATE = "mbrstartdt"
MEMBERSHIP_END_DATE = "mbrenddt"  # the last day in the index (included)
DATE = "dlycaldt"
DAILY_RETURN = "dlyretx"  # price change only, excludes dividends (dlyret includes them)

SP500_HISTORY_SQL = f"""
    SELECT {PERMNO}, {MEMBERSHIP_START_DATE}, {MEMBERSHIP_END_DATE}
    FROM crsp_a_indexes.dsp500list_v2
    ORDER BY {MEMBERSHIP_START_DATE}
"""

# Each :name placeholder is filled by the params_dict key with the same name.
# BETWEEN includes both the start and the end dates.
SP500_DAILY_RETURNS_SQL = f"""
    SELECT {PERMNO}, {DATE}, {DAILY_RETURN}
    FROM crsp.dsf_v2
    WHERE {PERMNO} IN (SELECT {PERMNO} FROM crsp_a_indexes.dsp500list_v2
                       WHERE {MEMBERSHIP_END_DATE} >= :start)
      AND {DATE} BETWEEN :start AND :end
    ORDER BY {PERMNO}, {DATE}
"""


# Every US common stock listed on the NYSE, NYSE American, or Nasdaq, including the ones that
# were delisted later (no survivorship bias). dlyret includes dividends and the delisting
# return; dlyprc is the closing price (negative when it is a bid-ask average); dlycap is the
# market capitalization in $ thousands.
COMMON_STOCKS_SQL = f"""
    SELECT {PERMNO}, {DATE}, dlyret, dlyprc, dlycap
    FROM crsp.dsf_v2
    WHERE {DATE} BETWEEN :start AND :end
      AND sharetype = 'NS' AND securitytype = 'EQTY' AND securitysubtype = 'COM'
      AND usincflg = 'Y' AND issuertype IN ('ACOR', 'CORP')
      AND primaryexch IN ('N', 'A', 'Q')
"""

SP500_INDEX_SQL = """
    SELECT caldt, sprtrn
    FROM crsp.dsp500_v2
    WHERE caldt BETWEEN :start AND :end
"""


def load_common_stocks_daily(first_year, last_year, force_refresh=False):
    """
    Daily total returns (dlyret), prices, and market capitalizations of every US common stock, one row per stock and
    day, from first_year to last_year (included). Downloaded and cached one year at a time:
    the whole period at once took more than 50 minutes.
    """
    years = []
    for year in range(first_year, last_year + 1):
        data = cached_query(f"common_stocks_daily_with_caps_{year}", COMMON_STOCKS_SQL, date_columns_to_parse=[DATE],
                            params_dict={"start": f"{year}-01-01", "end": f"{year}-12-31"},
                            force_refresh=force_refresh)
        data[PERMNO] = data[PERMNO].astype("int32")
        data["dlyret"] = data["dlyret"].astype("float32")
        data["dlyprc"] = data["dlyprc"].astype("float32").abs()
        data["dlycap"] = data["dlycap"].astype("float32")
        years.append(data)
    return pd.concat(years, ignore_index=True)


def load_sp500_index_returns(start, end, force_refresh=False):
    """Daily returns of the SP500 index (without dividends, like ^GSPC), as a Series."""
    data = cached_query(f"sp500_index_returns_{start}_{end}", SP500_INDEX_SQL, date_columns_to_parse=["caldt"],
                        params_dict={"start": start, "end": end}, force_refresh=force_refresh)
    return data.set_index("caldt")["sprtrn"].astype(float).sort_index()


def load_sp500_history(force_refresh=False):
    return cached_query("sp500_historical_constituents", SP500_HISTORY_SQL,
                        date_columns_to_parse=[MEMBERSHIP_START_DATE, MEMBERSHIP_END_DATE],
                        force_refresh=force_refresh)


def load_sp500_daily_returns(start, end, force_refresh=False):
    """Daily returns from start to end (included), one column per permno, one row per day."""
    data = cached_query(f"sp500_daily_returns_{start}_{end}", SP500_DAILY_RETURNS_SQL,
                        date_columns_to_parse=[DATE],
                        params_dict={"start": start, "end": end},
                        force_refresh=force_refresh)
    return data.pivot(index=DATE, columns=PERMNO, values=DAILY_RETURN)


def returns_to_prices(returns):
    """
    A price index for each stock, from its daily returns: 1 before its first return, and
    missing (NaN) on the days without a return (e.g. before the stock is listed).
    >>> returns = pd.DataFrame({1: [float("nan"), 0.10, -0.50]})
    >>> returns_to_prices(returns)[1].round(2).tolist()
    [nan, 1.1, 0.55]
    """
    return (1 + returns).cumprod()
