"""
The Lazy Prices strategy with the DCF, backtested from 2014 to 2025 without look-ahead or
survivorship bias: every US common stock (CRSP, including the ones delisted later), the
annual statements of Compustat, and the risk factors of the 10-K filings on disk.

At the end of each month:
- the text signal of each company: the Jaccard and cosine similarities between the risk
  factors of its latest 10-K (filed before the end of the month, within the last year) and
  those of its comparable 10-K one year earlier, averaged;
- the valuation signal: the margin of safety of the DCF of the lectures (valuation/dcf.py),
  computed with the fiscal years whose 10-K was filed before the end of the month (the
  filing dates come from the file names on disk), the beta of the CAPM_YEARS years before,
  and the market capitalization of the month. The margin compares the equity value with the
  market capitalization of CRSP rather than share prices: Compustat's shares at the end of
  the fiscal year would be wrong after a stock split (e.g. Apple's in August 2020);
- the portfolio for the next month: long the companies in the top QUANTILE of both the
  margin of safety and the similarity, short those in the bottom QUANTILE of both, equal
  weights in each leg (+1/N and -1/N).

Banks, insurers, and other financial companies (SIC 6000 to 6999) are excluded: the DCF of
free cash flows does not apply to them. The diff measure of the lectures is left out of the
average similarity: on 80,000 pairs of filings, it would take hours.

The similarities are cached in cache/lazy_prices/similarities_10k.csv; running the script
again computes only the pairs of new filings.

Usage: python backtest_2014_2025.py [quantile]
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from midas.data import compustat, crsp
from midas.data.edgar import FILINGS_DIR
from midas.strategies.lazy_prices.signals import TOLERANCE_DAYS, list_risk_factor_files
from midas.text.similarity import cosine_similarity, jaccard_similarity
from midas.utils import DAYS_IN_YEAR, convert_interest_rate
from midas.valuation.dcf import (
    CAPM_YEARS,
    MATCH_DAYS,
    NUM_YEARS,
    REPORTING_LAG_DAYS,
    RISK_FREE_ANNUAL,
    TAX_RATE,
    US_GDP_GROWTH,
)

CACHE_DIR = Path(__file__).resolve().parents[4] / "cache" / "lazy_prices"
SIMILARITIES_PATH = CACHE_DIR / "similarities_10k.csv"

FIRST_MONTH = "2014-01"  # the first month-end with signals; trading starts the next day
LAST_MONTH = "2025-11"  # the last month-end with signals; trading ends on 2025-12-31
FIRST_DATA_YEAR = 2008  # CRSP data for the betas of 2014 (CAPM_YEARS years before)
FIRST_FISCAL_YEAR = 2007  # Compustat: the NUM_YEARS fiscal years before 2014, and more
QUANTILE = 0.25
MIN_MARGIN = -1  # as in portfolio.py: outside this range, the model clearly fails
MAX_MARGIN = 5
MIN_BETA_DAYS = 126  # at least half a year of returns to estimate a beta
SIGNAL_MONTHS = 12  # a 10-K older than this is too stale to trade on
FINANCIAL_SIC = (6000, 6999)
BENCHMARK = "^GSPC"


# 1. Text signal --------------------------------------------------------------------------

def helper_read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def find_pairs(files):
    """
    For each 10-K, the comparable 10-K one year earlier (report dates one year apart, within
    TOLERANCE_DAYS), filed before it; files are (report date, form, filing date, path).

    >>> def file(report_date, filing_date):
    ...     return (pd.Timestamp(report_date), "10-K", pd.Timestamp(filing_date), report_date)
    >>> pairs = find_pairs([file("2023-12-31", "2024-02-20"), file("2024-12-31", "2025-02-18"),
    ...                     file("2025-06-30", "2025-08-30")])
    >>> [(latest[3], previous[3]) for latest, previous in pairs]
    [('2024-12-31', '2023-12-31')]
    """
    pairs = []
    for latest in files:
        target = latest[0] - pd.DateOffset(years=1)
        best = None
        for file in files:
            distance = abs((file[0] - target).days)
            if file[2] < latest[2] and distance <= TOLERANCE_DAYS and (best is None or distance < best[0]):
                best = (distance, file)
        if best is not None:
            pairs.append((latest, best[1]))
    return pairs


def helper_similarity_row(task):
    cik, latest, previous = task
    latest_text = helper_read(latest[3])
    previous_text = helper_read(previous[3])
    return {"cik": cik, "report_date": latest[0], "filing_date": latest[2],
            "previous_report_date": previous[0], "previous_filing_date": previous[2],
            "jaccard": jaccard_similarity(latest_text, previous_text),
            "cosine": cosine_similarity(latest_text, previous_text)}


def compute_similarities(first_year, last_year):
    """The similarities of every pair of 10-K filed from first_year to last_year, cached."""
    done = set()
    if SIMILARITIES_PATH.exists():
        cached = pd.read_csv(SIMILARITIES_PATH, parse_dates=["filing_date"])
        done = set(zip(cached["cik"], cached["filing_date"]))
    tasks = []
    cik_to_files = list_risk_factor_files(forms=("10-K",))
    for cik in cik_to_files:
        for latest, previous in find_pairs(sorted(cik_to_files[cik])):
            if first_year <= latest[2].year <= last_year and (cik, latest[2]) not in done:
                tasks.append((cik, latest, previous))
    print(f"{len(done)} pairs of 10-K in the cache, {len(tasks)} new", flush=True)
    if tasks:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        with ProcessPoolExecutor() as executor:
            for i, row in enumerate(executor.map(helper_similarity_row, tasks, chunksize=20)):
                rows.append(row)
                if (i + 1) % 2000 == 0:
                    print(f"{i + 1}/{len(tasks)} pairs", flush=True)
        new = pd.DataFrame(rows)
        new.to_csv(SIMILARITIES_PATH, mode="a", header=not SIMILARITIES_PATH.exists(), index=False)
    return pd.read_csv(SIMILARITIES_PATH, parse_dates=["report_date", "filing_date", "previous_report_date",
                                                         "previous_filing_date"])


# 2. Valuation signal ---------------------------------------------------------------------

def load_10k_filing_dates_on_disk():
    """One row per 10-K on disk: CIK, report date, filing date (from the file names)."""
    rows = []
    for name in os.listdir(FILINGS_DIR / "10-K"):
        parts = os.path.splitext(name)[0].split("_")
        if len(parts) == 4 and not name.endswith(".part"):
            rows.append((int(parts[0]), parts[1], parts[2]))
    dates = pd.DataFrame(rows, columns=["cik", "report_date", "filing_date"])
    dates["report_date"] = pd.to_datetime(dates["report_date"], errors="coerce")
    dates["filing_date"] = pd.to_datetime(dates["filing_date"], errors="coerce")
    return dates.dropna()


def add_availability_dates(fundamentals, filing_dates):
    """
    The date when investors could read each fiscal year: the filing date of the 10-K whose
    report date is within MATCH_DAYS of the end of the fiscal year (the first one, not an
    amendment), otherwise REPORTING_LAG_DAYS after the end of the fiscal year (as dcf.py).

    >>> fundamentals = pd.DataFrame({"cik": [1, 1], "datadate": pd.to_datetime(["2023-12-31", "2024-12-31"])})
    >>> filing_dates = pd.DataFrame({"cik": [1, 1], "report_date": pd.to_datetime(["2024-12-31", "2024-12-31"]),
    ...                              "filing_date": pd.to_datetime(["2025-02-20", "2025-06-01"])})
    >>> add_availability_dates(fundamentals, filing_dates)["available_date"].dt.date.astype(str).tolist()
    ['2024-03-30', '2025-02-20']
    """
    merged = fundamentals.reset_index().merge(filing_dates, on="cik", how="left")
    close = (merged["report_date"] - merged["datadate"]).abs() <= pd.Timedelta(days=MATCH_DAYS)
    first_filing = merged[close].groupby("index")["filing_date"].min()
    fundamentals = fundamentals.copy()
    fundamentals["available_date"] = first_filing.reindex(fundamentals.index)
    fallback = fundamentals["datadate"] + pd.Timedelta(days=REPORTING_LAG_DAYS)
    fundamentals["available_date"] = fundamentals["available_date"].fillna(fallback)
    return fundamentals


def prepare_fundamentals():
    """
    The inputs of the DCF for each company and fiscal year, from its last NUM_YEARS fiscal
    years (lecture 7): the last revenue, the average growth of revenue, the average ratio of
    free cash flow to revenue, debt, cash, and the cost of debt.
    """
    data = compustat.load_fundamentals(FIRST_FISCAL_YEAR, 2025)
    companies = compustat.load_companies()
    companies = companies[~companies["sic"].between(*FINANCIAL_SIC)]
    data = data.merge(companies[["gvkey", "cik"]], on="gvkey", how="inner")
    data = data[data["revt"] > 0].sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")

    items = data[["ebit", "dpc", "txt", "recch", "invch", "apalch", "txach", "aoloch", "capx"]].fillna(0)
    change_in_working_capital = items[["recch", "invch", "apalch", "txach", "aoloch"]].sum(axis=1)
    free_cash_flow = items["ebit"] + items["dpc"] - items["txt"] + change_in_working_capital - items["capx"]
    data["fcf_ratio"] = free_cash_flow / data["revt"]
    data["growth"] = data.groupby("gvkey")["revt"].pct_change()

    groups = data.groupby("gvkey")
    data["average_fcf_ratio"] = groups["fcf_ratio"].transform(lambda x: x.rolling(NUM_YEARS, min_periods=2).mean())
    data["average_growth"] = groups["growth"].transform(lambda x: x.rolling(NUM_YEARS - 1, min_periods=1).mean())
    data["debt"] = data[["dltt", "dlc"]].fillna(0).sum(axis=1)
    data["cash"] = data["che"].fillna(0)
    interest = data["xint"].abs().fillna(0)
    data["cost_of_debt"] = np.where(data["debt"] > 0, interest / data["debt"].where(data["debt"] > 0), 0)
    data = data[data["average_fcf_ratio"].notna()]

    data = add_availability_dates(data, load_10k_filing_dates_on_disk())
    return data[["gvkey", "cik", "fyear", "datadate", "available_date", "revt", "average_growth",
                 "average_fcf_ratio", "debt", "cash", "cost_of_debt"]]


def compute_equity_values(inputs, wacc):
    """
    The DCF equity value of the lectures (lectures 7 to 10), for arrays of inputs. With a free
    cash flow of 10 every year and a WACC of 14%: 34.33 for the 5 years, and a terminal value
    of 10 * 1.04 / (0.14 - 0.04) = 104, worth 54.01 today.

    >>> inputs = pd.DataFrame({"revt": [100.0], "average_growth": [0.0], "average_fcf_ratio": [0.1],
    ...                        "debt": [0.0], "cash": [0.0]})
    >>> round(float(compute_equity_values(inputs, np.array([0.14]))[0]), 2)
    88.35
    """
    years = np.arange(1, NUM_YEARS + 1)
    revenue = inputs["revt"].to_numpy()[:, None] * (1 + inputs["average_growth"].to_numpy()[:, None]) ** years
    fcf = revenue * inputs["average_fcf_ratio"].to_numpy()[:, None]
    discount = (1 + wacc[:, None]) ** years
    terminal_value = fcf[:, -1] * (1 + US_GDP_GROWTH) / (wacc - US_GDP_GROWTH)
    enterprise_value = (fcf / discount).sum(axis=1) + terminal_value / discount[:, -1]
    return enterprise_value - (inputs["debt"].to_numpy() - inputs["cash"].to_numpy())


def compute_betas(returns, market_returns, month_ends):
    """
    For each month end, the CAPM beta of each stock over the CAPM_YEARS years before, and the
    annualized average excess return of the market (dcf.compute_cost_of_equity, for every
    stock at once).
    """
    risk_free_daily = convert_interest_rate(RISK_FREE_ANNUAL, DAYS_IN_YEAR, 1)
    excess = returns - risk_free_daily
    market_excess = market_returns.reindex(returns.index) - risk_free_daily
    betas = {}
    premiums = {}
    for month_end in month_ends:
        window = (excess.index > month_end - pd.DateOffset(years=CAPM_YEARS)) & (excess.index <= month_end)
        stocks = excess.loc[window].to_numpy(dtype=float)
        market = market_excess.loc[window].to_numpy(dtype=float)[:, None]
        both = ~np.isnan(stocks) & ~np.isnan(market)
        count = both.sum(axis=0)
        market_both = np.where(both, market, np.nan)
        stock_mean = np.nanmean(np.where(both, stocks, np.nan), axis=0)
        market_mean = np.nanmean(market_both, axis=0)
        covariance = np.nansum((stocks - stock_mean) * (market_both - market_mean), axis=0)
        variance = np.nansum((market_both - market_mean) ** 2, axis=0)
        beta = np.where(count >= MIN_BETA_DAYS, covariance / variance, np.nan)
        betas[month_end] = pd.Series(beta, index=returns.columns)
        premiums[month_end] = convert_interest_rate(float(np.nanmean(market)), 1, DAYS_IN_YEAR)
    return pd.DataFrame(betas).T, pd.Series(premiums)


def compute_margins(fundamentals, links, market_caps, betas, premiums):
    """
    One row per company and month end: the DCF equity value, the market capitalization (both
    in $ millions), and the margin of safety.
    """
    rows = []
    for month_end in betas.index:
        known = fundamentals[fundamentals["available_date"] < month_end]
        latest = known.sort_values("datadate").drop_duplicates("gvkey", keep="last")
        latest = latest[latest["datadate"] > month_end - pd.DateOffset(months=18)]  # not stale
        valid = links[(links["linkdt"] <= month_end) & (links["linkenddt"].isna() | (links["linkenddt"] >= month_end))]
        latest = latest.merge(valid[["gvkey", "permno"]].drop_duplicates("gvkey"), on="gvkey")
        latest["market_cap"] = market_caps.loc[month_end].reindex(latest["permno"]).to_numpy() / 1000
        latest["beta"] = betas.loc[month_end].reindex(latest["permno"]).to_numpy()
        latest = latest[(latest["market_cap"] > 0) & latest["beta"].notna()]
        cost_of_equity = RISK_FREE_ANNUAL + latest["beta"] * premiums[month_end]
        weight_of_debt = latest["debt"] / (latest["debt"] + latest["market_cap"])
        wacc = (1 - weight_of_debt) * cost_of_equity + weight_of_debt * latest["cost_of_debt"] * (1 - TAX_RATE)
        latest["equity_value"] = compute_equity_values(latest, wacc.to_numpy())
        latest["month_end"] = month_end
        rows.append(latest[["month_end", "gvkey", "cik", "permno", "fyear", "equity_value", "market_cap", "beta"]])
    margins = pd.concat(rows, ignore_index=True)
    margins["margin_of_safety"] = (margins["equity_value"] - margins["market_cap"]) / margins["market_cap"]
    return margins[margins["margin_of_safety"].between(MIN_MARGIN, MAX_MARGIN)]


# 3. Portfolio ------------------------------------------------------------------------------

def add_text_signal(margins, similarities):
    """Adds the average similarity of each company's latest 10-K, filed in the SIGNAL_MONTHS before the month end."""
    similarities = similarities.copy()
    similarities["average_similarity"] = (similarities["jaccard"] + similarities["cosine"]) / 2
    rows = []
    for month_end, companies in margins.groupby("month_end"):
        known = similarities[(similarities["filing_date"] < month_end)
                             & (similarities["filing_date"] >= month_end - pd.DateOffset(months=SIGNAL_MONTHS))]
        latest = known.sort_values("filing_date").drop_duplicates("cik", keep="last")
        rows.append(companies.merge(latest[["cik", "filing_date", "average_similarity"]], on="cik"))
    return pd.concat(rows, ignore_index=True)


def select_legs(companies, quantile):
    """
    The companies in the top quantile of both signals (long) and in the bottom quantile of both (short).

    >>> companies = pd.DataFrame({"margin_of_safety": [-0.5, -0.2, 0.1, 0.4, 0.9],
    ...                           "average_similarity": [0.3, 0.5, 0.7, 0.9, 0.95]})
    >>> longs, shorts = select_legs(companies, 0.2)
    >>> longs.index.tolist(), shorts.index.tolist()
    ([4], [0])
    """
    high_margin = companies["margin_of_safety"] >= companies["margin_of_safety"].quantile(1 - quantile)
    high_similarity = companies["average_similarity"] >= companies["average_similarity"].quantile(1 - quantile)
    low_margin = companies["margin_of_safety"] <= companies["margin_of_safety"].quantile(quantile)
    low_similarity = companies["average_similarity"] <= companies["average_similarity"].quantile(quantile)
    return companies[high_margin & high_similarity], companies[low_margin & low_similarity]


def find_legs(companies, num_companies):
    """
    The quantile method of lecture 20: the smallest quantile (in steps of 1%) with at least
    num_companies companies in each leg, searched separately for each leg.

    >>> companies = pd.DataFrame({"margin_of_safety": [-0.5, -0.2, 0.1, 0.4, 0.9],
    ...                           "average_similarity": [0.3, 0.5, 0.7, 0.9, 0.95]})
    >>> longs, shorts = find_legs(companies, 2)
    >>> longs.index.tolist(), shorts.index.tolist()
    ([3, 4], [0, 1])
    """
    legs = []
    for leg in range(2):  # 0: long, 1: short
        quantile = 0.01
        selected = select_legs(companies, quantile)[leg]
        while len(selected) < num_companies and quantile < 0.5:
            quantile += 0.01
            selected = select_legs(companies, quantile)[leg]
        legs.append(selected)
    return legs[0], legs[1]


def build_weights(signals, trading_days, quantile):
    """
    Daily weights: the legs chosen at each month end, held from the next trading day to the
    next month end. A quantile of 1 or more is a number of companies in each leg (find_legs).
    """
    weights = pd.DataFrame(0.0, index=trading_days, columns=sorted(signals["permno"].unique()))
    legs = []
    for month_end, companies in signals.groupby("month_end"):
        if quantile >= 1:
            longs, shorts = find_legs(companies, int(quantile))
        else:
            longs, shorts = select_legs(companies, quantile)
        held = (trading_days > month_end) & (trading_days <= month_end + pd.offsets.MonthEnd(1))
        if len(longs):
            weights.loc[held, longs["permno"].unique()] = 1 / longs["permno"].nunique()
        if len(shorts):
            weights.loc[held, shorts["permno"].unique()] = -1 / shorts["permno"].nunique()
        legs.append({"month_end": month_end, "companies": len(companies), "longs": len(longs), "shorts": len(shorts)})
    return weights, pd.DataFrame(legs)


class PrecomputedWeights:
    def set_weights(self, weights):
        self.weights = weights

    def generate_positions(self, prices):
        return self.weights.reindex(index=prices.index, columns=prices.columns).fillna(0)


def build_signals():
    """The two signals of every company at every month end, from the cached data."""
    daily = crsp.load_common_stocks_daily(FIRST_DATA_YEAR, 2025)
    month_ends = pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M").to_timestamp("M")
    trading_days = pd.DatetimeIndex(sorted(daily[crsp.DATE].unique()))
    # The last trading day of each month, labelled with the calendar month end
    last_days = pd.Series(trading_days, index=trading_days).groupby(trading_days.to_period("M")).max()
    last_days.index = last_days.index.to_timestamp("M")

    print("Market capitalizations and betas...", flush=True)
    market_caps = daily.pivot(index=crsp.DATE, columns=crsp.PERMNO, values="dlycap")
    market_caps = market_caps.reindex(last_days.loc[month_ends].to_numpy())
    market_caps.index = month_ends
    returns = daily.pivot(index=crsp.DATE, columns=crsp.PERMNO, values="dlyret")
    market = crsp.load_sp500_index_returns("2008-01-01", "2025-12-31")
    betas, premiums = compute_betas(returns, market, month_ends)
    del daily

    print("DCF...", flush=True)
    margins = compute_margins(prepare_fundamentals(), compustat.load_links(), market_caps, betas, premiums)
    print("Similarities...", flush=True)
    similarities = compute_similarities(int(FIRST_MONTH[:4]) - 1, 2025)
    return add_text_signal(margins, similarities), returns


def backtest(quantile=QUANTILE):
    from midas.backtester import Backtester

    signals, returns = build_signals()
    trading = returns.loc[returns.index > signals["month_end"].min()]
    weights, legs = build_weights(signals, trading.index, quantile)
    strategy = PrecomputedWeights()
    strategy.set_weights(weights)
    if quantile >= 1:
        rule = f"{int(quantile)} companies in each leg, with the quantile method of lecture 20"
    else:
        rule = f"long the top {quantile:.0%} of both signals, short the bottom {quantile:.0%}"
    print(f"\nLong the top / short the bottom: {rule}, from {trading.index[0].date()} to {trading.index[-1].date()}:")
    print(f"Companies per month: {legs['companies'].mean():.0f} on average; longs per month: "
          f"{legs['longs'].mean():.1f} (none in {(legs['longs'] == 0).sum()} months); shorts per month: "
          f"{legs['shorts'].mean():.1f} (none in {(legs['shorts'] == 0).sum()} months)")
    return Backtester(strategy, returns=trading[weights.columns], benchmark=BENCHMARK), legs


if "__main__" == __name__:
    backtest(float(sys.argv[1]) if len(sys.argv) > 1 else QUANTILE)
