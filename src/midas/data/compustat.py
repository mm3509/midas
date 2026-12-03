"""
Compustat (through WRDS): the annual statements of every company (gvkey), its SEC CIK and
industry, and the CRSP-Compustat link table, for the point-in-time valuation of
strategies/lazy_prices/backtest_2014_2025.py.

From ~/code/backtester/compustat.py and ~/code/sloth/wrds.py. Values are in $ millions,
shares (csho) in millions. Each query is cached in cache/wrds/<name>.parquet.
"""

from midas.data.wrds import cached_query

GVKEY = "gvkey"
DATADATE = "datadate"  # the end of the fiscal year
CIK = "cik"

# The items of the DCF of the lectures (dcf.py), with their Compustat names:
# revenue, EBIT, taxes, interest, depreciation and amortization, the changes in working
# capital (signed by their effect on cash), capital expenditure (positive), debt, cash, shares.
DCF_ITEMS = ["revt", "ebit", "txt", "xint", "dpc", "recch", "invch", "apalch", "txach", "aoloch",
             "capx", "dltt", "dlc", "che", "csho"]

# The four filters keep one standard, consolidated record per company and fiscal year.
FUNDAMENTALS_SQL = f"""
    SELECT {GVKEY}, {DATADATE}, fyear, {", ".join(DCF_ITEMS)}
    FROM comp.funda
    WHERE fyear BETWEEN :first_year AND :last_year
      AND indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'
"""

COMPANIES_SQL = f"""
    SELECT {GVKEY}, {CIK}, conm, sic
    FROM comp.company
    WHERE {CIK} IS NOT NULL
"""

# LC: link verified by CRSP; LU: unverified, matched on CUSIP; LS: valid for this permno
# only (https://www.kaichen.work/?p=138). linkprim P or C: the primary security of the
# company. A link with no end date (NULL) is still active.
LINKS_SQL = f"""
    SELECT {GVKEY}, lpermno AS permno, linkdt, linkenddt
    FROM crsp.ccmxpf_lnkhist
    WHERE linktype IN ('LC', 'LU', 'LS') AND linkprim IN ('P', 'C') AND lpermno IS NOT NULL
"""


def load_fundamentals(first_year, last_year, force_refresh=False):
    data = cached_query(f"compustat_dcf_items_{first_year}_{last_year}", FUNDAMENTALS_SQL,
                        date_columns_to_parse=[DATADATE],
                        params_dict={"first_year": first_year, "last_year": last_year},
                        force_refresh=force_refresh)
    # Items missing for all rows come back as None: convert them to numbers
    data[DCF_ITEMS] = data[DCF_ITEMS].astype(float)
    return data


def load_companies(force_refresh=False):
    """The CIK (as a number) and the SIC industry code of every company."""
    data = cached_query("compustat_companies_cik_sic", COMPANIES_SQL, date_columns_to_parse=[],
                        force_refresh=force_refresh)
    data[CIK] = data[CIK].astype(int)
    data["sic"] = data["sic"].astype(float)
    return data


def load_links(force_refresh=False):
    data = cached_query("compustat_crsp_links_primary", LINKS_SQL, date_columns_to_parse=["linkdt", "linkenddt"],
                        force_refresh=force_refresh)
    data["permno"] = data["permno"].astype(int)
    return data
