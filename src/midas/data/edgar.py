"""
SEC EDGAR: the tickers and CIKs of all companies, and the download of their 10-K and
10-Q filings.

company_tickers.csv is the SEC's list of every ticker with its CIK, company name, and
exchange, from https://www.sec.gov/files/company_tickers_exchange.json. It has only
current tickers: a delisted company is not in it, and a reused ticker (e.g. FB, now an
ETF) points to its current owner. It also has preferred shares, warrants, and funds:
yahoo.py keeps only the equities.

The download functions save 10-K and 10-Q filings to
<FILINGS_DIR>/<form>/<cik>_<report date>_<filing date>_<form>.htm: the report date is the end
of the fiscal year or quarter, and the filing date is when investors could read it. FILINGS_DIR is cache/filings, or the
folder in the variable MIDAS_FILINGS_DIR of the .env file (e.g. on an external drive:
the filings of all public companies take tens of gigabytes).

Usage:
    python edgar.py tickers                # download company_tickers.csv
    python edgar.py sp500                  # the latest 2 10-K and 10-Q of the S&P 500
    python edgar.py all [start_date]       # all 10-K and 10-Q filed since start_date (default:
                                           # 2 years ago) by the companies of yahoo.equity_tickers.csv
    python edgar.py backwards [quarter]    # all 10-K and 10-Q of every filer, quarter by quarter
                                           # backwards, from the quarter before the oldest
                                           # filing on disk (or from quarter, e.g. 2024Q3)
"""

import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

THIS_DIR = Path(__file__).resolve().parent
TICKERS_PATH = THIS_DIR / "company_tickers.csv"
REPO_DIR = Path(__file__).resolve().parents[3]
CACHE_DIR = REPO_DIR / "cache"
load_dotenv(REPO_DIR / ".env")
FILINGS_DIR = Path(os.getenv("MIDAS_FILINGS_DIR", CACHE_DIR / "filings"))
SP500_CIKS_PATH = THIS_DIR / "sp500_ciks.csv"

# The SEC requires a User-Agent with a name and an email, and at most 10 requests per second.
HEADERS = {"User-Agent": "Miguel Morin mm3509@columbia.edu"}
SECONDS_BETWEEN_REQUESTS = 0.15
# Never wait more than SECONDS_PER_READ for the server to send data, nor more than
# MAX_SECONDS_PER_DOWNLOAD for a whole file (a slow server can send a few bytes at
# a time); then retry, waiting longer each time, up to MAX_ATTEMPTS times.
SECONDS_PER_READ = 30
MAX_SECONDS_PER_DOWNLOAD = 120
MAX_ATTEMPTS = 4

# Filings: the latest 2 10-K and 10-Q of each company, in cache/filings/<form>/
FORMS = ["10-K", "10-Q"]
NUM_FILINGS = 2
SEED = 0
MIN_FREE_GB = 3  # stop before the disk is full
# EDGAR's full index lists every filing of each quarter since 1993, including the filings of
# companies that were later delisted
FIRST_QUARTER = pd.Period("1993Q1", freq="Q")
SUBMISSIONS_DIR = FILINGS_DIR / "submissions"  # the list of 10-K and 10-Q of each CIK


def helper_download(url):
    start = time.time()
    chunks = []
    with requests.get(url, headers=HEADERS, timeout=SECONDS_PER_READ, stream=True) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1 << 20):
            chunks.append(chunk)
            if time.time() - start > MAX_SECONDS_PER_DOWNLOAD:
                raise TimeoutError(f"took more than {MAX_SECONDS_PER_DOWNLOAD} seconds")
    return b"".join(chunks)


def helper_get(url):
    """Returns the content of url as bytes, retrying after errors and timeouts."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        time.sleep(SECONDS_BETWEEN_REQUESTS)
        try:
            return helper_download(url)
        except (requests.RequestException, TimeoutError) as error:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 10 * attempt
            print(f"{time.strftime('%H:%M:%S')} Retrying in {wait} seconds after: {error}")
            time.sleep(wait)


def helper_get_json(url):
    return json.loads(helper_get(url))


def helper_table_to_filings(table):
    filings = []
    for i in range(len(table["form"])):
        filings.append({
            "form": table["form"][i],
            "filing_date": table["filingDate"][i],
            "report_date": table["reportDate"][i],
            "accession_number": table["accessionNumber"][i],
            "primary_document": table["primaryDocument"][i],
        })
    return filings


def list_filings(cik, include_older=True):
    """
    Returns a list of dictionaries, one per filing (most recent first), with the
    form, the dates, the accession number, and the main document.
    """
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    submissions = helper_get_json(url)

    # The most recent filings are in "recent"; older ones are in extra files.
    filings = helper_table_to_filings(submissions["filings"]["recent"])
    if include_older:
        for extra_file in submissions["filings"]["files"]:
            extra_url = f"https://data.sec.gov/submissions/{extra_file['name']}"
            filings += helper_table_to_filings(helper_get_json(extra_url))
    return filings


def helper_save_filing(cik, filing):
    """Saves one filing, unless it is already on disk, and returns its path."""
    form = filing["form"]
    output_dir = FILINGS_DIR / form
    output_dir.mkdir(parents=True, exist_ok=True)

    extension = Path(filing["primary_document"]).suffix
    path = output_dir / f"{cik}_{filing['report_date']}_{filing['filing_date']}_{form}{extension}"
    if path.exists():
        return path

    accession = filing["accession_number"].replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filing['primary_document']}"
    # Download first and write to disk only once complete, so that an interrupted
    # download never leaves a partial file that a restart would skip.
    content = helper_get(url)
    partial_path = path.with_name(path.name + ".part")
    with open(partial_path, "wb") as f:
        f.write(content)
    partial_path.replace(path)
    print(f"{time.strftime('%H:%M:%S')} Saved {path} (filed {filing['filing_date']})")
    return path


def download_10k(cik, first_year, last_year):
    """
    Saves each 10-K whose fiscal year (the year of the report date) is between
    first_year and last_year, and returns the list of saved paths.
    """
    paths = []
    for filing in list_filings(cik):
        if filing["form"] != "10-K" or not filing["report_date"]:
            continue
        fiscal_year = int(filing["report_date"][:4])
        if first_year <= fiscal_year <= last_year:
            paths.append(helper_save_filing(cik, filing))
    return paths


def download_latest(cik, forms, num_filings):
    """
    Saves the latest num_filings filings of each form in forms (e.g. ["10-K", "10-Q"]),
    and returns the list of saved paths. Amendments (e.g. 10-K/A) are not included.
    """
    # Recent filings are enough for most companies; companies that file many other
    # forms (e.g. banks) also need the older files.
    for include_older in (False, True):
        filings = list_filings(cik, include_older)
        latest = {}
        for form in forms:
            latest[form] = [f for f in filings if f["form"] == form and f["report_date"]][:num_filings]
        if all(len(latest[form]) == num_filings for form in forms):
            break

    paths = []
    for form in forms:
        for filing in latest[form]:
            paths.append(helper_save_filing(cik, filing))
    return paths


def download_company_tickers():
    """Downloads the SEC's list of tickers and saves it to company_tickers.csv."""
    exchange_list = helper_get_json("https://www.sec.gov/files/company_tickers_exchange.json")
    tickers = pd.DataFrame(exchange_list["data"], columns=exchange_list["fields"])
    tickers = tickers.rename(columns={"name": "company"})
    tickers[["ticker", "cik", "company", "exchange"]].to_csv(TICKERS_PATH, index=False)
    print(f"Saved {len(tickers)} tickers to {TICKERS_PATH}")


def load_company_tickers():
    """
    >>> companies = load_company_tickers()
    >>> list(companies.columns)[:4]
    ['ticker', 'cik', 'company', 'exchange']
    """
    # keep_default_na=False: otherwise pandas reads the ticker "NA" as a missing value
    return pd.read_csv(TICKERS_PATH, dtype={"ticker": str}, keep_default_na=False)


def ticker_to_cik(ticker):
    """
    Returns the CIK of the company with this ticker, or None if the ticker is not listed.

    >>> ticker_to_cik("OXY")
    797468
    >>> ticker_to_cik("GOOG") == ticker_to_cik("GOOGL")
    True
    >>> ticker_to_cik("NOT A TICKER") is None
    True
    """
    companies = load_company_tickers()
    matches = companies.loc[companies["ticker"] == ticker, "cik"]
    if len(matches) == 0:
        return None
    return int(matches.iloc[0])


def helper_is_done(cik, forms, num_filings):
    """True if the company already has num_filings files of each form on disk."""
    for form in forms:
        folder = FILINGS_DIR / form
        if not folder.is_dir():
            return False
        names = [name for name in os.listdir(folder) if name.startswith(f"{cik}_") and not name.endswith(".part")]
        if len(names) < num_filings:
            return False
    return True


def helper_remove_partial_files(forms):
    """A script stopped while writing can leave a .part file."""
    for form in forms:
        folder = FILINGS_DIR / form
        if folder.is_dir():
            for name in os.listdir(folder):
                if name.endswith(".part"):
                    os.remove(folder / name)


def download_all_latest(ciks, forms=FORMS, num_filings=NUM_FILINGS):
    """
    Saves the latest num_filings filings of each form for every CIK, in a random order.
    Files already on disk are skipped, so this can be stopped (Ctrl-C) and restarted.
    Returns the CIKs that failed after all retries.
    """
    helper_remove_partial_files(forms)
    ciks = list(ciks)
    random.seed(SEED)
    random.shuffle(ciks)
    failed = []
    for i in range(len(ciks)):
        free_gb = shutil.disk_usage(FILINGS_DIR).free / 1e9
        if free_gb < MIN_FREE_GB:
            print(f"Stopping: only {free_gb:.1f} GB free on disk")
            break
        if helper_is_done(ciks[i], forms, num_filings):
            continue
        print(f"{time.strftime('%H:%M:%S')} Company {i + 1}/{len(ciks)}: CIK {ciks[i]}", flush=True)
        try:
            download_latest(int(ciks[i]), forms, num_filings)
        except Exception as error:
            # After all retries, move on to the next company.
            print(f"Failed for CIK {ciks[i]}: {error}")
            failed.append(ciks[i])
    return failed


def download_since(cik, forms, start_date):
    """
    Saves every filing of each form in forms filed on or after start_date (e.g. "2024-11-20"),
    and returns the list of saved paths. Amendments (e.g. 10-K/A) are not included.
    """
    # The recent filings cover at least a year; older filings are in extra files.
    filings = list_filings(cik, include_older=False)
    if filings and filings[-1]["filing_date"] > start_date:
        filings = list_filings(cik, include_older=True)
    paths = []
    for filing in filings:
        if filing["form"] in forms and filing["report_date"] and filing["filing_date"] >= start_date:
            paths.append(helper_save_filing(cik, filing))
    return paths


def download_all_since(ciks, start_date, forms=FORMS):
    """
    Saves every filing of each form filed since start_date, for every CIK. Files already on
    disk are skipped, so this can be stopped (Ctrl-C) and restarted; a restart only lists
    the filings of the companies again (one request each). Returns the CIKs that failed.
    """
    helper_remove_partial_files(forms)
    ciks = list(ciks)
    failed = []
    for i in range(len(ciks)):
        free_gb = shutil.disk_usage(FILINGS_DIR).free / 1e9
        if free_gb < MIN_FREE_GB:
            print(f"Stopping: only {free_gb:.1f} GB free on disk")
            break
        print(f"{time.strftime('%H:%M:%S')} Company {i + 1}/{len(ciks)}: CIK {ciks[i]}", flush=True)
        try:
            download_since(int(ciks[i]), forms, start_date)
        except Exception as error:
            # After all retries, move on to the next company.
            print(f"Failed for CIK {ciks[i]}: {error}")
            failed.append(ciks[i])
    return failed


def helper_parse_form_index(text, forms):
    """
    The (CIK, filing date) of the filings of forms in a form.idx file of EDGAR's full index.
    >>> text = ("Form Type   Company Name   CIK   Date Filed  File Name\\n"
    ...         "-----------------------------------------------------\\n"
    ...         "10-K             ACME CORP     22872       1995-01-13  edgar/data/22872/x.txt\\n"
    ...         "10-K/A           ACME CORP     22872       1995-02-13  edgar/data/22872/y.txt\\n"
    ...         "10-Q             BETA  INC     105634      1995-03-17  edgar/data/105634/z.txt\\n")
    >>> helper_parse_form_index(text, ["10-K", "10-Q"])
    [(22872, '1995-01-13'), (105634, '1995-03-17')]
    """
    filings = []
    for line in text.splitlines():
        parts = re.split(r"\s{2,}", line.strip())
        # Columns: form, company name, CIK, date filed, file name (the name can have spaces)
        if len(parts) >= 5 and parts[0] in forms and parts[-3].isdigit():
            filings.append((int(parts[-3]), parts[-2]))
    return filings


def list_quarter_filers(quarter, forms):
    """The CIKs that filed one of forms in quarter (a pd.Period, e.g. 1995Q1)."""
    url = f"https://www.sec.gov/Archives/edgar/full-index/{quarter.year}/QTR{quarter.quarter}/form.idx"
    text = helper_get(url).decode("latin-1")
    return sorted(set(cik for cik, _ in helper_parse_form_index(text, forms)))


def list_filings_cached(cik, forms):
    """
    list_filings, keeping only forms, saved in SUBMISSIONS_DIR: going backwards, each company
    is listed once, not once per quarter.
    """
    path = SUBMISSIONS_DIR / f"{cik}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    filings = []
    for filing in list_filings(cik, include_older=True):
        if filing["form"] in forms:
            filings.append(filing)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(filings, f)
    return filings


def helper_oldest_filing_date(forms):
    """The oldest filing date of the files on disk, from their names, or None."""
    oldest = None
    for form in forms:
        folder = FILINGS_DIR / form
        if not folder.is_dir():
            continue
        for name in os.listdir(folder):
            parts = name.split("_")
            if len(parts) >= 4 and not name.endswith(".part"):
                if oldest is None or parts[2] < oldest:
                    oldest = parts[2]
    return oldest


def helper_check_drive():
    """Refuses to write to /media or /mnt if the drive is not mounted (it would fill the system disk)."""
    path = FILINGS_DIR.resolve()
    if path.parts[1] in ("media", "mnt"):
        mount = path
        while not os.path.ismount(mount):
            mount = mount.parent
        if mount == Path("/"):
            raise RuntimeError(f"{FILINGS_DIR} is not on a mounted drive: mount it first")


def download_all_backwards(start_quarter, forms=FORMS):
    """
    Saves every filing of forms, quarter by quarter from start_quarter back to FIRST_QUARTER,
    for every company that filed in that quarter (from EDGAR's full index, so including
    companies delisted since). Files already on disk are skipped, so this can be stopped
    (Ctrl-C) and restarted. Returns the CIKs that failed.
    """
    helper_remove_partial_files(forms)
    failed = []
    quarter = start_quarter
    while quarter >= FIRST_QUARTER:
        first_day = str(quarter.start_time.date())
        last_day = str(quarter.end_time.date())
        ciks = list_quarter_filers(quarter, forms)
        print(f"{time.strftime('%H:%M:%S')} {quarter}: {len(ciks)} companies", flush=True)
        for i in range(len(ciks)):
            free_gb = shutil.disk_usage(FILINGS_DIR).free / 1e9
            if free_gb < MIN_FREE_GB:
                print(f"Stopping: only {free_gb:.1f} GB free on disk")
                return failed
            try:
                for filing in list_filings_cached(ciks[i], forms):
                    in_quarter = first_day <= filing["filing_date"] <= last_day
                    if in_quarter and filing["report_date"]:
                        helper_save_filing(ciks[i], filing)
            except Exception as error:
                # After all retries, move on to the next company.
                print(f"Failed for CIK {ciks[i]} in {quarter}: {error}")
                failed.append(ciks[i])
        quarter -= 1
    return failed


def load_10k_filing_dates(cik):
    """
    Returns the list of (report date, filing date) of the 10-K filings of cik, from the
    SEC's list of its filings; the first filing for each report date (not the amendments).
    Saved to cache/sec_10k_filing_dates/<cik>.json: delete the folder to see new filings.
    """
    path = CACHE_DIR / "sec_10k_filing_dates" / f"{cik}.json"
    if path.exists():
        with open(path) as f:
            pairs = json.load(f)
    else:
        filings = list_filings(cik, include_older=False)
        # Banks and other large filers can have years of filings in the older files.
        five_years_ago = (pd.Timestamp.today() - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
        if filings and filings[-1]["filing_date"] > five_years_ago:
            filings = list_filings(cik, include_older=True)
        first_filing = {}
        for filing in filings:  # from the most recent filing: the last one seen is the first filed
            if filing["form"] == "10-K" and filing["report_date"]:
                first_filing[filing["report_date"]] = filing["filing_date"]
        pairs = sorted(first_filing.items())
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(pairs, f)
    return [(pd.Timestamp(report_date), pd.Timestamp(filing_date)) for report_date, filing_date in pairs]


def load_sp500_ciks():
    """
    The CIKs of the S&P 500 companies, from Wikipedia on 2026-11-15 (sp500_ciks.csv).
    GOOG and GOOGL, FOX and FOXA, NWS and NWSA share a CIK: one company each.
    """
    companies = pd.read_csv(SP500_CIKS_PATH)
    return sorted(companies["CIK"].unique().tolist())


if "__main__" == __name__:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "backwards":
        helper_check_drive()
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        from midas.data.yahoo import load_equity_tickers

        two_years_ago = (pd.Timestamp.today() - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        start_date = sys.argv[2] if len(sys.argv) > 2 else two_years_ago
        print(f"Done. Failed CIKs: {download_all_since(load_equity_tickers()['cik'], start_date)}")
    elif len(sys.argv) > 1 and sys.argv[1] == "sp500":
        print(f"Done. Failed CIKs: {download_all_latest(load_sp500_ciks())}")
    elif len(sys.argv) > 1 and sys.argv[1] == "backwards":
        helper_check_drive()
        if len(sys.argv) > 2:
            start_quarter = pd.Period(sys.argv[2], freq="Q")
        else:
            oldest = helper_oldest_filing_date(FORMS)
            if oldest is None:
                start_quarter = pd.Period(pd.Timestamp.today(), freq="Q")
            else:
                start_quarter = pd.Period(oldest, freq="Q") - 1
        print(f"Downloading backwards from {start_quarter} to {FIRST_QUARTER} into {FILINGS_DIR}")
        print(f"Done. Failed CIKs: {download_all_backwards(start_quarter)}")
    elif len(sys.argv) > 1 and sys.argv[1] == "tickers":
        download_company_tickers()
