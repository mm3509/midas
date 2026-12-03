"""
Extracts "Item 1A. Risk Factors" from 10-K and 10-Q filings, and saves the section of each
filing to <RISK_FACTORS_DIR>/<form>/<cik>_<report date>_<filing date>_<form>.txt (an empty
file if no section was found).

RISK_FACTORS_DIR is cache/risk-factors, or the folder in the variable
MIDAS_RISK_FACTORS_DIR of the .env file (e.g. on the same external drive as the filings).

The rules of the extraction have versions, each in its own file (risk_factors_v1.py,
risk_factors_v2.py, ...), with two functions: read_text(path) and extract(text, form). The
file <RISK_FACTORS_DIR>/status.csv records, for each filing, the last version that tried it
and the number of words of its section (0 if not found). A filing whose section was found
is never extracted again:
- this script (the main version) extracts the filings not tried yet, e.g. new downloads,
  with the latest version of the rules (LATEST_VERSION);
- each risk_factors_vN.py retries, with its rules, the filings that earlier versions did
  not solve.

Usage (on all the processor's cores):
    python risk_factors.py                  # every new filing
    python risk_factors.py 10-K 2013 2025   # only the new 10-K filed from 2013 to 2025
"""

import importlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from midas.data.edgar import CACHE_DIR, FILINGS_DIR, FORMS

RISK_FACTORS_DIR = Path(os.getenv("MIDAS_RISK_FACTORS_DIR", CACHE_DIR / "risk-factors"))
STATUS_PATH = RISK_FACTORS_DIR / "status.csv"
LATEST_VERSION = "midas.text.risk_factors_v2"


def helper_form(name):
    """
    >>> helper_form("797468_2025-12-31_2026-02-18_10-K.htm")
    '10-K'
    """
    return os.path.splitext(name)[0].split("_")[-1]


def helper_risk_factors_path(name):
    """
    >>> helper_risk_factors_path("797468_2025-12-31_2026-02-18_10-K.htm").relative_to(RISK_FACTORS_DIR).as_posix()
    '10-K/797468_2025-12-31_2026-02-18_10-K.txt'
    """
    return RISK_FACTORS_DIR / helper_form(name) / (os.path.splitext(name)[0] + ".txt")


def helper_filing_paths(forms=FORMS):
    """A dictionary {name without extension: path} of the filings on disk."""
    paths = {}
    for form in forms:
        for name in os.listdir(FILINGS_DIR / form):
            if not name.endswith(".part"):
                paths[os.path.splitext(name)[0]] = FILINGS_DIR / form / name
    return paths


def load_status():
    """
    A dictionary {name: (version, number of words)} of the filings already tried. The first
    time, it is built from the sections on disk, extracted by version 1.
    """
    if not STATUS_PATH.exists():
        rows = []
        for form in FORMS:
            folder = RISK_FACTORS_DIR / form
            if folder.is_dir():
                for entry in os.scandir(folder):
                    with open(entry.path, encoding="utf-8") as f:
                        rows.append({"name": entry.name[:-4], "version": 1, "words": len(f.read().split())})
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["name", "version", "words"]).to_csv(STATUS_PATH, index=False)
    status = pd.read_csv(STATUS_PATH)
    # A later line (from a later version) replaces an earlier one.
    status = status.drop_duplicates("name", keep="last")
    return dict(zip(status["name"], zip(status["version"], status["words"])))


def extract_one(task):
    """Saves the section of one filing with the given version; returns (name, version, words)."""
    version_module, filing_path = task
    version = importlib.import_module(version_module)
    name = os.path.basename(filing_path)
    section = version.extract(version.read_text(filing_path), helper_form(name))
    path = helper_risk_factors_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(section)
    return os.path.splitext(name)[0], version.VERSION, len(section.split())


def run_extraction(version_module, filing_paths):
    """Extracts the filings in parallel and records them in status.csv; returns the number found."""
    tasks = [(version_module, path) for path in helper_most_recent_first(filing_paths)]
    found = 0
    with open(STATUS_PATH, "a") as status_file, ProcessPoolExecutor() as executor:
        for i, (name, version, words) in enumerate(executor.map(extract_one, tasks, chunksize=20)):
            status_file.write(f"{name},{version},{words}\n")
            found += words > 0
            if (i + 1) % 500 == 0:
                status_file.flush()
                print(f"{i + 1}/{len(tasks)} filings, {found} sections found", flush=True)
    return found


def helper_most_recent_first(filing_paths):
    """
    The paths sorted by filing date, the most recent first: if a run stops, the recent years are complete.
    >>> paths = [Path("1_2016-12-31_2017-02-20_10-K.htm"), Path("2_2024-12-31_2025-02-18_10-K.htm"),
    ...          Path("3_2020-06-30_2020-08-28_10-K.htm")]
    >>> [path.name[0] for path in helper_most_recent_first(paths)]
    ['2', '3', '1']
    """
    return sorted(filing_paths, key=lambda path: path.stem.split("_")[2], reverse=True)


def helper_filing_year(name):
    """
    >>> helper_filing_year("797468_2025-12-31_2026-02-18_10-K")
    2026
    """
    return int(name.split("_")[2][:4])


def extract_new_filings(forms=FORMS, first_year=None, last_year=None):
    """
    Extracts, with the latest version, the filings that no version has tried yet, filed from
    first_year to last_year (both included; None for no limit).
    """
    status = load_status()
    paths = []
    for name, path in helper_filing_paths(forms).items():
        if name in status:
            continue
        year = helper_filing_year(name)
        if (first_year is None or year >= first_year) and (last_year is None or year <= last_year):
            paths.append(path)
    print(f"{len(paths)} new filings")
    return run_extraction(LATEST_VERSION, paths)


def retry_failed(version_module, version, forms=FORMS):
    """Retries, with the given version, the filings without a section in earlier versions."""
    status = load_status()
    paths = []
    for name, path in helper_filing_paths(forms).items():
        if name in status and status[name][1] == 0 and status[name][0] < version:
            paths.append(path)
    print(f"{len(paths)} filings to retry")
    return run_extraction(version_module, paths)


if "__main__" == __name__:
    import sys

    if len(sys.argv) > 1:
        found = extract_new_filings([sys.argv[1]], int(sys.argv[2]), int(sys.argv[3]))
    else:
        found = extract_new_filings()
    print(f"Done: {found} sections found")
