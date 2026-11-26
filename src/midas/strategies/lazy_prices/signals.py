"""
Measures the change in the risk factors of each company (lectures 17 and 18), the signal
of the Lazy Prices strategy:
- compute_similarities(): between its two latest 10-K filings, as in the lectures;
- find_comparable_pair(): its most recent filing available on a date, and the comparable
  filing one year earlier (a 10-K with last year's 10-K, a 10-Q with the 10-Q of the same
  quarter last year).

Usage: python signals.py
"""

import os

import pandas as pd

from midas.text.risk_factors import RISK_FACTORS_DIR
from midas.text.similarity import cosine_similarity, helper_text_to_letters_lowercase, jaccard_similarity

NUM_COMPANIES = 5

# The comparable filing is the one closest to one year before, within this many days.
TOLERANCE_DAYS = 45
SIMILARITY_FUNCTIONS = {"jaccard": jaccard_similarity, "cosine": cosine_similarity}


def helper_list_filings():
    """The list of (CIK, latest file, previous file) for each CIK with at least 2 files."""
    folder = RISK_FACTORS_DIR / "10-K"
    cik_to_filings = {}
    for filename in sorted(os.listdir(folder)):
        if os.path.getsize(folder / filename) == 0:  # no section in this filing
            continue
        cik = int(filename.split("_")[0])
        cik_to_filings[cik] = cik_to_filings.get(cik, []) + [filename]

    cik_and_filings = []
    for cik in cik_to_filings:
        names = cik_to_filings[cik]
        if len(names) < 2:
            continue
        cik_and_filings.append((cik, folder / names[-1], folder / names[-2]))
    return cik_and_filings


def helper_filepath_to_letters_lowercase(filepath):
    with open(filepath, encoding="utf-8") as f:
        text = f.read()
    return helper_text_to_letters_lowercase(text)


def helper_sort_by_value(dictionary):
    """
    >>> helper_sort_by_value({"a": 0.9, "b": 0.5, "c": 0.7})
    {'b': 0.5, 'c': 0.7, 'a': 0.9}
    """
    sorted_dictionary = {}
    for key in sorted(dictionary, key=dictionary.get):
        sorted_dictionary[key] = dictionary[key]
    return sorted_dictionary


def list_risk_factor_files(forms=("10-K", "10-Q")):
    """
    Returns a dictionary {cik: list of (report date, form, filing date, path)} of the risk
    factors on disk, without the filings in which no section was found.
    """
    cik_to_files = {}
    for form in forms:
        folder = RISK_FACTORS_DIR / form
        for entry in os.scandir(folder):
            if entry.stat().st_size == 0:
                continue
            cik, report_date, filing_date, form_name = entry.name[:-4].split("_")
            cik_to_files.setdefault(int(cik), []).append(
                (pd.Timestamp(report_date), form_name, pd.Timestamp(filing_date), entry.path))
    return cik_to_files


def find_comparable_pair(files, as_of_date):
    """
    Returns (most recent filing, comparable filing one year earlier), each a tuple
    (report date, form, filing date, path), among the filings filed before as_of_date
    (investors can trade on a filing the day after it is filed); None if there is no
    comparable filing.

    >>> def file(report_date, form, filing_date):
    ...     return (pd.Timestamp(report_date), form, pd.Timestamp(filing_date), f"{form} {report_date}")
    >>> files = [file("2025-09-30", "10-Q", "2025-11-04"), file("2025-12-31", "10-K", "2026-02-18"),
    ...          file("2026-06-30", "10-Q", "2026-08-05"), file("2026-09-30", "10-Q", "2026-11-03")]
    >>> [pair[3] for pair in find_comparable_pair(files, "2026-11-21")]
    ['10-Q 2026-09-30', '10-Q 2025-09-30']
    >>> find_comparable_pair(files, "2026-11-03") is None  # Q3 2026 not filed yet; Q2 2025 not on disk
    True
    """
    as_of_date = pd.Timestamp(as_of_date)
    available = []
    for file in files:
        if file[2] < as_of_date:
            available.append(file)
    if len(available) == 0:
        return None
    latest = max(available)
    target = latest[0] - pd.DateOffset(years=1)
    best = None
    for file in available:
        distance = abs((file[0] - target).days)
        if file[1] == latest[1] and distance <= TOLERANCE_DAYS and (best is None or distance < best[0]):
            best = (distance, file)
    if best is None:
        return None
    return latest, best[1]


def compute_similarities(measure="cosine"):
    """
    Returns a dictionary {cik: similarity} of the latest and previous risk factors,
    sorted from the smallest similarity (the largest change) to the largest.
    """
    similarity_function = SIMILARITY_FUNCTIONS[measure]
    similarities = {}
    cik_and_filings = helper_list_filings()
    for i in range(len(cik_and_filings)):
        print(f"\rComputing {measure} similarity: {i + 1}/{len(cik_and_filings)}", end="")
        cik, latest_path, previous_path = cik_and_filings[i]
        similarities[cik] = similarity_function(helper_filepath_to_letters_lowercase(latest_path),
                                                helper_filepath_to_letters_lowercase(previous_path))
    print()
    return helper_sort_by_value(similarities)


if "__main__" == __name__:
    for measure in SIMILARITY_FUNCTIONS:
        similarities = compute_similarities(measure)
        ciks = list(similarities)
        print("Smallest similarities:", [(cik, round(similarities[cik], 3)) for cik in ciks[:NUM_COMPANIES]])
        print("Largest similarities:", [(cik, round(similarities[cik], 5)) for cik in ciks[-NUM_COMPANIES:]])
