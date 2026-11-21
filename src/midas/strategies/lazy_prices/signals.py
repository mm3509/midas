"""
Ranks companies by the change in their risk factors between their two latest 10-K
filings (lectures 17 and 18): the signal of the Lazy Prices strategy.

Usage: python signals.py
"""

import os

from midas.text.risk_factors import RISK_FACTORS_DIR
from midas.text.similarity import cosine_similarity, helper_text_to_letters_lowercase, jaccard_similarity

NUM_COMPANIES = 5
SIMILARITY_FUNCTIONS = {"jaccard": jaccard_similarity, "cosine": cosine_similarity}


def helper_list_filings():
    """The list of (CIK, latest file, previous file) for each CIK with at least 2 files."""
    cik_to_filings = {}
    for filename in sorted(os.listdir(RISK_FACTORS_DIR)):
        cik = int(filename.split("_")[0])
        cik_to_filings[cik] = cik_to_filings.get(cik, []) + [filename]

    cik_and_filings = []
    for cik in cik_to_filings:
        names = cik_to_filings[cik]
        if len(names) < 2:
            continue
        cik_and_filings.append((cik,
                                os.path.join(RISK_FACTORS_DIR, names[-1]),
                                os.path.join(RISK_FACTORS_DIR, names[-2])))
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
