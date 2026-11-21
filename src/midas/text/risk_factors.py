"""
Extracts "Item 1A. Risk Factors" from 10-K and 10-Q filings, and saves the section of
each 10-K to cache/risk-factors-10-K/<cik>_<report date>_10-K.txt.

Usage: python risk_factors.py
"""

import os
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from midas.data.edgar import CACHE_DIR, FILINGS_DIR

FORM = "10-K"
RISK_FACTORS_DIR = CACHE_DIR / "risk-factors-10-K"
# Shorter "sections" are table-of-contents lines or references to another document
# (e.g. "Information in response to this Item 1A can be found in the Annual Report").
MIN_WORDS = 200
BLOCK_TAGS = ["p", "div", "tr", "td", "th", "li", "br", "table", "h1", "h2", "h3", "h4", "h5", "h6"]

# The section starts at the heading "Item 1A. Risk Factors". A heading is followed by a
# capitalized word or a number; a cross-reference ("see Item 1A, Risk Factors, of our
# Annual Report" or "Item 1A. Risk Factors in our ...") is not.
START = re.compile(r"(?i:item\s*1a\s*[.:\-–—]?\s*risk\s+factors)(?=\s*[.:]?\s*[A-Z0-9])")
# The section ends at the next item: in a 10-K, Item 1B, 1C, or 2; in a 10-Q (Part II),
# Item 2 to 6. As for the start, the heading must be followed by a capitalized word or a
# number: the risk factors often refer to "Item 1C. Cybersecurity of this report".
HEADING_END = r"(?=\s*[.:]?\s*[A-Z0-9])"
END = {
    "10-K": re.compile(r"(?i:item\s*1b\s*[.:\-–—]?\s*unresolved\s+staff\s+comments|"
                       r"item\s*1c\s*[.:\-–—]?\s*cybersecurity|item\s*2\s*[.:\-–—]?\s*properties)" + HEADING_END),
    "10-Q": re.compile(r"(?i:item\s*2\s*[.:\-–—]?\s*unregistered\s+sales\s+of\s+equity\s+securities|"
                       r"item\s*3\s*[.:\-–—]?\s*defaults|item\s*4\s*[.:\-–—]?\s*mine\s+safety\s+disclosures|"
                       r"item\s*5\s*[.:\-–—]?\s*other\s+information|item\s*6\s*[.:\-–—]?\s*exhibits)" + HEADING_END),
}

# Filings in inline XBRL are HTML files with XML tags; BeautifulSoup warns about it.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def helper_read_text(path):
    with open(path, "rb") as f:
        soup = BeautifulSoup(f, "lxml")
    # Words are often split across inline tags, e.g. <span>Ris</span><span>k</span>:
    # we join inline text without spaces, and add a newline after each block element
    # (paragraph, table row, etc.), as in the original document.
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append("\n")
    lines = soup.get_text("").split("\n")
    lines = [" ".join(line.split()) for line in lines]
    return "\n".join(line for line in lines if line)


def extract_risk_factors(text, form):
    """
    Returns the "Risk Factors" section of a 10-K or 10-Q, or "" if not found. The heading
    also appears in the table of contents, and some filings repeat it at the top of each
    page: for each end of a section, we take the first heading before it (and after the
    previous end), and keep the longest section.

    >>> table_of_contents = "Item 1A. Risk Factors 12 Item 1B. Unresolved Staff Comments 30 "
    >>> text = table_of_contents + "Item 1A. Risk Factors We face risks. Item 1B. Unresolved Staff Comments None"
    >>> extract_risk_factors(text, "10-K")
    'Item 1A. Risk Factors We face risks. '
    >>> extract_risk_factors("See Item 1A. Risk Factors in our report. Item 1B. Unresolved Staff Comments None", "10-K")
    ''
    >>> page_headers = "Item 1A. Risk Factors We face risks. Item 1A. Risk Factors More risks. "
    >>> cross_reference = "See Item 1C. Cybersecurity of this report. "
    >>> extract_risk_factors(table_of_contents + page_headers + cross_reference + "Item 1C. Cybersecurity We", "10-K")
    'Item 1A. Risk Factors We face risks. Item 1A. Risk Factors More risks. See Item 1C. Cybersecurity of this report. '
    """
    starts = [match.start() for match in START.finditer(text)]
    section = ""
    previous_end = 0
    for end in END[form].finditer(text):
        candidates = [start for start in starts if previous_end <= start < end.start()]
        if candidates and end.start() - min(candidates) > len(section):
            section = text[min(candidates):end.start()]
        previous_end = end.end()
    return section


def helper_risk_factors_path(name):
    return RISK_FACTORS_DIR / (os.path.splitext(name)[0] + ".txt")


def extract_all_risk_factors():
    """
    Saves the "Risk Factors" section of each 10-K on disk to its own text file, unless
    it is already saved, and returns the names of the filings without a section.
    """
    RISK_FACTORS_DIR.mkdir(parents=True, exist_ok=True)
    filings_dir = FILINGS_DIR / FORM
    names = sorted(name for name in os.listdir(filings_dir) if not name.endswith(".part"))
    not_found = []
    for i in range(len(names)):
        path = helper_risk_factors_path(names[i])
        if path.exists():
            continue
        print(f"Extracting {i + 1}/{len(names)}: {names[i]}")
        section = extract_risk_factors(helper_read_text(filings_dir / names[i]), FORM)
        if len(section.split()) < MIN_WORDS:
            not_found.append(names[i])
            continue
        with open(path, "w") as f:
            f.write(section)
    return not_found


if "__main__" == __name__:
    not_found = extract_all_risk_factors()
    print(f"No Risk Factors section found in {len(not_found)} filings: {not_found}")
