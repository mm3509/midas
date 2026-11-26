"""
Version 1 of the rules to extract "Item 1A. Risk Factors" (2026-11-21), used for the first
extraction of all the filings. Frozen: improvements go in a new version.

See risk_factors.py for how the versions are used.
"""

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

VERSION = 1
# Shorter "sections" are table-of-contents lines or references to another document
# (e.g. "Information in response to this Item 1A can be found in the Annual Report").
# A 10-Q often says only that there were no material changes since the 10-K: a short
# section, but a real one.
MIN_WORDS = {"10-K": 200, "10-Q": 20}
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


def read_text(path):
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
    return helper_find_section(text, START, END[form])


def helper_find_section(text, start_pattern, end_pattern):
    """The longest text from a heading start_pattern to the next end_pattern (see above)."""
    starts = [match.start() for match in start_pattern.finditer(text)]
    section = ""
    previous_end = 0
    for end in end_pattern.finditer(text):
        candidates = [start for start in starts if previous_end <= start < end.start()]
        if candidates and end.start() - min(candidates) > len(section):
            section = text[min(candidates):end.start()]
        previous_end = end.end()
    return section


def extract(text, form):
    """The section, or "" if it is too short to be a real section (see MIN_WORDS)."""
    section = extract_risk_factors(text, form)
    if len(section.split()) < MIN_WORDS[form]:
        return ""
    return section
