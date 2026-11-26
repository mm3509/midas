"""
Version 2 of the rules to extract "Item 1A. Risk Factors" (2026-11-21). Compared to
version 1, it handles:
- zero-width spaces (U+200B) between the words of headings, which hid the heading of about
  half the filings that version 1 missed;
- separators such as "Item 1A. – Risk Factors", and "Item IA" or "Item lA" (typos for 1A);
- variants of the next heading, e.g. "Unregistered Sale of Equity Securities";
- short sections: a smaller company often writes only "Not applicable." or refers to its
  10-K. These are real sections, kept as they are, instead of discarded as in version 1.
  A table-of-contents line ("Item 1A. Risk Factors 12") is still discarded: it has no
  word after the heading.

Usage: python risk_factors_v2.py    # retries the filings that version 1 did not solve
"""

import re

from midas.text import risk_factors_v1
from midas.text.risk_factors_v1 import helper_find_section

VERSION = 2
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

SEPARATOR = r"[\s.:\-–—]*"
# As in version 1, a heading is followed by a capitalized word, a number, or an opening
# quote; a cross-reference ("Item 1A. Risk Factors in our report") is not.
HEADING_END = r"(?=[\s.:]*[A-Z0-9“(])"
START = re.compile(r"(?i:item\s*[1il]\s*a\b" + SEPARATOR + r"risk\s+factors)" + HEADING_END)
END = {
    "10-K": re.compile(r"(?i:item\s*[1il]\s*b\b" + SEPARATOR + r"unresolved\s+staff\s+comments|"
                       r"item\s*[1il]\s*c\b" + SEPARATOR + r"cyber\s*security|"
                       r"item\s*2\b" + SEPARATOR + r"(?:description\s+of\s+)?propert(?:y|ies))" + HEADING_END),
    "10-Q": re.compile(r"(?i:item\s*2\b" + SEPARATOR
                       + r"(?:unregistered\s+sales?|issuer\s+purchases)\s+of\s+(?:equity\s+)?securities"
                       + r"(?:\s+and\s+use\s+of\s+proceeds)?|"
                       r"item\s*3\b" + SEPARATOR + r"defaults\s+upon\s+senior\s+securities|"
                       r"item\s*4\b" + SEPARATOR + r"(?:mine\s+safety\s+disclosures?|submission\s+of\s+matters)|"
                       r"item\s*5\b" + SEPARATOR + r"other\s+information|"
                       r"item\s*6\b" + SEPARATOR + r"exhibits)" + HEADING_END),
}
LETTERS = re.compile(r"[A-Za-z]{2,}")


def read_text(path):
    """As in version 1, without zero-width characters."""
    text = ZERO_WIDTH.sub("", risk_factors_v1.read_text(path))
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def extract(text, form):
    r"""
    The "Risk Factors" section, or "" if not found.

    >>> contents = "Item 1A. Risk Factors 12 Item 1B. Unresolved Staff Comments 13 "
    >>> extract(contents + "Item 1A.\nRisk Factors\nNot applicable.\nItem 1B. Unresolved Staff Comments\nNone.", "10-K")
    'Item 1A.\nRisk Factors\nNot applicable.\n'
    >>> extract("Item 1A. – Risk Factors\nWe face risks.\nItem 2. Unregistered Sale of Equity Securities\nNone",
    ...         "10-Q")
    'Item 1A. – Risk Factors\nWe face risks.\n'
    >>> extract("Item 1A. Risk Factors 12\nItem 1B. Unresolved Staff Comments 13", "10-K")  # contents only
    ''
    """
    section = helper_find_section(text, START, END[form])
    heading = START.search(section)
    if heading is None or not LETTERS.search(section[heading.end():].replace("Page", "")):
        return ""
    return section


if "__main__" == __name__:
    from midas.text.risk_factors import retry_failed

    found = retry_failed("midas.text.risk_factors_v2", VERSION)
    print(f"Done: version {VERSION} found {found} more sections")
