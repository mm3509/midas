"""
Compares two text files word by word, like "Compare" in Word, and prints the
changes: deleted words as [-...-] and inserted words as {+...+}, with a few
words of context around each change.

Usage: python compare_words.py old.txt new.txt
"""

import difflib
import sys

CONTEXT_WORDS = 8  # words of unchanged text shown before and after each change


def helper_read_words(path):
    with open(path) as f:
        return f.read().split()


def helper_context(words, start, end):
    """
    >>> helper_context(["a", "b", "c"], 0, 3)
    'a b c'
    """
    return " ".join(words[start:end])


def compare_words(old_words, new_words, context_words=CONTEXT_WORDS):
    """
    Returns a list of strings, one per change, showing the deleted words as [-...-]
    and the inserted words as {+...+}, with context_words words of context.

    >>> old = "We expect demand to increase.".split()
    >>> new = "We expect worldwide demand to rise.".split()
    >>> for change in compare_words(old, new, 2):
    ...     print(change)
    We expect {+worldwide+} demand to
    demand to [-increase.-] {+rise.+}
    >>> compare_words(old, old)
    []
    """
    # autojunk=False: by default, difflib ignores frequent words such as "the" in
    # long texts, which gives poor matches for documents of thousands of words.
    matcher = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
    changes = []
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        parts = [helper_context(old_words, max(0, old_start - context_words), old_start)]
        if old_end > old_start:
            parts.append("[-" + helper_context(old_words, old_start, old_end) + "-]")
        if new_end > new_start:
            parts.append("{+" + helper_context(new_words, new_start, new_end) + "+}")
        parts.append(helper_context(old_words, old_end, old_end + context_words))
        changes.append(" ".join(part for part in parts if part))
    return changes


if "__main__" == __name__:
    old_path, new_path = sys.argv[1], sys.argv[2]
    changes = compare_words(helper_read_words(old_path), helper_read_words(new_path))
    for change in changes:
        print(change)
        print()
    print(f"{len(changes)} changes between {old_path} and {new_path}")
