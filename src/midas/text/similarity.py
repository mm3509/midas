"""
Measures of textual similarity (lectures 17 and 18): Jaccard, cosine, diff, and edit distance.
"""

import difflib
import math
import re

import nltk


def helper_text_to_letters_lowercase(text):
    """
    >>> helper_text_to_letters_lowercase("We expect demand to increase.")
    'we expect demand to increase '
    """

    clean = []
    for character in text:
        if character.isalpha():
            clean.append(character.lower())
        else:
            clean.append(" ")

    # Alternatively, use regular expressions (which are faster, but I don't teach them).

    # return re.sub(r"[^A-Za-z]+", " ", text).lower()

    return "".join(clean)


def helper_text_to_word_list(text):
    """
    >>> helper_text_to_word_list("We expect demand to increase.")
    ['we', 'expect', 'demand', 'to', 'increase']
    """
    return re.findall(r"[a-z]+", text.lower())


def helper_text_to_sentence_list(text):
    """
    >>> helper_text_to_sentence_list("We expect demand to increase. We expect weakness in sales.")
    ['We expect demand to increase.', 'We expect weakness in sales.']
    """
    return re.split(r"(?<=[.!?])\s+", text)


def helper_count_words(text):
    """
    >>> helper_count_words("We expect demand to increase demand.")
    {'we': 1, 'expect': 1, 'demand': 2, 'to': 1, 'increase': 1}
    """
    counts = {}
    for word in helper_text_to_word_list(text):
        counts[word] = 1 + counts.get(word, 0)
    return counts


def helper_dot_product(counts1, counts2):
    """
    >>> helper_dot_product({'a': 1, 'b': 2}, {'b': 3, 'c': 4})
    6
    """
    dot_product = 0
    for word in counts1:
        dot_product += counts1[word] * counts2.get(word, 0)
    return dot_product


def jaccard_similarity(text1, text2):
    """
    >>> jaccard_similarity("We expect demand to increase.", "We expect worldwide demand to increase.")
    0.833...
    """
    words1 = set(helper_text_to_word_list(text1))
    words2 = set(helper_text_to_word_list(text2))
    return len(words1 & words2) / len(words1 | words2)


def cosine_similarity(text1, text2):
    """
    >>> cosine_similarity("We expect demand to increase.", "We expect worldwide demand to increase.")
    0.912...
    """
    counts1 = helper_count_words(text1)
    counts2 = helper_count_words(text2)
    norms = math.sqrt(helper_dot_product(counts1, counts1) * helper_dot_product(counts2, counts2))
    return helper_dot_product(counts1, counts2) / norms


def edit_distance(text1, text2):
    """
    The number of sentences to insert, delete, or substitute to turn one text into
    the other (not rescaled). With sentences rather than words: a filing has about
    100,000 words, and the edit distance between two lists of 100,000 words takes
    10 billion steps.

    >>> edit_distance("We expect demand. Sales grow.", "We expect demand. Costs fall. Sales grow.")
    1
    """
    return nltk.edit_distance(helper_text_to_sentence_list(text1), helper_text_to_sentence_list(text2))


def diff_difference(text1, text2):
    """
    The difference between two texts with the diff tool, as in lecture 17: the number of
    words added, deleted, or replaced, divided by the average length of the two texts.

    >>> round(diff_difference("We expect demand to increase.", "We expect worldwide demand to increase."), 4)
    0.1818
    >>> diff_difference("We expect demand to increase.", "We expect demand to increase.")
    0.0
    """
    words1 = helper_text_to_word_list(text1)
    words2 = helper_text_to_word_list(text2)
    matcher = difflib.SequenceMatcher(None, words1, words2, autojunk=False)
    changes = 0
    for operation, start1, end1, start2, end2 in matcher.get_opcodes():
        if operation == "insert":
            changes += end2 - start2
        elif operation == "delete":
            changes += end1 - start1
        elif operation == "replace":
            changes += max(end1 - start1, end2 - start2)
    return changes / ((len(words1) + len(words2)) / 2)
