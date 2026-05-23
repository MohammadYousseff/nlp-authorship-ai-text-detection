"""Simple stylometric feature extraction for baseline text experiments."""

import string

import pandas as pd


PUNCTUATION_MARKS = set(string.punctuation)


def character_count(text: str) -> int:
    """Count all characters in a text, including spaces and punctuation."""
    return len(text)


def word_count(text: str) -> int:
    """Count words using simple whitespace splitting."""
    return len(text.split())


def average_word_length(text: str) -> float:
    """Calculate the average word length for a text."""
    words = text.split()
    if not words:
        return 0.0
    return sum(len(word.strip(string.punctuation)) for word in words) / len(words)


def punctuation_count(text: str) -> int:
    """Count punctuation characters in a text."""
    return sum(1 for character in text if character in PUNCTUATION_MARKS)


def punctuation_ratio(text: str) -> float:
    """Calculate punctuation characters as a share of all characters."""
    if not text:
        return 0.0
    return punctuation_count(text) / character_count(text)


def uppercase_ratio(text: str) -> float:
    """Calculate uppercase letters as a share of alphabetic characters."""
    letters = [character for character in text if character.isalpha()]
    if not letters:                             
        return 0.0
    uppercase_letters = [character for character in letters if character.isupper()]
    return len(uppercase_letters) / len(letters)


def lexical_diversity(text: str) -> float:
    """Calculate unique lowercase words as a share of all words."""
    words = [word.strip(string.punctuation).lower() for word in text.split()]
    words = [word for word in words if word]
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def extract_features(text: str) -> dict[str, float]:
    """Extract a small set of numeric stylometric features from one text."""
    return {
        "character_count": character_count(text),
        "word_count": word_count(text),
        "average_word_length": average_word_length(text),
        "punctuation_count": punctuation_count(text),
        "punctuation_ratio": punctuation_ratio(text),
        "uppercase_ratio": uppercase_ratio(text),
        "lexical_diversity": lexical_diversity(text),
    }


def build_feature_table(texts: list[str]) -> pd.DataFrame:
    """Convert a list of texts into a numeric feature table."""
    print(pd.DataFrame([extract_features(text) for text in texts]))
    return pd.DataFrame([extract_features(text) for text in texts])
