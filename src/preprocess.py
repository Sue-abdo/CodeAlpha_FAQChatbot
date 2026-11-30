"""Text preprocessing utilities built on NLTK.

Pipeline: lowercase -> phrase replacement -> remove punctuation/digits ->
tokenize -> remove stopwords -> lemmatize -> synonym mapping.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = [
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
]


def _ensure_nltk_resources() -> None:
    """Download required NLTK data the first time the module is used."""
    for resource, path in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


_ensure_nltk_resources()

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

# Multi-word phrases mapped to the vocabulary used in the FAQ file.
PHRASE_REPLACEMENTS = {
    "sign up": "register",
    "money back": "refund",
    "last day": "deadline",
}

# Single-word synonyms (applied after lemmatization) so that different
# wordings of the same idea end up with the same token.
SYNONYMS = {
    "registration": "register",
    "enroll": "register",
    "enrol": "register",
    "enrollment": "register",
    "class": "course",
    "withdraw": "drop",
    "absence": "attendance",
    "absent": "attendance",
    "graduate": "graduation",
    "dorm": "housing",
    "dormitory": "housing",
    "fee": "tuition",
}


def preprocess(text: str) -> str:
    """Clean and normalize a sentence, returning a space-joined string."""
    text = str(text).lower()
    for phrase, replacement in PHRASE_REPLACEMENTS.items():
        text = text.replace(phrase, replacement)
    text = re.sub(r"[^a-z\s]", " ", text)  # keep letters only
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 1]
    # lemmatize as noun first, then as verb (e.g. "registering" -> "register")
    tokens = [_lemmatizer.lemmatize(_lemmatizer.lemmatize(t), pos="v") for t in tokens]
    tokens = [SYNONYMS.get(t, t) for t in tokens]
    return " ".join(tokens)