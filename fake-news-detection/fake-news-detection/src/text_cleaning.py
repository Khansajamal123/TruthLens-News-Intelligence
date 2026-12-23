"""Text cleaning shared by training, evaluation and the Streamlit demo.

Using one module everywhere guarantees the demo applies exactly the same
preprocessing as training (proposal Figure 3).
"""
import re

# ---------------------------------------------------------------- stopwords
try:
    from nltk.corpus import stopwords as _sw
    STOPWORDS = set(_sw.words("english"))
except Exception:  # NLTK data not downloaded -> fall back to scikit-learn's list
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOPWORDS = set(ENGLISH_STOP_WORDS)

# Keep negations: "not true" and "true" should not look the same
STOPWORDS -= {"not", "no", "nor", "never"}

# ---------------------------------------------------------------- publisher tags
# Real WELFake/ISOT articles often start with "WASHINGTON (Reuters) -".
# A model can reach ~99% just by spotting that tag, so we remove it.
_PUBLISHER_PATTERNS = [
    # "WASHINGTON (Reuters) - " / "LONDON/BERLIN (Reuters) - "
    re.compile(r"^\s*[A-Z][A-Za-z .,/'\-]{0,60}\(\s*Reuters\s*\)\s*[-\u2013\u2014:]*\s*"),
    # "(Reuters) - " anywhere near the start
    re.compile(r"^\s*\(\s*Reuters\s*\)\s*[-\u2013\u2014:]*\s*", re.I),
    # Trailing "(Reporting by ... ; Editing by ...)"
    re.compile(r"\(\s*(Reporting|Writing|Editing)\s+by[^)]*\)\s*$", re.I),
    # Image / video credit lines common in the fake sources
    re.compile(r"(Featured|Photo|Image)\s+image\s+(via|by|from)\s+[^\n.]*\.?\s*$", re.I),
    re.compile(r"21st Century Wire says", re.I),
]
_REUTERS_WORD = re.compile(r"\breuters\b", re.I)

_URL = re.compile(r"https?://\S+|www\.\S+")
_HANDLE = re.compile(r"[@#]\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def strip_publisher_tags(text: str) -> str:
    """Remove dataset-specific shortcuts (publisher tags, credits)."""
    if not isinstance(text, str):
        return ""
    for pat in _PUBLISHER_PATTERNS:
        text = pat.sub(" ", text)
    text = _REUTERS_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def light_clean(text: str) -> str:
    """Cleaning for DistilBERT: keep casing/punctuation, the tokenizer needs it."""
    text = strip_publisher_tags(text)
    text = _URL.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def heavy_clean(text: str) -> str:
    """Cleaning for TF-IDF models: lower-case, drop URLs, numbers, punctuation, stopwords."""
    text = strip_publisher_tags(text).lower()
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    tokens = [t for t in text.split() if len(t) > 1 and t not in STOPWORDS]
    return " ".join(tokens)
