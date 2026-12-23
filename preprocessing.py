"""Text cleaning shared by the notebook and the Streamlit app (app.py)."""
import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure(paths, package):
    """Download an NLTK resource only if it is not on this computer yet."""
    for path in paths:
        try:
            nltk.data.find(path)
            return
        except LookupError:
            continue
    nltk.download(package, quiet=True)


_ensure(["tokenizers/punkt_tab"], "punkt_tab")
_ensure(["corpora/stopwords", "corpora/stopwords.zip"], "stopwords")
_ensure(["corpora/wordnet", "corpora/wordnet.zip"], "wordnet")

STOP_WORDS = set(stopwords.words("english"))
PUNCTUATION_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def lemmatize(word):
    """Lemmatize one word (results are remembered, which makes big datasets fast)."""
    return _lemmatizer.lemmatize(word)


def preprocess(text):
    """Raw text -> clean text."""
    text = str(text).lower()                                 # 1. lowercasing
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)       # 2. regex: remove links
    text = re.sub(r"\S+@\S+", " ", text)                     #    regex: remove e-mail addresses
    text = re.sub(r"<[^>]+>", " ", text)                     #    regex: remove HTML tags
    text = text.translate(PUNCTUATION_TABLE)                 # 3. punctuation removal
    text = re.sub(r"[^a-z\s]", " ", text)                    #    regex: remove numbers and other symbols
    tokens = word_tokenize(text)                             # 4. tokenization
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]   # 5. stop-word removal
    tokens = [lemmatize(t) for t in tokens]                  # 6. lemmatization
    return " ".join(tokens)
