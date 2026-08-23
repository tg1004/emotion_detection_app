
import string
import nltk
from nltk.corpus import stopwords


def ensure_nltk_data():
    """Download required NLTK resources if they are not already present."""
    for resource in ["stopwords", "punkt"]:
        try:
            nltk.data.find(
                f"corpora/{resource}" if resource == "stopwords" else f"tokenizers/{resource}"
            )
        except LookupError:
            nltk.download(resource, quiet=True)


ensure_nltk_data()
STOP_WORDS = set(stopwords.words("english"))


def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_numbers(text: str) -> str:
    return "".join(ch for ch in text if not ch.isdigit())


def remove_non_ascii(text: str) -> str:
    return "".join(ch for ch in text if ch.isascii())


def remove_stopwords(text: str) -> str:
    return " ".join(word for word in text.split() if word not in STOP_WORDS)


def clean_text(text: str) -> str:
    """Apply the full cleaning pipeline to a single piece of text."""
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_non_ascii(text)
    text = remove_stopwords(text)
    return text
