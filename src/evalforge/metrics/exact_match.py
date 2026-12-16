import re
import string


def normalize_answer(answer: str) -> str:
    """Normalize an answer for text comparison."""

    answer = answer.lower()
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", answer).strip()


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 for a normalized exact match, otherwise 0.0."""

    return float(normalize_answer(prediction) == normalize_answer(reference))
