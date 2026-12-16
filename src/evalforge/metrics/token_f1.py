import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""

    return re.findall(r"\b\w+\b", text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Calculate token-level F1 using multiset overlap."""

    predicted_tokens = tokenize(prediction)
    reference_tokens = tokenize(reference)

    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)

    predicted_counts = Counter(predicted_tokens)
    reference_counts = Counter(reference_tokens)

    overlap = sum((predicted_counts & reference_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)
