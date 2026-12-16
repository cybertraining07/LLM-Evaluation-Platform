from evalforge.metrics.token_f1 import tokenize


def fact_coverage(
    response: str,
    expected_facts: list[str] | tuple[str, ...],
    minimum_recall: float = 0.8,
) -> float:
    """Measure the proportion of expected facts covered by a response.

    A fact counts as covered when at least minimum_recall of its
    word tokens appear in the response. Repeated words are counted.
    """

    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be between 0.0 and 1.0.")

    if not expected_facts:
        return 1.0

    response_tokens = set(tokenize(response))

    covered = 0

    for fact in expected_facts:
        fact_tokens = tokenize(fact)

        if not fact_tokens:
            continue

        matched = sum(1 for token in fact_tokens if token in response_tokens)

        recall = matched / len(fact_tokens)

        if recall >= minimum_recall:
            covered += 1

    return covered / len(expected_facts)
