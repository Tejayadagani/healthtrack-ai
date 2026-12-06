"""Red-flag symptom detection evaluated strictly on positively asserted symptoms."""

from __future__ import annotations

RED_FLAG_SYMPTOM_IDS: frozenset[str] = frozenset(
    {
        "chest_pain",
        "breathlessness",
        "weakness_of_one_body_side",
        "coma",
    }
)


def is_urgent_symptom_set(
    matched_ids: list[str],
    positive_tokens: list[str],
) -> bool:
    """Return True if any positive red-flag symptom or severe headache+vomiting exists."""
    matched_set = set(matched_ids)
    if matched_set.intersection(RED_FLAG_SYMPTOM_IDS):
        return True

    return (
        "headache" in matched_set
        and "vomiting" in matched_set
        and any("severe" in token for token in positive_tokens)
    )
