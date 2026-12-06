"""Red-flag symptom detection for urgent medical care warnings."""

from __future__ import annotations

RED_FLAG_SYMPTOM_IDS: frozenset[str] = frozenset(
    {
        "chest_pain",
        "breathlessness",
        "weakness_of_one_body_side",
        "coma",
    }
)

RED_FLAG_PHRASES: tuple[str, ...] = (
    "chest pain",
    "breathlessness",
    "shortness of breath",
    "weakness of one side",
    "weakness of one body side",
    "loss of consciousness",
)


def is_urgent_symptom_set(matched_ids: list[str], cleaned_raw_text: str) -> bool:
    """Return True if any red-flag symptom or severe headache with vomiting is present."""
    matched_set = set(matched_ids)
    if matched_set.intersection(RED_FLAG_SYMPTOM_IDS):
        return True

    if any(phrase in cleaned_raw_text for phrase in RED_FLAG_PHRASES):
        return True

    return "headache" in matched_set and "vomiting" in matched_set and "severe" in cleaned_raw_text
