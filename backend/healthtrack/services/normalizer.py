"""Normalize free-text or list symptom inputs into the cleaned model vocabulary."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from healthtrack.exceptions import (
    EMPTY_SYMPTOMS_MESSAGE,
    PREDICTION_UNAVAILABLE_MESSAGE,
    EmptySymptomsError,
    InputTooLongError,
    NoPredictionError,
)

MAX_INPUT_CHARS = 500
MAX_SYMPTOMS = 20

SYNONYM_MAP: dict[str, str] = {
    "fever": "high_fever",
    "high temp": "high_fever",
    "temperature": "high_fever",
    "low fever": "mild_fever",
    "slight fever": "mild_fever",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",
    "throwing up": "vomiting",
    "throw up": "vomiting",
    "puking": "vomiting",
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "loose stool": "diarrhoea",
    "diarrhea": "diarrhoea",
    "watery stool": "diarrhoea",
    "stomach ache": "stomach_pain",
    "stomachache": "stomach_pain",
    "tummy ache": "stomach_pain",
    "belly ache": "belly_pain",
    "shortness of breath": "breathlessness",
    "short of breath": "breathlessness",
    "trouble breathing": "breathlessness",
    "difficulty breathing": "breathlessness",
    "hard to breathe": "breathlessness",
    "sore throat": "throat_irritation",
    "scratchy throat": "throat_irritation",
    "rash": "skin_rash",
    "itch": "itching",
    "itchy": "itching",
    "itchy skin": "itching",
    "fast heartbeat": "fast_heart_rate",
    "rapid heartbeat": "fast_heart_rate",
    "racing heart": "fast_heart_rate",
    "weakness of one side": "weakness_of_one_body_side",
    "one sided weakness": "weakness_of_one_body_side",
    "one-sided weakness": "weakness_of_one_body_side",
    "loss of consciousness": "coma",
    "unconscious": "coma",
    "fainting": "coma",
    "passed out": "coma",
    "cold hands and feets": "cold_hands_and_feet",
    "swollen extremeties": "swollen_extremities",
    "scurring": "scarring",
    "blurred vision": "blurred_and_distorted_vision",
    "blurry vision": "blurred_and_distorted_vision",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "sweats": "sweating",
    "severe headache": "headache",
    "migraine": "headache",
    "coughing": "cough",
    "sneezing": "continuous_sneezing",
    "yellow eyes": "yellowing_of_eyes",
    "yellow skin": "yellowish_skin",
    "painful urination": "burning_micturition",
    "burning urination": "burning_micturition",
}

_PROTECTED_AND_PHRASES: tuple[str, ...] = (
    "cold hands and feet",
    "cold hands and feets",
    "blurred and distorted vision",
    "drying and tingling lips",
    "puffy face and eyes",
)


@dataclass(frozen=True)
class NormalizedSymptoms:
    """Result of normalizing user symptom input."""

    matched_ids: list[str]
    unrecognised: list[str]
    cleaned_raw_text: str


def strip_control_chars(text: str) -> str:
    """Remove ASCII control characters except newlines and tabs."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def _split_raw_input(raw_symptoms: str | list[str]) -> tuple[list[str], str]:
    """Validate bounds and split string or list input into cleaned non-empty candidate tokens."""
    if isinstance(raw_symptoms, list):
        cleaned_items = [strip_control_chars(str(item)).strip() for item in raw_symptoms]
        joined = ", ".join(item for item in cleaned_items if item)
        if len(joined) > MAX_INPUT_CHARS:
            raise InputTooLongError(f"Input must be at most {MAX_INPUT_CHARS} characters")
        raw_text = joined
        parts = cleaned_items
    else:
        raw_text = strip_control_chars(raw_symptoms).strip()
        if len(raw_text) > MAX_INPUT_CHARS:
            raise InputTooLongError(f"Input must be at most {MAX_INPUT_CHARS} characters")
        parts = [raw_text]

    tokens: list[str] = []
    for part in parts:
        lowered = part.lower().strip()
        if not lowered:
            continue
        # Protect multi-word symptoms that contain "and" before splitting on standalone "and".
        protected = lowered
        placeholders: dict[str, str] = {}
        for idx, phrase in enumerate(_PROTECTED_AND_PHRASES):
            if phrase in protected:
                token = f"__protected_{idx}__"
                placeholders[token] = phrase
                protected = protected.replace(phrase, token)

        for chunk in re.split(r"[,\n\r;]+|\s+\band\b\s+", protected):
            restored = chunk
            for token, phrase in placeholders.items():
                restored = restored.replace(token, phrase)
            cleaned = re.sub(r"\s+", " ", restored).strip(" \t.,;:-")
            if cleaned and cleaned != "and":
                tokens.append(cleaned)

    if not tokens:
        raise EmptySymptomsError(EMPTY_SYMPTOMS_MESSAGE)

    if len(tokens) > MAX_SYMPTOMS:
        raise InputTooLongError(f"Please enter at most {MAX_SYMPTOMS} symptoms")

    return tokens, raw_text.lower()


def normalize_symptoms(
    raw_symptoms: str | list[str],
    valid_symptom_ids: list[str],
) -> NormalizedSymptoms:
    """Map raw user symptoms to canonical symptom IDs using exact, synonym, and fuzzy matching."""
    tokens, cleaned_raw_text = _split_raw_input(raw_symptoms)
    valid_set = set(valid_symptom_ids)

    # Build lookup from human phrase ("high fever") and snake_case ("high_fever") to symptom ID.
    phrase_to_id: dict[str, str] = {}
    for sid in valid_symptom_ids:
        phrase_to_id[sid] = sid
        phrase_to_id[sid.replace("_", " ")] = sid
    for synonym, target_id in SYNONYM_MAP.items():
        if target_id in valid_set:
            phrase_to_id[synonym] = target_id
            phrase_to_id[synonym.replace(" ", "_")] = target_id

    candidate_keys = list(phrase_to_id.keys())
    matched_ids: list[str] = []
    seen_ids: set[str] = set()
    unrecognised: list[str] = []

    for token in tokens:
        snake = token.replace(" ", "_").replace("-", "_")
        matched: str | None = None

        if token in phrase_to_id:
            matched = phrase_to_id[token]
        elif snake in phrase_to_id:
            matched = phrase_to_id[snake]
        else:
            close = difflib.get_close_matches(token, candidate_keys, n=1, cutoff=0.78)
            if close:
                matched = phrase_to_id[close[0]]

        if matched is not None:
            if matched not in seen_ids:
                seen_ids.add(matched)
                matched_ids.append(matched)
        else:
            unrecognised.append(token)

    if not matched_ids:
        raise NoPredictionError(PREDICTION_UNAVAILABLE_MESSAGE)

    return NormalizedSymptoms(
        matched_ids=matched_ids,
        unrecognised=unrecognised,
        cleaned_raw_text=cleaned_raw_text,
    )
