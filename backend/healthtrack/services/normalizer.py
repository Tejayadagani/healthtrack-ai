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
    "body ache": "muscle_pain",
    "body aches": "muscle_pain",
    "body pain": "muscle_pain",
    "aches": "muscle_pain",
    "shortness of breath": "breathlessness",
    "short of breath": "breathlessness",
    "trouble breathing": "breathlessness",
    "difficulty breathing": "breathlessness",
    "hard to breathe": "breathlessness",
    "sore throat": "throat_irritation",
    "scratchy throat": "throat_irritation",
    "rash": "skin_rash",
    "itch": "itching",
    "itches": "itching",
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

# Ordered longest-first so multi-word negation phrases match before shorter prefixes.
_NEGATION_PREFIXES: tuple[str, ...] = (
    "not experiencing ",
    "not having ",
    "no longer experiencing ",
    "no longer having ",
    "no longer ",
    "doesn't have ",
    "doesnt have ",
    "don't have ",
    "dont have ",
    "do not have ",
    "did not have ",
    "never experienced ",
    "never had ",
    "denies having ",
    "denies ",
    "negative for ",
    "absence of ",
    "free of ",
    "without ",
    "neither ",
    "not ",
    "no ",
)

_UNCERTAINTY_PATTERN = re.compile(
    r"\b(not sure|unsure|maybe|might|possibly|perhaps|unclear|don't know|dont know|"
    r"if i have|not really|hard to tell)\b"
)

_CLAUSE_SPLIT_PATTERN = re.compile(
    r"(\s*[,;\n\r]+\s*|\s+\b(?:but|however|although|yet)\b\s+|\s+\band\b\s+)"
)


@dataclass(frozen=True)
class NormalizedSymptoms:
    """Result of normalizing user symptom input."""

    matched_ids: list[str]
    unrecognised: list[str]
    negated: list[str]
    ambiguous: list[str]
    positive_tokens: list[str]
    cleaned_raw_text: str


def strip_control_chars(text: str) -> str:
    """Remove ASCII control characters except newlines and tabs."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def _protect_phrases(text: str) -> tuple[str, dict[str, str]]:
    """Temporarily replace multi-word symptoms containing 'and' before clause splitting."""
    protected = text
    placeholders: dict[str, str] = {}
    for idx, phrase in enumerate(_PROTECTED_AND_PHRASES):
        if phrase in protected:
            token = f"__protected_{idx}__"
            placeholders[token] = phrase
            protected = protected.replace(phrase, token)
    return protected, placeholders


def _restore_phrases(text: str, placeholders: dict[str, str]) -> str:
    """Restore protected multi-word phrases."""
    restored = text
    for token, phrase in placeholders.items():
        restored = restored.replace(token, phrase)
    return restored


def _split_raw_input(raw_symptoms: str | list[str]) -> tuple[list[tuple[str, str]], str]:
    """Validate bounds and split input into (clause_text, preceding_delimiter) pairs."""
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

    clauses: list[tuple[str, str]] = []
    for part in parts:
        lowered = part.lower().strip()
        if not lowered:
            continue
        protected, placeholders = _protect_phrases(lowered)
        segments = _CLAUSE_SPLIT_PATTERN.split(protected)
        prev_delim = ""
        for idx, segment in enumerate(segments):
            if idx % 2 == 1:
                prev_delim = segment.strip().lower()
                continue
            restored = _restore_phrases(segment, placeholders)
            cleaned = re.sub(r"\s+", " ", restored).strip(" \t.,;:-")
            if cleaned and cleaned != "and":
                clauses.append((cleaned, prev_delim))

    if not clauses:
        raise EmptySymptomsError(EMPTY_SYMPTOMS_MESSAGE)

    if len(clauses) > MAX_SYMPTOMS:
        raise InputTooLongError(f"Please enter at most {MAX_SYMPTOMS} symptoms")

    return clauses, raw_text.lower()


def _extract_negation(clause: str) -> tuple[bool, str]:
    """Return (is_negated, inner_phrase) for leading negation prefixes."""
    for prefix in _NEGATION_PREFIXES:
        if clause.startswith(prefix):
            return True, clause[len(prefix) :].strip(" \t.,;:-")
    return False, clause


def _lookup_symptom(
    token: str,
    phrase_to_id: dict[str, str],
    fuzzy_keys: list[str],
) -> str | None:
    """Match a single positive symptom token via exact, synonym, or guarded fuzzy lookup."""
    snake = token.replace(" ", "_").replace("-", "_")
    if token in phrase_to_id:
        return phrase_to_id[token]
    if snake in phrase_to_id:
        return phrase_to_id[snake]
    if len(token) >= 5:
        close = difflib.get_close_matches(token, fuzzy_keys, n=1, cutoff=0.82)
        if close:
            return phrase_to_id[close[0]]
    return None


def _build_hint(negated: list[str], ambiguous: list[str]) -> str | None:
    """Return a concise clarification hint when input had only negated or ambiguous terms."""
    if ambiguous:
        return (
            "Please clarify which symptoms you are currently experiencing without "
            "uncertainty or conflicting statements."
        )
    if negated:
        return (
            "Only negated symptoms were detected. Please enter the symptoms you are "
            "currently experiencing."
        )
    return None


def normalize_symptoms(
    raw_symptoms: str | list[str],
    valid_symptom_ids: list[str],
) -> NormalizedSymptoms:
    """Normalize symptom input with negation, ambiguity, synonym, and fuzzy handling."""
    clauses, cleaned_raw_text = _split_raw_input(raw_symptoms)
    valid_set = set(valid_symptom_ids)

    phrase_to_id: dict[str, str] = {}
    for sid in valid_symptom_ids:
        phrase_to_id[sid] = sid
        phrase_to_id[sid.replace("_", " ")] = sid
    for synonym, target_id in SYNONYM_MAP.items():
        if target_id in valid_set:
            phrase_to_id[synonym] = target_id
            phrase_to_id[synonym.replace(" ", "_")] = target_id

    # Guard fuzzy matching: require >=5-char keys and never fuzzy-match directly into 'coma'.
    fuzzy_keys = [
        key for key, target_id in phrase_to_id.items() if len(key) >= 5 and target_id != "coma"
    ]

    matched_ids: list[str] = []
    positive_tokens: list[str] = []
    negated: list[str] = []
    negated_ids: set[str] = set()
    ambiguous: list[str] = []
    unrecognised: list[str] = []

    prev_negated_and_scope = False

    for clause, delim in clauses:
        is_negated, remainder = _extract_negation(clause)

        # Reset 'and' continuation flag on punctuation or contrastive conjunctions.
        if delim != "and":
            prev_negated_and_scope = False

        # Ambiguous hedging, question marks, or unnegated 'or' disjunctions.
        if "?" in clause or _UNCERTAINTY_PATTERN.search(clause):
            ambiguous.append(clause)
            prev_negated_and_scope = False
            continue

        if re.search(r"\s+\b(?:or|nor)\b\s+", remainder):
            if is_negated:
                for sub in re.split(r"\s+\b(?:or|nor)\b\s+", remainder):
                    sub_clean = sub.strip(" \t.,;:-")
                    if sub_clean:
                        negated.append(sub_clean)
                        sub_id = _lookup_symptom(sub_clean, phrase_to_id, [])
                        if sub_id:
                            negated_ids.add(sub_id)
                prev_negated_and_scope = True
            else:
                ambiguous.append(clause)
                prev_negated_and_scope = False
            continue

        if is_negated:
            if remainder:
                negated.append(remainder)
                neg_id = _lookup_symptom(remainder, phrase_to_id, [])
                if neg_id:
                    negated_ids.add(neg_id)
            else:
                ambiguous.append(clause)
            prev_negated_and_scope = True
            continue

        # Conjunction ambiguity: e.g. "no fever and cough" without comma, 'but', or second 'no'.
        if prev_negated_and_scope and delim == "and":
            ambiguous.append(clause)
            continue

        prev_negated_and_scope = False
        matched = _lookup_symptom(clause, phrase_to_id, fuzzy_keys)
        if matched is not None:
            if matched in negated_ids:
                # Contradictory symptom (e.g. "fever, no fever") -> ask for clarification.
                ambiguous.append(clause)
                continue
            if matched not in matched_ids:
                matched_ids.append(matched)
            positive_tokens.append(clause)
        else:
            unrecognised.append(clause)

    # Remove any symptom that was later negated (e.g. "fever, no fever").
    if negated_ids:
        contradicted = [sid for sid in matched_ids if sid in negated_ids]
        if contradicted:
            matched_ids = [sid for sid in matched_ids if sid not in negated_ids]
            for sid in contradicted:
                ambiguous.append(sid.replace("_", " "))

    if not matched_ids:
        raise NoPredictionError(
            PREDICTION_UNAVAILABLE_MESSAGE,
            hint=_build_hint(negated, ambiguous),
        )

    return NormalizedSymptoms(
        matched_ids=matched_ids,
        unrecognised=unrecognised,
        negated=negated,
        ambiguous=ambiguous,
        positive_tokens=positive_tokens,
        cleaned_raw_text=cleaned_raw_text,
    )
