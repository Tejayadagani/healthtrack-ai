"""Tests for symptom input validation, negation handling, and normalization."""

from __future__ import annotations

import pytest

from healthtrack.exceptions import (
    EMPTY_SYMPTOMS_MESSAGE,
    PREDICTION_UNAVAILABLE_MESSAGE,
    EmptySymptomsError,
    InputTooLongError,
    NoPredictionError,
)
from healthtrack.services.normalizer import normalize_symptoms

VOCAB = [
    "itching",
    "skin_rash",
    "high_fever",
    "cough",
    "fatigue",
    "vomiting",
    "nausea",
    "diarrhoea",
    "headache",
    "muscle_pain",
    "cold_hands_and_feet",
    "chest_pain",
    "breathlessness",
    "coma",
]


@pytest.mark.parametrize("raw_input", ["", "   ", ",,,", " , , \n ", "and", [" ", ","]])
def test_empty_inputs_raise_exact_message(raw_input: str | list[str]) -> None:
    with pytest.raises(EmptySymptomsError) as exc_info:
        normalize_symptoms(raw_input, VOCAB)
    assert str(exc_info.value) == EMPTY_SYMPTOMS_MESSAGE


def test_input_over_char_limit_raises_error() -> None:
    with pytest.raises(InputTooLongError):
        normalize_symptoms("fever, " * 100, VOCAB)


def test_input_over_symptom_count_limit_raises_error() -> None:
    with pytest.raises(InputTooLongError):
        normalize_symptoms(["fever"] * 21, VOCAB)


def test_synonyms_body_ache_duplicates_and_typos_map_correctly() -> None:
    result = normalize_symptoms(
        "fever, high fever, tired and throwing up\nloose motion, body ache, body aches, "
        "headche, unknown_xyz_term",
        VOCAB,
    )
    assert result.matched_ids == [
        "high_fever",
        "fatigue",
        "vomiting",
        "diarrhoea",
        "muscle_pain",
        "headache",
    ]
    assert result.unrecognised == ["unknown_xyz_term"]


def test_protected_and_phrase_is_not_split() -> None:
    result = normalize_symptoms("cold hands and feet and fever", VOCAB)
    assert result.matched_ids == ["cold_hands_and_feet", "high_fever"]
    assert result.unrecognised == []


def test_all_unrecognised_raises_no_prediction_error() -> None:
    with pytest.raises(NoPredictionError) as exc_info:
        normalize_symptoms("abcdefg, qwertyuiop", VOCAB)
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE


@pytest.mark.parametrize(
    ("raw_input", "expected_ids", "expected_negated"),
    [
        ("no fever, cough", ["cough"], ["fever"]),
        ("no high fever, cough", ["cough"], ["high fever"]),
        ("no chest pain but shortness of breath", ["breathlessness"], ["chest pain"]),
        ("fever but no headache", ["high_fever"], ["headache"]),
        ("cough, without fever", ["cough"], ["fever"]),
        ("fever and headache", ["high_fever", "headache"], []),
    ],
)
def test_mixed_positive_and_negated_symptoms(
    raw_input: str,
    expected_ids: list[str],
    expected_negated: list[str],
) -> None:
    result = normalize_symptoms(raw_input, VOCAB)
    assert result.matched_ids == expected_ids
    assert result.negated == expected_negated


@pytest.mark.parametrize(
    "negated_only",
    [
        "without chest pain",
        "denies headache",
        "not experiencing nausea",
        "no fever and no cough",
        "neither fever nor cough",
    ],
)
def test_negated_only_inputs_raise_no_prediction_error(negated_only: str) -> None:
    with pytest.raises(NoPredictionError) as exc_info:
        normalize_symptoms(negated_only, VOCAB)
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE
    assert exc_info.value.hint is not None


@pytest.mark.parametrize(
    "ambiguous_only",
    [
        "not sure if fever",
        "fever or cough",
        "fever, no fever",
        "fever?",
    ],
)
def test_ambiguous_inputs_raise_no_prediction_error_with_clarification(
    ambiguous_only: str,
) -> None:
    with pytest.raises(NoPredictionError) as exc_info:
        normalize_symptoms(ambiguous_only, VOCAB)
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE
    assert exc_info.value.hint is not None


def test_ambiguous_conjunction_after_negation_is_not_guessed_positive() -> None:
    # "no fever and cough" is ambiguous without a comma/but/second "no", so cough is not guessed.
    with pytest.raises(NoPredictionError) as exc_info:
        normalize_symptoms("no fever and cough", VOCAB)
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE

    # When another clearly positive symptom follows a comma, ambiguous clause is isolated.
    mixed = normalize_symptoms("no fever and cough, headache", VOCAB)
    assert mixed.matched_ids == ["headache"]
    assert mixed.negated == ["fever"]
    assert mixed.ambiguous == ["cough"]


@pytest.mark.parametrize(
    "non_symptom",
    ["comma", "nothing", "normal", "healthy", "doctor", "water"],
)
def test_false_positive_fuzzy_matching_prevented(non_symptom: str) -> None:
    with pytest.raises(NoPredictionError) as exc_info:
        normalize_symptoms(non_symptom, VOCAB)
    assert str(exc_info.value) == PREDICTION_UNAVAILABLE_MESSAGE
