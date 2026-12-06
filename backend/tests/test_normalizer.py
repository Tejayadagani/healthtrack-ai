"""Tests for symptom input validation and normalization."""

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
    "fatigue",
    "vomiting",
    "diarrhoea",
    "headache",
    "cold_hands_and_feet",
    "chest_pain",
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


def test_synonyms_and_fuzzy_typos_map_correctly() -> None:
    result = normalize_symptoms(
        "fever, tired and throwing up\nloose motion, headche, unknown_xyz_term",
        VOCAB,
    )
    assert result.matched_ids == [
        "high_fever",
        "fatigue",
        "vomiting",
        "diarrhoea",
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
