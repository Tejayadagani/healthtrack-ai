"""Tests for the optional Anthropic plain-language summary service."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from healthtrack.config import Settings
from healthtrack.schemas import ConditionPrediction
from healthtrack.services.predictor import DISCLAIMER_TEXT
from healthtrack.services.summary import generate_plain_language_summary

SAMPLE_CONDITIONS = [
    ConditionPrediction(name="Fungal infection", confidence=0.91, explanation=["Itching"]),
    ConditionPrediction(name="Allergy", confidence=0.04, explanation=[]),
    ConditionPrediction(name="Acne", confidence=0.02, explanation=[]),
]


def test_summary_skipped_when_disabled_or_missing_key() -> None:
    disabled = Settings(enable_ai_summary=False, anthropic_api_key="sk-test")
    assert generate_plain_language_summary(SAMPLE_CONDITIONS, disabled) is None

    no_key = Settings(enable_ai_summary=True, anthropic_api_key="")
    assert generate_plain_language_summary(SAMPLE_CONDITIONS, no_key) is None


def test_summary_returns_structured_output_with_mocked_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_module = ModuleType("anthropic")

    class FakeMessages:
        def create(self, **_kwargs: object) -> object:
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=(
                            '{"overview": "Your symptoms align most with Fungal infection.", '
                            '"questions_for_doctor": ["Could this be a fungal skin infection?"]}'
                        )
                    )
                ]
            )

    class FakeAnthropic:
        def __init__(self, **_kwargs: object) -> None:
            self.messages = FakeMessages()

    fake_module.Anthropic = FakeAnthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    cfg = Settings(enable_ai_summary=True, anthropic_api_key="sk-test-key")
    summary = generate_plain_language_summary(SAMPLE_CONDITIONS, cfg)
    assert summary is not None
    assert "Fungal infection" in summary.overview
    assert summary.questions_for_doctor == ["Could this be a fungal skin infection?"]
    assert summary.disclaimer == DISCLAIMER_TEXT


def test_summary_fails_silently_on_sdk_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = ModuleType("anthropic")

    class BrokenAnthropic:
        def __init__(self, **_kwargs: object) -> None:
            raise TimeoutError("timed out after 5s")

    fake_module.Anthropic = BrokenAnthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    cfg = Settings(enable_ai_summary=True, anthropic_api_key="sk-test-key")
    assert generate_plain_language_summary(SAMPLE_CONDITIONS, cfg) is None
