"""Optional Anthropic plain-language summary service (disabled by default)."""

from __future__ import annotations

import json
import logging

from healthtrack.config import Settings
from healthtrack.schemas import AISummary, ConditionPrediction
from healthtrack.services.predictor import DISCLAIMER_TEXT

logger = logging.getLogger(__name__)


def generate_plain_language_summary(
    conditions: list[ConditionPrediction],
    settings: Settings,
) -> AISummary | None:
    """Optionally summarize model output via Anthropic with a 5s timeout; fail silently."""
    if not settings.enable_ai_summary or not settings.anthropic_api_key.strip():
        return None

    try:
        import anthropic
    except ImportError:
        logger.warning("Anthropic SDK not installed; skipping optional AI summary")
        return None

    top_lines = []
    for c in conditions[:3]:
        reasons = ", ".join(c.explanation) or "general match"
        top_lines.append(f"- {c.name} ({round(c.confidence * 100, 1)}%): {reasons}")
    prompt = (
        "Summarize ONLY the following machine-learning output for a patient in plain language. "
        "Do NOT add any new diagnoses or medical claims. Return strict JSON with keys "
        '"overview" (2 sentences) and "questions_for_doctor" (list of 3 short questions).\n\n'
        + "\n".join(top_lines)
    )

    try:
        client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=5.0,
        )
        message = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = "".join(
            getattr(block, "text", "") for block in getattr(message, "content", [])
        ).strip()
        parsed = json.loads(raw_text)
        overview = str(parsed["overview"]).strip()
        questions = [
            str(q).strip() for q in parsed.get("questions_for_doctor", []) if str(q).strip()
        ]
        if not overview:
            return None
        return AISummary(
            overview=overview,
            questions_for_doctor=questions[:4],
            disclaimer=DISCLAIMER_TEXT,
        )
    except Exception:
        logger.warning("Optional AI summary skipped due to provider or parsing error")
        return None
