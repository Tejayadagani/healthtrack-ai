"""Simple feature-weight explanation for predicted conditions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def explain_condition(
    class_index: int,
    matched_symptom_ids: list[str],
    feature_weights: NDArray[np.float64],
    symptom_to_index: dict[str, int],
    symptom_display_map: dict[str, str],
    limit: int = 5,
) -> list[str]:
    """Return entered symptom display names that most positively support the predicted class."""
    scored: list[tuple[float, str]] = []
    for sid in matched_symptom_ids:
        feat_idx = symptom_to_index.get(sid)
        if feat_idx is None:
            continue
        weight = float(feature_weights[class_index, feat_idx])
        if weight > 0.0:
            scored.append((weight, symptom_display_map.get(sid, sid)))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [label for _, label in scored[:limit]]
