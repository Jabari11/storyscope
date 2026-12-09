"""Inspect assignments without discarding raw values or hiding fuzzy matches.

Canonical label matching uses the existing classifier encoder. This module
records data quality, not whether an assignment is justified by story text.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from storyscope.utils.feature_encoder import _best_match


STATUSES = (
    "valid", "normalized", "missing", "not_applicable",
    "unrecognized", "partially_recognized", "invalid",
)


def json_value(value: Any) -> Any:
    """Convert a raw cell to JSON while leaving the source DataFrame intact."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if value is None or value is pd.NA or bool(pd.isna(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class Assignment:
    raw: Any
    canonical: str | tuple[str, ...] | None
    status: str
    unrecognized: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "raw": json_value(self.raw),
            "canonical": json_value(self.canonical),
            "status": self.status,
            "unrecognized": list(self.unrecognized),
            "issues": list(self.issues),
        }


def normalize_assignment(raw: Any, definition: dict) -> Assignment:
    """Return a canonical assignment plus an explicit status.

    Multi-select values are deduplicated and ordered by the taxonomy. Unknown
    selections remain visible, including when other selections were recognized.
    Empty multi-select selections are distinct from missing cells. Blank scalar
    answers and malformed containers are invalid rather than guessed.
    """
    multi = definition["type"] == "multi_select"
    allowed = tuple(str(value) for value in definition["values"])
    sequence = isinstance(raw, (list, tuple, np.ndarray))
    if not sequence and (raw is None or raw is pd.NA or bool(pd.isna(raw))):
        return Assignment(raw, None, "missing")
    if isinstance(raw, dict) or (sequence and not multi):
        return Assignment(raw, None, "invalid", issues=("invalid_container",))
    if sequence:
        if any(isinstance(item, (list, tuple, dict, np.ndarray)) or json_value(item) is None
               for item in raw):
            return Assignment(raw, None, "invalid", issues=("invalid_selection",))
        parts = [str(item) for item in raw]
    else:
        text = str(raw)
        parts = text.split("|") if multi else [text]

    if parts == ["n/a"]:
        issues = () if definition.get("condition") else ("not_applicable_without_condition",)
        return Assignment(raw, "n/a", "not_applicable", issues=issues)
    if not multi and not parts[0].strip():
        return Assignment(raw, None, "invalid", issues=("blank_scalar",))

    issues = []
    if "n/a" in parts:
        issues.append("mixed_not_applicable")
    if multi and len(parts) > 1 and "" in parts:
        issues.append("empty_selection_token")
    if multi and any(not part.strip() for part in parts if part):
        issues.append("blank_selection")
    tokens = [part for part in parts if part and part != "n/a"]
    recognized = set()
    unknown = []
    fuzzy = False
    for token in tokens:
        # The legacy matcher maps an empty normalized string onto the first
        # value. Do not silently interpret whitespace as a real selection.
        if not token.strip():
            unknown.append(token)
            continue
        match = token if token in allowed else _best_match(token, list(allowed))
        if match in allowed:
            recognized.add(match)
            fuzzy |= token != match
        else:
            unknown.append(token)

    canonical = tuple(value for value in allowed if value in recognized)
    if fuzzy:
        issues.append("legacy_fuzzy_match")
    if multi and len(tokens) != len(set(tokens)):
        issues.append("duplicate_selection")
    if unknown:
        status = "partially_recognized" if canonical else "unrecognized"
    elif issues:
        status = "normalized"
    else:
        status = "valid"
    if "mixed_not_applicable" in issues:
        status = "invalid"
    if not multi:
        return Assignment(raw, canonical[0] if canonical else None, status,
                          tuple(unknown), tuple(issues))
    return Assignment(raw, canonical, status, tuple(unknown), tuple(issues))
