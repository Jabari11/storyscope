"""Conservative statistical decoding, independent of classifier encoding.

Only exact labels, unique case/whitespace equivalents, and unique numeric
shorthand are accepted by the default policy. Legacy guesses remain proposals.
"""

from dataclasses import dataclass
import re
import unicodedata

import pandas as pd

from storyscope.research.normalization import normalize_assignment


QUALITY_STATUSES = ("valid", "normalized", "missing", "not_applicable", "unrecognized",
                    "partially_recognized", "invalid")


def formatting(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().casefold().split())


def numeric_value(label: str) -> float | None:
    match = re.match(r"^(-?\d+(?:\.\d+)?)(?:$|[_\s:(])", str(label))
    return float(match[1]) if match else None


@dataclass(frozen=True)
class Decoded:
    values: tuple[str, ...]
    status: str
    methods: tuple[str, ...]
    unknown: tuple[str, ...]
    proposals: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return self.status in {"valid", "normalized"}


def decode(raw, definition: dict, policy: str = "strict") -> Decoded:
    if policy not in {"strict", "legacy"}:
        raise ValueError("Policy must be strict or legacy")
    if isinstance(raw,dict):
        return Decoded((),"invalid",(),(),())
    if raw is None or raw is pd.NA or (not isinstance(raw, (list, tuple)) and bool(pd.isna(raw))):
        return Decoded((), "missing", (), (), ())
    multi = definition["type"] == "multi_select"
    if isinstance(raw, (list, tuple)):
        if not multi or any(not isinstance(value, (str, int, float)) for value in raw):
            return Decoded((), "invalid", (), (), ())
        parts = [str(value) for value in raw]
    else:
        parts = str(raw).split("|") if multi else [str(raw)]
    if parts == ["n/a"]:
        return Decoded((), "not_applicable", (), (), ())
    if "n/a" in parts or (not multi and not parts[0].strip()):
        return Decoded((), "invalid", (), (), ())
    allowed = tuple(str(value) for value in definition["values"])
    values, methods, unknown, proposals = set(), [], [], []
    for token in parts:
        if token == "" and multi:
            continue
        if token in allowed:
            matched, method = token, "exact"
        else:
            equivalent = [label for label in allowed if formatting(token) == formatting(label)]
            numeric = []
            if definition["type"] in {"ordinal", "scale"} and re.fullmatch(r"-?\d+(?:\.0+)?", token.strip()):
                numeric = [label for label in allowed if numeric_value(label) == float(token)]
            if len(equivalent) == 1:
                matched, method = equivalent[0], "format_equivalent"
            elif len(numeric) == 1:
                matched, method = numeric[0], "numeric_shorthand"
            else:
                legacy = normalize_assignment(token, definition)
                candidate = legacy.canonical
                candidates = candidate if isinstance(candidate, tuple) else ((candidate,) if candidate else ())
                candidates = tuple(value for value in candidates if value in allowed)
                proposals.extend(candidates)
                if policy == "legacy" and len(candidates) == 1 and token.strip():
                    matched, method = candidates[0], "ambiguous_fuzzy"
                else:
                    unknown.append(token)
                    if candidates:
                        methods.append("ambiguous_fuzzy_rejected")
                    continue
        values.add(matched)
        methods.append(method)
    if unknown:
        status = "partially_recognized" if values else "unrecognized"
    else:
        status = "normalized" if any(method != "exact" for method in methods) else "valid"
    return Decoded(tuple(value for value in allowed if value in values), status,
                   tuple(sorted(set(methods))), tuple(unknown), tuple(sorted(set(proposals))))
