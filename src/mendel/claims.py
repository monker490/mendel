from __future__ import annotations

import re

_QUOTED_RE = re.compile(r'"([^"]+)"|“([^”]+)”|\'([^\']+)\'')
_NUMBER_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")


def named_details(text: str) -> list[str]:
    """Quoted markings and numbers that a caption claims are on the object."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_RE.finditer(text or ""):
        value = next((group for group in match.groups() if group), "").strip()
        if value and value not in seen:
            seen.add(value)
            found.append(value)
    for match in _NUMBER_RE.finditer(text or ""):
        value = match.group(0)
        if value not in seen:
            seen.add(value)
            found.append(value)
    return found


def detail_in_text(detail: str, text: str) -> bool:
    """True when `detail` appears in `text`. Digit strings do not match a longer number."""
    if not detail:
        return False
    haystack = text or ""
    if re.fullmatch(r"\d+(?:\.\d+)?", detail):
        return re.search(rf"(?<![\d.]){re.escape(detail)}(?![\d.])", haystack) is not None
    return detail in haystack
