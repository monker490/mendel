from __future__ import annotations

import re

# Double quotes only. Apostrophes in words such as chair's are not quotation marks.
_QUOTED_RE = re.compile(r'"([^"]+)"|“([^”]+)”')
_NUMBER_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
_ORDINAL_SUFFIX_RE = re.compile(r"(?:st|nd|rd|th)\b", re.IGNORECASE)
_CENTURY_AFTER_RE = re.compile(
    r"^\s*(?:or\s+\d+(?:st|nd|rd|th)?\s+)?-?\s*century\b",
    re.IGNORECASE,
)


def _is_century_number(text: str, start: int, end: int) -> bool:
    """True for century dates such as 18, 19th, or 18th-century."""
    after = text[end:]
    if _ORDINAL_SUFFIX_RE.match(after):
        return True
    if _CENTURY_AFTER_RE.match(after):
        return True
    before = text[:start]
    # "18th or 19 century" / "18 or 19th century": the first number is a century too.
    if re.search(r"(?:st|nd|rd|th)?\s+or\s+$", before, re.IGNORECASE):
        rest = text[end:]
        if _ORDINAL_SUFFIX_RE.match(rest) or _CENTURY_AFTER_RE.match(rest):
            return True
        if re.match(r"\s*century\b", rest, re.IGNORECASE):
            return True
    return False


def named_details(text: str) -> list[str]:
    """Quoted markings and object numbers. Apostrophes and century dates are ignored."""
    found: list[str] = []
    seen: set[str] = set()
    haystack = text or ""
    for match in _QUOTED_RE.finditer(haystack):
        value = next((group for group in match.groups() if group), "").strip()
        if value and value not in seen:
            seen.add(value)
            found.append(value)
    for match in _NUMBER_RE.finditer(haystack):
        value = match.group(0)
        if value in seen:
            continue
        if _is_century_number(haystack, match.start(), match.end()):
            continue
        seen.add(value)
        found.append(value)
    return found


def detail_in_text(detail: str, text: str) -> bool:
    """True when `detail` appears in `text`. Digit strings do not match a longer number.

    CLIP decoding often inserts spaces between digits, so `45` also matches `4 5`.
    """
    if not detail:
        return False
    haystack = text or ""
    if re.fullmatch(r"\d+(?:\.\d+)?", detail):
        if re.search(rf"(?<![\d.]){re.escape(detail)}(?![\d.])", haystack) is not None:
            return True
        spaced = r"\s*".join(re.escape(char) for char in detail)
        return re.search(rf"(?<![\d.]){spaced}(?![\d.])", haystack) is not None
    return detail in haystack
