"""Normalize the OPEN AIR cable size read from an LBD schedule."""

from __future__ import annotations

import re


_SIZE = r"(?P<size>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
_MCM_SIZE = re.compile(rf"(?<![\d.,/+\-]){_SIZE}\s*(?:MCM|KCMIL)\b", re.IGNORECASE)
_BARE_SIZE = re.compile(_SIZE)


def normalize_cable_type(value: object) -> str:
    """Return a cable size such as ``500MCM``, or blank if unreadable."""
    if not isinstance(value, (str, int, float)):
        return ""
    text = str(value).strip()
    match = _MCM_SIZE.search(text) or _BARE_SIZE.fullmatch(text)
    if match is None:
        return ""
    whole, _, fraction = match.group("size").replace(",", "").partition(".")
    size = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    if fraction:
        size += "." + fraction
    return f"{size}MCM" if size != "0" else ""
