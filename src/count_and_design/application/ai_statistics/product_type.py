"""Derive a Node's racking product type from its reviewed Rows.

The table export needs one compact description of the racking pattern a Node
contains.  Offsets are irrelevant, so each Row is the sum of its Racking
Entries and each Entry is ``<string pattern><polarity>``.  A multi-width
pattern is parenthesised to keep the arithmetic readable::

    Entry "3+3 N" + Entry "2S"  ->  (3+3)N+2S

A Node is the ordered sum of its Rows.  Consecutive identical Rows are folded
into a multiplication so the exported value stays short::

    Row1..Row2 = (2N+3S)
    Row3..Row5 = (3+3)N+2S
    -> (2N+3S)*2+((3+3)N+2S)*3

Each term includes its Row count, even for a single Row.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

_WHITESPACE = re.compile(r"\s+")
# Agent3 writes an Entry as "<digits>" or "<digits>+<digits>" followed by an
# optional polarity letter, with an optional separating space ("3 N", "2S").
_ENTRY = re.compile(r"^(?P<pattern>\d+(?:\+\d+)*)(?P<polarity>[A-Za-z]*)$")


def node_product_type(rows: Iterable[Any]) -> str:
    """Return the exported ``product_type`` for one Node's Rows."""

    return _fold_adjacent([row_product_type(row) for row in rows])


def row_product_type(row: Any) -> str:
    """Return one Row's representation as the sum of its Racking Entries."""

    parts = [
        expression
        for entry in _entries(row)
        if (expression := entry_product_type(entry))
    ]
    return "+".join(parts)


def entry_product_type(entry: Any) -> str:
    """Return one Racking Entry's ``<pattern><polarity>`` representation."""

    if isinstance(entry, str):
        text, declared_pattern = entry, ""
    else:
        text = str(getattr(entry, "rackings", "") or "")
        declared_pattern = str(getattr(entry, "string_pattern", "") or "")

    pattern, polarity = _split_rackings(text)
    if declared_pattern:
        # The structured pattern is authoritative after a manual review; the
        # displayed ``rackings`` text still supplies the polarity letter.
        pattern = declared_pattern
    if not pattern:
        return ""
    return f"{_format_pattern(pattern)}{polarity}"


def _entries(row: Any) -> tuple[Any, ...]:
    entries = tuple(getattr(row, "racking_entries", ()) or ())
    if entries:
        return entries
    # Legacy payloads kept only the Entry names on the Row itself.
    names = getattr(row, "rackings", ()) or ()
    if isinstance(names, str):
        return (names,)
    return tuple(names)


def _split_rackings(value: str) -> tuple[str, str]:
    """Split ``"3+3 N"``/``"3+3N"`` into its width pattern and polarity."""

    compact = _WHITESPACE.sub("", value or "")
    if not compact or not any(character.isdigit() for character in compact):
        return "", ""
    match = _ENTRY.fullmatch(compact)
    if match is None:
        # A free-form racking name is not a width pattern; keep it intact
        # rather than inventing a polarity from its last letter.
        return compact, ""
    return match.group("pattern"), match.group("polarity").upper()


def _format_pattern(pattern: str) -> str:
    normalized = _WHITESPACE.sub("", pattern)
    if normalized.startswith("(") and normalized.endswith(")"):
        normalized = normalized[1:-1]
    if "+" in normalized:
        return f"({normalized})"
    return normalized


def _fold_adjacent(expressions: list[str]) -> str:
    parts: list[str] = []
    index = 0
    while index < len(expressions):
        if not expressions[index]:
            # A Row with no entries is a gap, not an invisible member of a
            # repeated group: it must break adjacency rather than be skipped
            # before folding.
            index += 1
            continue
        end = index + 1
        while end < len(expressions) and expressions[end] == expressions[index]:
            end += 1
        count = end - index
        expression = expressions[index]
        parts.append(f"({expression})*{count}")
        index = end
    return "+".join(parts)
