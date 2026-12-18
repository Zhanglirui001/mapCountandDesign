"""Node label (name) recognition utilities for Agent3 (Element Recognition)."""

from __future__ import annotations

from .recognizer import (
    NodeNameRecognizer,
    _clean_node_name_completion,
    _collect_node_crop_text,
    _equipment_signature,
    _extract_equipment_name,
    _extract_inv_prefix,
    _inv_prefix_after_token,
    _is_no_match_completion,
    _match_table_name,
    _node_name_prompt,
    _node_ocr_raw,
    _normalize_name,
    _ocr_text_quality,
    _one_edit_apart,
    _reading_sort_key,
    _service_ocr_confidence,
    _signature_matches,
    _signatures_equal,
)
from .systemone_reader import NODE_NAME_PROVIDERS, NodeNameDecision, SystemOneNodeNameReader, node_name_provider, normalize_node_name_provider

__all__ = [
    "NodeNameRecognizer",
    "NODE_NAME_PROVIDERS",
    "NodeNameDecision",
    "SystemOneNodeNameReader",
    "node_name_provider",
    "normalize_node_name_provider",
    "_clean_node_name_completion",
    "_collect_node_crop_text",
    "_equipment_signature",
    "_extract_equipment_name",
    "_extract_inv_prefix",
    "_inv_prefix_after_token",
    "_is_no_match_completion",
    "_match_table_name",
    "_node_name_prompt",
    "_node_ocr_raw",
    "_normalize_name",
    "_ocr_text_quality",
    "_one_edit_apart",
    "_reading_sort_key",
    "_service_ocr_confidence",
    "_signature_matches",
    "_signatures_equal",
]
