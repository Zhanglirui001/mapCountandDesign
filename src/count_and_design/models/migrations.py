"""Lossless field migration for project saves and version-history snapshots."""

from collections.abc import Mapping


def migrate_node_data(data: Mapping) -> dict:
    result = dict(data)
    for old, new in (
        ("box_position", "special_row"),
        ("cluster_length", "total_cab_length"),
    ):
        if new not in result and old in result:
            result[new] = result[old]
        result.pop(old, None)
    return result
