"""Demo Agent4 state for LYNX Plus Cluster UI testing (skip Agent1–3)."""

from __future__ import annotations

from ..models import ReviewedTree, ValidationReport
from .lynx_plus_layout_mock import (
    sample_lynx_plus_demo_agent2_validation_payload,
    sample_lynx_plus_demo_reviewed_tree,
)
from .service import Agent4ValidationService, reviewed_tree_to_validation_payload


def build_demo_reviewed_tree_with_lynx_layout() -> ReviewedTree:
    return sample_lynx_plus_demo_reviewed_tree()


def build_lynx_plus_agent4_demo_report() -> ValidationReport:
    tree = sample_lynx_plus_demo_reviewed_tree()
    return Agent4ValidationService().validate(
        sample_lynx_plus_demo_agent2_validation_payload(),
        reviewed_tree_to_validation_payload(tree),
    )
