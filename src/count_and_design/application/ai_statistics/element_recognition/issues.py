"""Agent3 issue catalog and its causal vocabulary.

Keep triggering predicates beside the business operation that owns them.
Provider failures remain active until their output is explicitly repaired;
superseded failures are archived in result.raw by issue_review. Result issues
are recalculated after review. Fatal failures continue to use Agent3Error.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ...ai.types import BoundingBox
from .contracts import (
    RecognitionIssue,
    RecognitionIssueLevel,
    RecognitionIssueStage,
)


class IssueCode(Enum):
    UNASSIGNED_TRACKER = "unassigned_tracker"
    UNASSIGNED_BOX = "unassigned_box"
    BOX_PARENT_REVIEW_REQUIRED = "box_parent_review_required"
    OVERLAPPING_BOX_DETECTIONS = "overlapping_box_detections"
    NODE_NAME_NO_MATCH = "node_name_no_match"
    NODE_NAME_UNMATCHED = "node_name_unmatched"
    TABLE_NODE_NOT_DETECTED = "table_node_not_detected"
    MANUAL_NODE_REVIEW_REQUIRED = "manual_node_review_required"
    INV_NAME_AMBIGUOUS = "inv_name_ambiguous"
    INV_NAME_NOT_RECOGNIZED = "inv_name_not_recognized"
    INV_NAME_NOT_IN_AGENT2 = "inv_name_not_in_agent2"
    SINGLE_ROW_BOX_POSITION_AMBIGUOUS = "single_row_box_position_ambiguous"
    TRACKER_LENGTH_OUTLIER = "tracker_length_outlier"
    NODE_ROW_PITCH_OUTLIER = "node_row_pitch_outlier"
    NODE_ROW_POLARITY_INCONSISTENT = "node_row_polarity_inconsistent"
    TRACKER_DETECTION_FAILED = "tracker_detection_failed"
    BOX_DETECTION_FAILED = "box_detection_failed"
    MATCHLINE_DETECTED = "matchline_detected"
    MATCHLINE_DETECTION_FAILED = "matchline_detection_failed"
    OVERLAPPING_NODE_BOXES = "overlapping_node_boxes"
    OVERLAPPING_TRACKER_BOXES = "overlapping_tracker_boxes"
    NODE_STRING_TABLE_FAILED = "node_string_table_failed"
    NODE_NAME_OCR_FAILED = "node_name_ocr_failed"
    DUPLICATE_NODE_NAME = "duplicate_node_name"
    DUPLICATE_INV_NAME = "duplicate_inv_name"
    TRACKER_STRING_BALANCE_FAILED = "tracker_string_balance_failed"
    NODE_HAS_NO_TRACKERS = "node_has_no_trackers"
    NODE_HAS_NO_BOX = "node_has_no_box"
    NODE_HAS_MULTIPLE_BOXES = "node_has_multiple_boxes"
    MIXED_EQUIPMENT_FAMILY = "mixed_equipment_family"
    LYNX_PROVIDER_UNAVAILABLE = "lynx_provider_unavailable"
    CAB_PATH_UNREACHABLE = "cab_path_unreachable"
    CAB_CONNECTIVITY_REVIEW = "cab_connectivity_review"
    PAGE_SCALE_MISSING = "page_scale_missing"
    PAGE_PPI_MISSING = "page_ppi_missing"
    PAGE_SCALE_COORDINATES_MISMATCH = "page_scale_coordinates_mismatch"
    NODE_BOX_UNMATCHED = "node_box_unmatched"
    BOX_NODE_UNMATCHED = "box_node_unmatched"
    CAB_ROW_UNREACHABLE = "cab_row_unreachable"
    CAB_ROWS_FROM_LOCAL_GEOMETRY = "cab_rows_from_local_geometry"
    CAB_SPECIAL_ROW_UNALIGNED = "cab_special_row_unaligned"


# Findings emitted by the Node geometry builder.
NODE_GEOMETRY_ISSUE_CODES = frozenset({
    IssueCode.TRACKER_STRING_BALANCE_FAILED.value,
    IssueCode.NODE_HAS_NO_TRACKERS.value,
    IssueCode.NODE_HAS_NO_BOX.value,
    IssueCode.NODE_HAS_MULTIPLE_BOXES.value,
    IssueCode.SINGLE_ROW_BOX_POSITION_AMBIGUOUS.value,
})


class IssueLifetime(Enum):
    EXECUTION = "execution"
    RESULT = "result"


@dataclass(frozen=True)
class IssueDefinition:
    level: RecognitionIssueLevel
    template: str
    lifetime: IssueLifetime = IssueLifetime.RESULT


_REVIEW = RecognitionIssueLevel.REVIEW_FINDING
_ROOT = RecognitionIssueLevel.ROOT_CAUSE
_EXECUTION = IssueLifetime.EXECUTION


ISSUE_STAGES = MappingProxyType({
    IssueCode.TRACKER_DETECTION_FAILED: RecognitionIssueStage.DETECTION,
    IssueCode.BOX_DETECTION_FAILED: RecognitionIssueStage.DETECTION,
    IssueCode.MATCHLINE_DETECTED: RecognitionIssueStage.DETECTION,
    IssueCode.MATCHLINE_DETECTION_FAILED: RecognitionIssueStage.DETECTION,
    IssueCode.OVERLAPPING_NODE_BOXES: RecognitionIssueStage.DETECTION,
    IssueCode.OVERLAPPING_TRACKER_BOXES: RecognitionIssueStage.DETECTION,
    IssueCode.OVERLAPPING_BOX_DETECTIONS: RecognitionIssueStage.DETECTION,
    IssueCode.NODE_STRING_TABLE_FAILED: RecognitionIssueStage.TABLE,
    IssueCode.NODE_NAME_OCR_FAILED: RecognitionIssueStage.NODE_NAME,
    IssueCode.NODE_NAME_NO_MATCH: RecognitionIssueStage.NODE_NAME,
    IssueCode.NODE_NAME_UNMATCHED: RecognitionIssueStage.NODE_NAME,
    IssueCode.DUPLICATE_NODE_NAME: RecognitionIssueStage.NODE_NAME,
    IssueCode.TABLE_NODE_NOT_DETECTED: RecognitionIssueStage.NODE_NAME,
    IssueCode.INV_NAME_AMBIGUOUS: RecognitionIssueStage.NODE_NAME,
    IssueCode.INV_NAME_NOT_RECOGNIZED: RecognitionIssueStage.NODE_NAME,
    IssueCode.INV_NAME_NOT_IN_AGENT2: RecognitionIssueStage.NODE_NAME,
    IssueCode.UNASSIGNED_TRACKER: RecognitionIssueStage.GEOMETRY,
    IssueCode.UNASSIGNED_BOX: RecognitionIssueStage.GEOMETRY,
    IssueCode.BOX_PARENT_REVIEW_REQUIRED: RecognitionIssueStage.GEOMETRY,
    IssueCode.SINGLE_ROW_BOX_POSITION_AMBIGUOUS: RecognitionIssueStage.GEOMETRY,
    IssueCode.TRACKER_LENGTH_OUTLIER: RecognitionIssueStage.GEOMETRY,
    IssueCode.NODE_ROW_PITCH_OUTLIER: RecognitionIssueStage.GEOMETRY,
    IssueCode.NODE_ROW_POLARITY_INCONSISTENT: RecognitionIssueStage.GEOMETRY,
    IssueCode.TRACKER_STRING_BALANCE_FAILED: RecognitionIssueStage.GEOMETRY,
    IssueCode.NODE_HAS_NO_TRACKERS: RecognitionIssueStage.GEOMETRY,
    IssueCode.NODE_HAS_NO_BOX: RecognitionIssueStage.GEOMETRY,
    IssueCode.NODE_HAS_MULTIPLE_BOXES: RecognitionIssueStage.GEOMETRY,
    IssueCode.LYNX_PROVIDER_UNAVAILABLE: RecognitionIssueStage.LYNX_INPUT,
    IssueCode.NODE_BOX_UNMATCHED: RecognitionIssueStage.LYNX_RELATION,
    IssueCode.BOX_NODE_UNMATCHED: RecognitionIssueStage.LYNX_RELATION,
    IssueCode.CAB_PATH_UNREACHABLE: RecognitionIssueStage.CAB_GEOMETRY,
    IssueCode.CAB_CONNECTIVITY_REVIEW: RecognitionIssueStage.CAB_GEOMETRY,
    IssueCode.CAB_ROW_UNREACHABLE: RecognitionIssueStage.CAB_GEOMETRY,
    IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY: RecognitionIssueStage.CAB_GEOMETRY,
    IssueCode.CAB_SPECIAL_ROW_UNALIGNED: RecognitionIssueStage.CAB_GEOMETRY,
    IssueCode.PAGE_SCALE_MISSING: RecognitionIssueStage.SCALE,
    IssueCode.PAGE_PPI_MISSING: RecognitionIssueStage.SCALE,
    IssueCode.PAGE_SCALE_COORDINATES_MISMATCH: RecognitionIssueStage.SCALE,
    IssueCode.DUPLICATE_INV_NAME: RecognitionIssueStage.PROJECT,
    IssueCode.MIXED_EQUIPMENT_FAMILY: RecognitionIssueStage.PROJECT,
    IssueCode.MANUAL_NODE_REVIEW_REQUIRED: RecognitionIssueStage.MANUAL,
})

# Templates document each observation. Callers supply context, never a level.
ISSUE_DEFINITIONS = MappingProxyType(
    {
        IssueCode.MATCHLINE_DETECTED: IssueDefinition(
            _ROOT, "Page {page} has detected Matchlines that may split Nodes and Trackers and cause many recognition errors. Count this page manually. AI-assisted review and correction may consume a large number of tokens. Ask the user to confirm before continuing with this page."
        ),
        IssueCode.MATCHLINE_DETECTION_FAILED: IssueDefinition(
            _ROOT, "Matchline detection failed: {detail}", _EXECUTION
        ),
        IssueCode.NODE_ROW_POLARITY_INCONSISTENT: IssueDefinition(
            _REVIEW, "{name} has mixed P/N row polarities ({rows}) although its Trackers are all on the same end of the Box. Review installation direction, Box position and Tracker ownership against the original drawing before confirming Agent3."
        ),
        IssueCode.LYNX_PROVIDER_UNAVAILABLE: IssueDefinition(_ROOT, "LYNX page inputs are incomplete: {detail}", _EXECUTION),
        IssueCode.CAB_PATH_UNREACHABLE: IssueDefinition(_REVIEW, "No connected CAB path joins {name} to its associated Box."),
        IssueCode.CAB_CONNECTIVITY_REVIEW: IssueDefinition(
            _REVIEW, "Review CAB routes for {count} Nodes and check Node–Box assignments ({box_count} unmatched Boxes)."
        ),
        IssueCode.PAGE_SCALE_MISSING: IssueDefinition(_REVIEW, "Page {page} has no valid physical scale; CAB lengths are unknown."),
        IssueCode.PAGE_PPI_MISSING: IssueDefinition(
            _REVIEW,
            "Page {page} has no PDF page size; feet per inch cannot be calculated. CAB lengths are still measured, but the Agent4 export will fail.",
        ),
        IssueCode.PAGE_SCALE_COORDINATES_MISMATCH: IssueDefinition(_ROOT, "Page {page} scale or provider coordinates do not match the rendered page."),
        IssueCode.NODE_BOX_UNMATCHED: IssueDefinition(_REVIEW, "No unique Box was matched to {name}; review the Node-Box relation."),
        IssueCode.BOX_NODE_UNMATCHED: IssueDefinition(_REVIEW, "Box {name} has no matched Node."),
        IssueCode.CAB_ROW_UNREACHABLE: IssueDefinition(_REVIEW, "Racking Entries cannot be generated for Row {row} of {name}; review the CAB position, Tracker classification and polarity evidence."),
        IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY: IssueDefinition(_REVIEW, "Review the Racking Entries estimated for {name} from local CAB geometry. The CAB route to the Box is unverified."),
        IssueCode.CAB_SPECIAL_ROW_UNALIGNED: IssueDefinition(_REVIEW, "The CAB transition for {name} cannot be aligned to a unique Special Row. Review the CAB and Row positions."),
        IssueCode.UNASSIGNED_TRACKER: IssueDefinition(
            _REVIEW, "Tracker center is outside every detected Node."
        ),
        IssueCode.UNASSIGNED_BOX: IssueDefinition(
            _REVIEW, "Box has no valid Node parent on this page."
        ),
        IssueCode.BOX_PARENT_REVIEW_REQUIRED: IssueDefinition(
            _REVIEW, "Box is outside its assigned Node {name}; verify the parent against the original drawing."
        ),
        IssueCode.OVERLAPPING_BOX_DETECTIONS: IssueDefinition(
            _REVIEW, "Box detections {pair_labels} overlap above {threshold:.0%} IoU (maximum {max_iou:.1%}); inspect for duplicate symbols."
        ),
        IssueCode.NODE_NAME_NO_MATCH: IssueDefinition(
            _ROOT,
            "The Node reader returned no matching name; the Node keeps the placeholder name '{name}' for manual review.",
        ),
        IssueCode.NODE_NAME_UNMATCHED: IssueDefinition(
            _REVIEW, "Could not match the final Node name to the string table: {name}"
        ),
        IssueCode.TABLE_NODE_NOT_DETECTED: IssueDefinition(
            _REVIEW,
            "String table lists '{name}', but no recognized Node matches it. Possible missed/occluded Node or table/name error; locate in original drawing or retain for manual review.",
        ),
        IssueCode.MANUAL_NODE_REVIEW_REQUIRED: IssueDefinition(
            _REVIEW, "Node candidate '{name}' needs manual confirmation: {detail}",
        ),
        IssueCode.INV_NAME_AMBIGUOUS: IssueDefinition(
            _REVIEW, "Node-name INV candidates have no unique majority: {candidates}"
        ),
        IssueCode.INV_NAME_NOT_RECOGNIZED: IssueDefinition(
            _REVIEW,
            "No Node name contained an INV prefix before CBX/LBD, and none carried an Agent2 INV; the page remains under an unnamed INV.",
        ),
        IssueCode.INV_NAME_NOT_IN_AGENT2: IssueDefinition(
            _REVIEW,
            "Recognized INV '{inferred}' is absent from Agent2's INV list: {expected_text}.",
        ),
        IssueCode.SINGLE_ROW_BOX_POSITION_AMBIGUOUS: IssueDefinition(
            _REVIEW,
            "Box position for {name} cannot be measured from a single Row; Row1 is used and requires review.",
        ),
        IssueCode.TRACKER_LENGTH_OUTLIER: IssueDefinition(
            _REVIEW,
            "Node {name} has {count} Tracker length outlier(s). The largest deviation from the expected length is {max_deviation:.0%}. Review the highlighted detections.",
        ),
        IssueCode.NODE_ROW_PITCH_OUTLIER: IssueDefinition(
            _REVIEW,
            "Node {name} row pitch {measured:.1f}px deviates {deviation:.0%} from the median row pitch {expected_pitch:.1f}px in INV {inv_name}; review the detection.",
        ),
        IssueCode.NODE_HAS_MULTIPLE_BOXES: IssueDefinition(
            _REVIEW, "Multiple Boxes were assigned to {name}; the nearest is used."
        ),
        IssueCode.TRACKER_DETECTION_FAILED: IssueDefinition(
            _ROOT, "{detail}", _EXECUTION
        ),
        IssueCode.BOX_DETECTION_FAILED: IssueDefinition(_ROOT, "{detail}", _EXECUTION),
        IssueCode.OVERLAPPING_NODE_BOXES: IssueDefinition(
            _REVIEW,
            "Node box {node_id} overlaps {peers} above {threshold:.0%} IoU (maximum {max_iou:.1%}).",
        ),
        IssueCode.OVERLAPPING_TRACKER_BOXES: IssueDefinition(
            _REVIEW,
            "Tracker boxes {pair_labels} overlap above {threshold:.0%} IoU (maximum {max_iou:.1%}); review {target} {target_id}.",
        ),
        IssueCode.NODE_STRING_TABLE_FAILED: IssueDefinition(
            _ROOT, "{detail}", _EXECUTION
        ),
        IssueCode.NODE_NAME_OCR_FAILED: IssueDefinition(_ROOT, "{detail}", _EXECUTION),
        IssueCode.DUPLICATE_NODE_NAME: IssueDefinition(
            _REVIEW,
            "Final Node name '{name}' is used by multiple detected Nodes after review.",
        ),
        IssueCode.DUPLICATE_INV_NAME: IssueDefinition(
            _REVIEW,
            "INV name {name} is shared by Array Layout pages {pages}; each page remains separate. Review the INV names.",
        ),
        IssueCode.TRACKER_STRING_BALANCE_FAILED: IssueDefinition(
            _REVIEW,
            "Tracker lengths cannot balance OCR string count {ocr_count} for {name}.",
        ),
        IssueCode.NODE_HAS_NO_TRACKERS: IssueDefinition(
            _REVIEW, "No Tracker was assigned to {name}."
        ),
        IssueCode.NODE_HAS_NO_BOX: IssueDefinition(
            _REVIEW, "No Box was assigned to {name}."
        ),
        IssueCode.MIXED_EQUIPMENT_FAMILY: IssueDefinition(
            _REVIEW, "Array Layout pages disagree on CBX/LBD equipment family."
        ),
    }
)


def create_issue(
    code: IssueCode,
    *,
    page_number: int | None = None,
    entity_id: str = "",
    bbox: BoundingBox | None = None,
    **parameters: object,
) -> RecognitionIssue:
    """Build a catalogued issue; missing codes/format parameters fail loudly."""

    definition = ISSUE_DEFINITIONS[code]
    return RecognitionIssue(
        code=code.value,
        message=definition.template.format(**parameters),
        stage=ISSUE_STAGES[code],
        level=definition.level,
        page_number=page_number,
        entity_id=entity_id,
        bbox=bbox,
        params=dict(parameters),
    )


def format_issue_message(
    issue: RecognitionIssue,
    translate: Callable[[str, str], str],
) -> str:
    """Translate at display time; keep worker results and debug text stable.

    Missing translations and incomplete templates retain the original message.
    Do not format the raw fallback: provider details may
    contain braces or JSON. Plain dictionaries remain process-pickleable.
    """

    prefix = "ai_statistics.element_recognition.issue"
    template = translate(f"{prefix}.{issue.code}", "")
    if not template:
        return issue.message
    parameters = dict(issue.params)
    if issue.code == IssueCode.OVERLAPPING_TRACKER_BOXES.value:
        target = parameters.get("target")
        if target == "unassigned Tracker":
            parameters["target"] = translate(
                f"{prefix}.value.unassigned_tracker",
                "unassigned Tracker",
            )
    if parameters.get("expected_text") == "<empty>":
        parameters["expected_text"] = translate(f"{prefix}.value.empty", "<empty>")
    try:
        return template.format(**parameters)
    except (KeyError, ValueError, IndexError, TypeError):
        return issue.message


def is_execution_issue(issue: RecognitionIssue) -> bool:
    if issue.code == "node_name_review_failed":
        return True
    try:
        code = IssueCode(issue.code)
    except ValueError:
        return False
    return ISSUE_DEFINITIONS[code].lifetime == IssueLifetime.EXECUTION
