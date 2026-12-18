"""Shared import requirements for MCP clients and the GUI bridge."""

from ...ai_statistics.models import EOR_OPTIONS, PROJECT_TYPE_OPTIONS


def drawing_context_input(project_type="", eor=""):
    """Describe missing or invalid drawing metadata."""
    choices = {"project_type": PROJECT_TYPE_OPTIONS, "eor": EOR_OPTIONS}
    labels = {"project_type": "Project Type", "eor": "EOR"}
    supplied = {"project_type": project_type, "eor": eor}
    missing = [name for name, options in choices.items() if supplied[name] not in options]
    if not missing:
        return None
    return {
        "kind": "drawing_context", "stage": "import_pdf",
        "fields": [{"field": name, "label": labels[name], "widget": "select", "required": True,
                    "options": list(choices[name])} for name in missing],
        "provided_values": {name: supplied[name] for name in choices if name not in missing},
        "json_schema": {
            "type": "object",
            "properties": {name: {"type": "string", "title": labels[name], "enum": list(choices[name])}
                           for name in missing},
            "required": missing, "additionalProperties": False,
        },
        "ui_schema": {name: {"ui:widget": "select"} for name in missing},
        "message": (
            "Supply project_type and eor using the listed values. Reuse valid values already "
            "supplied for this drawing and fill missing fields from its project records or "
            "drawing evidence. For an imported drawing use preview_project_context and "
            "apply_corrections to update metadata in place."
        ),
    }


def import_input_response(required):
    return {"status": "requires_user_input", "imported": False, "required_user_input": required}
