"""Compact presentation of concurrent Agent3 activities."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from html import escape
import re

from .....i18n import tr
from .....application.ai_statistics.models import AIStatisticsActiveTask, AIStatisticsProgressStep


_ALIASES = {"cab_tile": "cab_detection", "node_ocr": "qwen_node_names"}
_ORDER = {
    step: index for index, step in enumerate((
        "cab_detection", "lynx_regions", "scale_recognition", "table_recognition",
        "qwen_node_names", "tracker_detection", "box_detection",
        "rendering", "preparing", "cluster_previews", "geometry", "lynx_geometry", "finalizing",
    ))
}

# Relative display weights. Local preparation and cached detections typically
# finish early. LYNX timings show that CAB tiles can keep running after every
# common page stage has settled. Keep each profile fixed throughout the run.
_PAGE_STAGE_WEIGHTS = {
    "rendering": 8, "preparing": 4, "tracker_detection": 8, "box_detection": 5,
    "table_recognition": 40, "qwen_node_names": 25, "geometry": 7, "finalizing": 3,
}
_LYNX_STAGE_WEIGHTS = {
    "rendering": 3, "preparing": 2, "tracker_detection": 2, "table_recognition": 10,
    "qwen_node_names": 5, "geometry": 1, "scale_recognition": 8, "lynx_regions": 10,
    "cab_detection": 55, "lynx_geometry": 2, "finalizing": 2,
}


def agent3_progress_percent(
    steps: Sequence[AIStatisticsProgressStep], tasks: Sequence[AIStatisticsActiveTask],
) -> int:
    weights = _LYNX_STAGE_WEIGHTS if any(step.key == "cab_detection" for step in steps) else _PAGE_STAGE_WEIGHTS
    partial = defaultdict(float)
    for task in tasks:
        partial[task.step] += task.fraction

    completed = total = 0.0
    for step in steps:
        weight = weights.get(step.key, 0)
        if weight and step.total:
            completed += weight * min(step.total, step.completed + partial[step.key]) / step.total
            total += weight
    return int(100 * completed / total) if total else 0


def activity_group(step: str) -> str:
    return _ALIASES.get(step, step)


def ordered_activity_groups(steps: Iterable[str]) -> list[str]:
    return sorted({activity_group(step) for step in steps},
                  key=lambda step: (_ORDER.get(step, len(_ORDER)), step))


def _pages(tasks: Sequence[AIStatisticsActiveTask]) -> str:
    pages = sorted({task.page_number for task in tasks if task.page_number is not None})
    ranges = []
    for page in pages:
        if ranges and page == ranges[-1][-1] + 1:
            ranges[-1].append(page)
        else:
            ranges.append([page])
    visible = ranges[:4]
    text = ", ".join(str(row[0]) if len(row) == 1 else f"{row[0]}–{row[-1]}" for row in visible)
    if text:
        key = "page" if len(pages) == 1 else "pages"
        template = "Page {page}" if len(pages) == 1 else "Pages {page}"
        text = tr(f"ai_statistics.agent3_progress.{key}", template).format(page=text)
        hidden = len(pages) - sum(len(row) for row in visible)
        if hidden:
            text += tr("ai_statistics.agent3_progress.more_pages", " (+{count})").format(count=hidden)
    if not pages or any(task.page_number is None for task in tasks):
        overall = tr("ai_statistics.agent3_progress.overall", "Overall task")
        text = f"{text}, {overall}" if text else overall
    return text


def _details(group: str, tasks: Sequence[AIStatisticsActiveTask], active: Sequence[AIStatisticsActiveTask]) -> str:
    if group == "cab_detection":
        parents = [task for task in tasks if task.step == "cab_detection"]
        progress = [re.match(r"(\d+)/(\d+) tiles;", task.detail) for task in parents]
        progress = [match for match in progress if match]
        if progress:
            if len(progress) < len(parents):
                return tr("ai_statistics.agent3_progress.tiles_completed", "{done} tiles completed").format(
                    done=sum(int(match[1]) for match in progress))
            return tr("ai_statistics.agent3_progress.tiles", "Tiles {done}/{total}").format(
                done=sum(int(match[1]) for match in progress),
                total=sum(int(match[2]) for match in progress))
    counts = Counter()
    for task in active:
        detail = re.sub(r"^Node \d+:\s*", "", task.detail).strip()
        if detail == "Waiting for provider quota":
            detail = tr("ai_statistics.agent3_progress.waiting_quota", "Waiting for quota")
        elif detail == "Calling provider":
            detail = tr("ai_statistics.agent3_progress.calling_provider", "Calling provider")
        elif not detail or (group == "cab_detection" and task.step == "cab_tile"):
            detail = tr("ai_statistics.agent3_progress.processing", "Processing")
        counts[detail] += 1
    summaries = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    parts = [(detail if len(detail) <= 72 else detail[:71] + "…")
             + (f"\N{NO-BREAK SPACE}×{count}" if count > 1 else "") for detail, count in summaries[:2]]
    hidden = sum(count for _, count in summaries[2:])
    if hidden:
        parts.append(tr("ai_statistics.agent3_progress.more_details", "+{count} other").format(count=hidden))
    return " · ".join(parts)


def progress_tooltip(tasks: Iterable[AIStatisticsActiveTask], labels: Mapping[str, str], current_step: str) -> str:
    """Bound tooltip height by stage types, even with hundreds of requests."""
    title = escape(tr("ai_statistics.agent3_progress.tooltip_title", "Currently processing"))
    groups = defaultdict(list)
    for task in tasks:
        groups[activity_group(task.step)].append(task)
    if not groups:
        label = labels.get(activity_group(current_step), tr("ai_statistics.agent3_progress.starting", "Starting"))
        return f"<qt><b>{title}</b><br>{escape(label)}</qt>"
    columns = (
        tr("ai_statistics.agent3_progress.column_stage", "Stage"),
        tr("ai_statistics.agent3_progress.column_active", "Active"),
        tr("ai_statistics.agent3_progress.column_pages", "Pages"),
        tr("ai_statistics.agent3_progress.column_status", "Status"),
    )
    rows = ["<tr>" + "".join(f"<td><b>{escape(column)}</b></td>" for column in columns) + "</tr>"]
    for group in ordered_activity_groups(groups):
        items = groups[group]
        # Page coordinators describe the same work as their request/tile tasks.
        leaf = {"cab_detection": "cab_tile", "qwen_node_names": "node_ocr"}.get(group)
        active = [task for task in items if task.step == leaf] or items
        cells = (labels.get(group, group), str(len(active)), _pages(items), _details(group, items, active))
        widths = (135, 45, 130, 220)
        rows.append("<tr>" + "".join(f'<td width="{width}" valign="top">{escape(cell)}</td>'
                                   for width, cell in zip(widths, cells)) + "</tr>")
    return f'<qt><b>{title}</b><table cellspacing="6">{"".join(rows)}</table></qt>'
