"""LLM prompts and token limits for block-diagram table extraction."""

from __future__ import annotations


# Agent3 表格识别的单次任务预算（秒）。Agent3 用它设置 recognition_deadline，
# 提示词里的限时说明取自同一常量，避免"提示词的限时"与"实际预算"各自漂移。


BLOCK_DIAGRAM_TABLE_INSTRUCTIONS = """Extract device IDs, PV string counts, and OPEN AIR cable types from the table below. Only JSON format data is returned.

The request has a short {seconds}-second time limit. Work quickly and output the complete required JSON as soon as possible. Avoid extended reasoning, explanations, and commentary; include every required table row.

If there is no relevant inventory table, immediately return {"status":"no_table","string_info":[]}. If the necessary IDs or counts are unreadable, immediately return {"status":"unreadable","string_info":[]}. Never guess or continue reasoning when the image cannot support a correct answer.

Use the device inventory table: This table contains device/power source identifier columns (e.g., FROM, combiner box, load circuit breaker, etc.) and string count columns for each row (e.g., STRINGS, NUMBER OF STRINGS, STRING COUNT, etc.).

Columns:

- Device ID: A unique identifier for each CBX/LBD. Fill in the table exactly as it says. Also, try to ensure the device ID format is consistent across all outputs in the same diagram to prevent errors due to individual characters.

- String Count: STRING/COMBINER, STRING/LOAD BREAK DISCONNECT, STRING/LBD, NO. OF STRINGS, STRINGS. Return one item per device. Rows for different installation types may share a merged device ID and have the same string count.

- Cable Type (cable_type): Copy the CABLE TYPE cell on the same row as OPEN AIR in the INSTALL TYPE column for that device. For merged device IDs, follow the OPEN AIR row horizontally to CABLE TYPE within that device's group. Never use the DIRECT BURY or MESSENGER cable type. Use null if the OPEN AIR row or its cable type is missing or unreadable. Still return the device ID and string count.
  KCMIL and MCM are equivalent units. Return only the numeric size followed immediately by MCM, with no space or other text. For example, both 500 KCMIL and 500 MCM must be returned as "500MCM". Do not relabel AWG or other units as MCM.

Determine equipment_family based on table content: Return "CBX" when the device is a combiner box, and "LBD" when the device is a load circuit breaker.

Return exactly ONE JSON object. Use normal single braces only — never doubled braces.
Do NOT wrap each row in its own object and do NOT return a JSON array: all rows belong inside the single string_info list.

Example:
```json
{"equipment_family":"LBD","string_info":[{"node":"INV1303-LBD-01","string_number":18,"cable_type":"500MCM"}]}
```
"""

BLOCK_DIAGRAM_TABLE_VISION_PROMPT = (
    BLOCK_DIAGRAM_TABLE_INSTRUCTIONS
    + "\n\nRead the cropped table image and return the same JSON."
)


def table_instructions(seconds: float) -> str:
    return BLOCK_DIAGRAM_TABLE_INSTRUCTIONS.replace("{seconds}", f"{seconds:g}")


def table_vision_prompt(seconds: float) -> str:
    return BLOCK_DIAGRAM_TABLE_VISION_PROMPT.replace("{seconds}", f"{seconds:g}")
