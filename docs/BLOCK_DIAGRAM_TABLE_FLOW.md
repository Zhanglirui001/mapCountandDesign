# Agent3 Block Diagram 表格识别

[BlockDiagramTableRecognizer](../src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/recognizer.py) 从 Array Layout 页提取设备名称与串数。识别结果提供表格参考，参与 Agent3 的 Node 名称匹配与 Agent4 校验。

## 表格定位

`BLOCK_DIAGRAM_TABLE_STRATEGY` 支持 `yolo_glm` 和 `mineru_glm`。部署默认使用 `yolo_glm`。

- `yolo_glm` 使用 `block_schedule` YOLO 模型。检测框达到 `AGENT3_YOLO_BLOCK_SCHEDULE_FALLBACK_CONFIDENCE` 时，按配置扩展最佳框作为裁剪区域。分数偏低时，选择与低分框交并比最高的 MinerU 布局块。没有检测框时，按顺序使用 MinerU 返回的有效区域。MinerU 失败或未返回有效区域时，若有低分框则使用该框。
- `mineru_glm` 直接请求 MinerU 版面解析，优先按表头语义匹配设备串数表。找不到语义匹配时，按表格候选面积选取。只有 Markdown 表格时可回退到整页。

## 抽取与调试

`locate()` 输出 `TableLocation`，供 `extract_table_from_location()` 裁剪原图。视觉模型接收裁剪图。多区域会作为一次请求中的多张图片提交。两种定位方式都使用 `OPENROUTER_MODEL` 和 `OPENROUTER_FALLBACK_MODEL`。定位和抽取各自使用 [对应的步骤限时](CONFIGURATION.md)。

- `BlockDiagramTableResult` 包含表格行、裁剪图路径及调试字段。`raw_output.region_selection`、`table_bboxes` 和 `table_region_kinds` 可用于追溯区域来源。
- 若定位成功而抽取失败，`BlockDiagramTableError.location` 保留定位结果供页面诊断。Agent3 页面可在 `ElementPageResult.table_bboxes` 中携带多块表格区域。
- [block_diagram_table/common.py](../src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/common.py) 实现选区与结果解析，[tests/test_block_diagram_table.py](../tests/test_block_diagram_table.py) 覆盖区域选择、抽取和失败处理。
