# Agent2 Overall Site 识别 — 视觉模型与策略

Agent2（Info Recognition）负责 overall-site 图纸页的表格读取，产出 tracker 字段与
INV 串数汇总，供 Agent4 校验使用。

核心代码：`src/count_and_design/application/ai_statistics/info_recognition/overall_site.py`，
入口 `Agent2OverallSiteRecognizer.recognize_page()`。

两阶段彼此独立：**定位**（YOLO / MinerU）与**抽取**（视觉模型读表）。

## 表格定位策略

`AGENT2_OVERALL_TABLE_STRATEGY` 选择定位方式，两种方式都使用 OpenRouter 视觉模型抽取整张表。

| 策略 | 定位 |
| --- | --- |
| `yolo_glm`（默认） | YOLO 定位，按结果使用 MinerU 兜底 |
| `mineru_glm` | MinerU 版面定位 |

工作流选择 Agent2 重试策略时使用 `mineru_glm`，保留同一视觉模型配置。多页识别部分失败时保留成功页并标记失败页。重试只处理尚未成功的 Overall Layout 页，全部成功后再合并重复总图。可返回 Agent1 更正分类，未改动的成功页会保留。Agent2 完整并确认后才能进入 Agent3。

## 模型配置

- Agent2 优先使用 `AGENT2_OVERALL_TABLE_OPENROUTER_MODEL`，留空时使用 `OPENROUTER_MODEL`。
- Agent2 和 Agent3 共用 `OPENROUTER_FALLBACK_MODEL`。Agent3 表格识别的主模型也直接读取 `OPENROUTER_MODEL`。
- `raw.vision_provider` 记录视觉提供方。应用默认使用 OpenRouter，测试可注入视觉提供方。

## 模型链（主模型 → 兜底模型）

OpenRouter 提供方内部按模型链工作，单次请求的处理顺序是：

1. 用主模型发请求；
2. 若主模型抛出异常（超时、连接失败、HTTP 错误码等），或返回结果为空
   （空内容 / 纯空白 / `finish_reason` 为 `length` 的截断响应），立即把**同一请求**
   （同样的图片、提示词与输出上限）改发给兜底模型；
3. 兜底结果直接作为本次调用的结果，`raw["model_fallback"]` 记录主模型名、失败原因与
   兜底模型名，随调试导出保存；
4. 兜底模型仍为空则放弃（返回空结果，由 Agent2 现有的 JSON 校验/重试逻辑处理）；
   兜底模型也抛错则抛出同时点名两个模型的 `LlmServiceError`。

主模型与兜底模型相同，或 `OPENROUTER_FALLBACK_MODEL` 留空时不做重复请求，保持单模型
行为。

## 输出预算

Agent2 通过 `AGENT2_BEDROCK_MAX_TOKENS` 设置表格识别请求的 `max_completion_tokens`。模型生成的推理文本和最终 JSON 共同消耗输出预算。若主模型因截断产生空输出，OpenRouter 提供方会按模型链尝试兜底。Agent2 随后解析结果并按需重试。

## Tracker 工程参数

每个物理组件列除已有型号、功率、串数和 tracker 数量外，还保存：

| 字段 | 含义 | 示例 |
| --- | --- | --- |
| `modules_per_string` | 每个电气串中的组件数 | `6`、`27` |
| `racking_system` | 支架/跟踪系统及配置 | `GAMECHANGE 1P TRACKER (1 PORTRAIT)`、`ATI` |
| `row_to_row_spacing` | 相邻 tracker 行的间距或 pitch | `17.85`、`20.76`，单位保留在原行名、数值或来源中 |

视觉提示词按工程含义、值与表格上下文识别字段，不要求固定表名或左侧名称。
例如 `PANELS / STRING`、`MOUNTING SYSTEM`、`ROW PITCH` 等项目变体可以映射到稳定字段，
示例不是白名单。保留原始 `label`、`value` 和 `source`；缺失或看不清时保留空值，不推算。
行间距不自动换算单位，也不与 GCR、组件间隙混淆。

多组件列始终分开。明确跨列合并的系统参数（如共享的 `ATI`）可适用于所跨各列，
但不能从相邻独立单元格补值。复核表格在 Tracker Count 下方显示这三个参数行，支持编辑、
保存、取消以及项目历史恢复；这些行不参与数量求和。旧历史缺少这些字段时以空值恢复。

## 测试

- `tests/test_agent2_overall_site.py` — 策略/提供方选择、GLM 抽取路径、配置回落、模型链传递
- `tests/test_llm_openrouter_model_fallback.py` — 主模型空结果/超时/截断/HTTP 错误时的兜底行为
- `tests/test_ai_statistics_workflow.py` — 重试保持提供方
- `tests/test_agent2_tracker_parameters.py` — 多列工程参数、原始名称/单位、复核编辑和历史兼容
