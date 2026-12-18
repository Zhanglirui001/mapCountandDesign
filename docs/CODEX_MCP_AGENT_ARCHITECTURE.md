# Count and Design 的 MCP 与识别工作流

Codex 通过 STDIO 调用 [MCP 服务](../src/count_and_design/integration/mcp_server.py)。服务通过本地 HTTP 找到选中的桌面窗口，将工具调用交给窗口的 Gateway。界面和 MCP 使用同一个识别工作流与复核服务。`cand` 也可连接该窗口并调用 Gateway 操作。窗口生命周期、线程与协议见 [桌面会话架构](SESSION_ARCHITECTURE.md)，运行方式见 [Codex 接入与复核](CODEX_INTEGRATION.md)。

## MCP 工具清单与业务映射

MCP 工具以 `create_server()` 的注册结果及运行实例的 `tools/list` 为准；下表列出当前源码的完整工具集合。CAB、Cluster、续接等语义操作复用 `preview_corrections`，不单独计为工具，详见 [语义纠错接口](MCP_SEMANTIC_CORRECTIONS.md)。旧 EXE 不会因源码或 Skill 更新自动获得新能力。

| 分组 | 工具 | 参数摘要 | 对应业务与返回内容 |
| --- | --- | --- | --- |
| 会话 | `list_sessions` | 无 | 列出存活窗口、项目/PDF 状态和当前选择 |
| 会话 | `start_session` | `new_window=False`, `window_id=None` | 连接或启动窗口；后续工具面向该窗口 |
| 输入 | `import_pdf` | `path`, `project_type`, `eor`, `replace_existing=False` | Project Type 与 EOR 必填；替换已打开的图纸须显式启用 |
| 执行 | `start_recognition` | `stage="all"`, `panel_orientation=None` | 启动一个阶段，返回 `job_id` |
| 执行 | `get_job_status` | `job_id=None`, `detail="compact"` | 返回任务、进度、阶段和排队状态；full 保留已完成比例尺任务的完整候选 |
| 执行 | `cancel_recognition` | 无 | 取消所选窗口当前识别、比例尺预览或修复计划；已发布批次不回滚 |
| 读取 | `get_project_context` | `detail="compact"`, `stage=None` | 项目版本、分类、提取结果、识别诊断、已有证据索引 |
| 读取 | `list_review_issues` | `page_number`, `level`, `stage`, `view=groups`, `offset=0`, `limit=50` | 按因果组读取识别疑点；`view=flat` 返回原始观察 |
| 证据 | `get_review_evidence` | `page_number`, `bbox=None`, `max_size=None`, `native=False` | 原图、可用叠加图、实体/表格数据和 `evidence_id`；native 使用 PDF 原生局部渲染 |
| 预览 | `preview_stage_corrections` | 项目、版本、阶段、修改、证据和原因 | Agent1 分类或 Agent2 完整提取数据的修改预览 |
| 预览 | `preview_corrections` | 项目、版本、`operations`、证据、`detail="compact"` | Agent3 语义修改预览；full 保留候选 Rows、路径及详细检查；compact 完整候选位于 details_path |
| 预览 | `preview_inv_names` | 项目、版本、`renames`、证据、原因 | 精确批量修正目录及页面 INV 名称，保留设备、Rows、CAB 和续接 |
| 预览 | `preview_project_context` | 项目、版本、Project Type、EOR、原因 | 已有项目属性原地修正预览，保留识别草稿、使阶段需重新复核 |
| 提交 | `apply_corrections` | 项目、版本、`preview_id`、`request_id` | 提交上述预览，记录审计、发布并返回回执 |
| 执行 | `start_repair_plan` | 项目、版本、`operations`、证据、`batch_size`、`request_id` | 启动已审阅后台计划，通过检查的批次会自动发布；可能部分成功 |
| 执行 | `resume_repair_plan` | 项目、`plan_id` 或 `plan_path`、可选证据 | 恢复保存计划，核对发布状态，不重放已发布批次 |
| 读取 | `get_repair_plan` | 项目、`plan_id` | 读取进度、阻塞组、发布回执及最终检查 |
| 审阅 | `confirm_stage_review` | 项目、版本、阶段、证据、`notes`、`panel_orientation=None` | 记录阶段审阅；stage=1 必须已有或传入图纸对应的面板方向 |
| 导出 | `get_review_summary` | `detail="compact"` | 复核结果、Agent4 比较、修正历史与人工待处理清单；full 返回完整比较 |

`get_review_evidence` 将图片包装为 MCP `ImageContent`，元数据包装为 `TextContent`。Codex 能同时获得可看的图和后续纠错引用的证据 ID。

### 工具调用的业务顺序

```mermaid
flowchart TB
    S["list_sessions / start_session"] --> I["import_pdf"]
    I --> A1["start_recognition(stage=0)：Agent1"]
    A1 --> Poll["get_job_status：等待完成"]
    A2["start_recognition(stage=1)：Agent2"] --> Poll
    A3["start_recognition(stage=2)：Agent3"] --> Poll
    Poll -->|"完成"| C["get_project_context：读取当前阶段结果"]
    C --> D{"有具体疑点或需要修改？"}
    D -->|"有"| E["list_review_issues / get_review_evidence"]
    E --> P["preview_stage_corrections / preview_corrections"]
    P --> Apply["apply_corrections"] --> C
    D -->|"无须修改"| Confirm["confirm_stage_review"]
    Confirm --> Next{"已确认阶段"}
    Next -->|"0"| A2
    Next -->|"1"| A3
    Next -->|"2：触发 Agent4 校验"| Summary["get_review_summary"]
    Summary -.-> Import["GUI 既有导入 Count 流程"]
```

重要语义：

1. `stage=0/1/2` 对应 Agent1/2/3。`stage="all"` 每次选择一个接下来要执行的阶段，不会绕过阶段审阅连续跑完。
2. 通过 MCP 或 `cand` 启动后续阶段时，应用层检查前序阶段的审阅记录和工作流确认状态。GUI 的阶段确认也会写入审阅记录。
3. 结果审阅可使用 `evidence_ids=[]`。实际修改要求当前版本的图像证据覆盖修改页。Agent1 若仍有 Array Layout 中断页，需要有效原图证据与 `gap_resolutions`，或者依据原图更正分类。临界分数页可选择性复核。
4. 上传或识别期间，应用层拒绝纠错预览、提交和阶段确认等冲突操作。
5. Agent4 在 Agent3 确认后进入校验阶段；预览和结果汇总也会调用其校验服务。当前没有独立的 Agent4 MCP tool。

## Agent 阶段与数据契约

这些 Agent 是工作流中的业务模块。其内部根据任务组合视觉模型、向量匹配和确定性算法；Agent4 执行本地校验计算。

| 阶段 | 输入 | 内部核心能力 | 输出 | 主要实现 |
| --- | --- | --- | --- | --- |
| Agent1 页面分类 | PDF、页数、分类向量库 | PDF 渲染、Embedding、相似度匹配 | `PageClassificationResult` | `page_classification.py` |
| Agent2 总图信息 | Overall Layout 页图像 | 表格定位、视觉结构化提取、完整性检查 | `OverallSiteExtraction` 序列 | `info_recognition/overall_site.py` |
| Agent3 元素识别 | Array Layout 图像、Tracker 定义、INV 参考、方向和设置 | YOLO、表格识别、名称读取、几何构建 | `ElementRecognitionResult`、`ReviewedTree`、疑点 | `element_recognition/` |
| Agent4 结果校验 | 总图汇总数据、复核结构与表格参考 | Node / INV / Tracker 类型 / 总量比较 | `ValidationReport`、可导入结构 | `validation/` |

```mermaid
flowchart TB
    PDF["PDF"] --> A1["Agent1：页面分类"]
    A1 -->|"Overall Layout 页"| A2["Agent2：总图信息提取"]
    A1 -->|"Array Layout 页"| A3["Agent3：元素与结构识别"]
    A2 -->|"Tracker 定义、INV 参考"| A3
    Settings["用户配置：方向、偏移步长、INV 设置"] --> A3
    A2 -->|"汇总参考"| A4["Agent4：确定性校验"]
    A3 --> Review["识别草稿复核与纠错"] --> A4
    A4 --> Report["校验报告与可导出结构"]
    Report --> Import["GUI 导入流程"]
    Import --> Domain["正式 Project / Inv / Node / Row"]
```

## Agent1 页面分类

### 处理步骤

1. 校验 PDF 当前页数与上传时记录一致，加载 Embedding 客户端与分类参考向量。
2. 使用受控进程池渲染分类用页面图像和缩略图，并通过在途数量限制约束资源占用。
3. 检查视觉空白页；空白页直接记录分类结果，跳过 Embedding 请求。
4. 对非空白页，通过线程池并发请求图像 Embedding。
5. 归一化页面向量，与每个类别的平均向量和样本向量计算相似度。
6. 每个类别取“平均向量相似度”和“最佳样本相似度”的较大值，再选择最高分类。
7. 低于阈值时回退为未知类别 / `Other`；结果按原始页序聚合。
8. 若所有页均不可读，或没有相关工程图页，返回相应错误，保留明确诊断。

```mermaid
flowchart TB
    PDF["校验 PDF 与页数"] --> Library["加载 Embedding Client 与分类向量库"]
    Library --> Render["受控进程池：分类图像与缩略图"]
    Render --> Blank{"视觉空白页？"}
    Blank -->|"是"| B["记录空白页结果"]
    Blank -->|"否"| Emb["线程池：图像 Embedding"]
    Emb --> Score["类别评分：max 平均向量相似度、最佳样本相似度"]
    Score --> Threshold{"最佳分数达到阈值？"}
    Threshold -->|"是"| Type["类别映射为 Overall Layout / Array Layout / Other"]
    Threshold -->|"否"| Other["未知类别 / Other"]
    B --> Merge["按页序汇总、进度和来源信息"]
    Type --> Merge
    Other --> Merge
    Merge --> Review["分类审阅：阈值附近、阵列页间断等疑点"]
```

### 输出与复核关注点

输出包含页码、页面类型、类别评分、来源信息与缩略图；高分辨率图像由后续流程按需获取。分类参考由本地分类向量库提供，相关存储支持 SQLite。

分类分数是向量相似度，不是经过校准的概率。`StageReview.classification_review()` 提供阈值附近页面、阵列页间断和相邻页等线索，这些信息用于定位疑点，不能单凭页码连续性强行修改分类。

需要修改时使用 `preview_stage_corrections(stage=0)`。提交分类修改会使 Agent2、Agent3、Agent4 下游结果失效。

## Agent2 总图信息识别

### 表格定位与提取

输入为 Agent1 识别出的 Overall Layout 页。主要读取 Tracker 规格/汇总信息和设备 INV 信息，为 Agent3 提供类型定义与设备参考，为 Agent4 提供独立汇总参考。

部署默认策略为 `yolo_glm`，也可选择 `mineru_glm`。两种策略都通过配置的 OpenRouter 模型链提取表格。

```mermaid
flowchart TB
    Input["Overall Layout 高分辨率页"] --> Strategy{"定位策略"}
    Strategy -->|"yolo_*"| YOLO["overall_schedule ONNX：定位目标表格"]
    YOLO --> Quality{"定位与目标表格是否足够？"}
    Quality -->|"可用"| Crop["从页面裁剪目标表格"]
    Quality -->|"需回退或恢复"| Miner["MinerU 版面解析与定位回退"]
    Strategy -->|"mineru_*"| Miner
    Miner --> Crop
    Crop --> Vision["OpenRouter：结构化视觉提取"]
    Vision --> Check["解析 JSON，检查 Tracker 列和 INV 信息"]
    Check --> Retry["按需重试不完整列或恢复遗漏 INV 表格"]
    Retry --> Parsed["OverallSiteExtraction 与警告、定位元数据"]
    Parsed --> Consolidate["多页聚合与重复总图合并"]
    Consolidate --> Contract["Tracker 定义 / INV 参考 / Agent4 汇总输入"]
```

定位回退和恢复是按结果触发的分支；一次成功请求无需执行所有回退步骤。多页总图有批量准备和提取路径，单页走单页提取路径，之后统一合并重复总图，避免重复统计。

### 主要数据

| 信息 | 用途 |
| --- | --- |
| `tracker_ocr_fields` | 保存组件型号、功率、串数及计数等结构化字段 |
| `inv_list` 与兼容结构字段 | 为 INV 身份匹配、审阅与契约检查提供参考 |
| `warnings` 与原始诊断 | 提示缺失、不完整或无法确定的信息 |
| 表格 bbox、来源页与模型元数据 | 回溯原图位置、生成证据、定位错误 |
| 派生 Tracker 定义与汇总 | 供 Agent3 几何分类和 Agent4 数量比较使用 |

当前默认提示词主要要求读取 Tracker 信息和 INV 标识列表；内部数据模型仍有兼容的 `inv_rows` 等字段。字段是否具备真实提取值，应以返回的上下文为准。

需要修改时使用 `preview_stage_corrections(stage=1)`，按上下文结构提交完整提取列表，并覆盖所有 Overall Layout 页。提交后 Agent3、Agent4 下游结果失效。

## Agent3 元素识别、名称理解与几何构建

Agent3 是内部最复杂的阶段。它将视觉检测、表格参考和名称匹配组合成可编辑的工程结构草稿。

### 输入与执行边界

`ElementRecognitionRequest` 携带阵列页、Tracker 定义、预期 INV、方向和 INV 专属设置等信息。生产路径通过 `Agent3ProcessRunner` 启动 `spawn` 子进程，使用单向 Pipe 向父进程传递进度和结果。

取消时可以终止该子进程，从而打断进程内正在运行的阻塞 HTTP 或 ONNX 工作。通过依赖注入提供的识别器仍可采用进程内执行路径，主要用于测试和集成。

### 单页内部处理框架

```mermaid
flowchart TB
    Input["Array Layout 页与 Agent2 契约"] --> Decode["准备高分辨率页，解码页面"]
    Decode --> Table["表格分支：Block Diagram / Schedule 表格识别"]
    Decode --> Detect["检测副本：缩放，可选线条增强"]
    Detect --> Tracker["Tracker 模型：Node + Tracker"]
    Detect --> Box["Box 模型：Box"]
    Tracker --> Parent["映射回页面坐标、分配归属、记录重叠疑点"]
    Box --> Parent
    Parent --> Crop["从高分辨率图像裁剪并压缩 Node 区域"]
    Table --> Rows["INV / Node 名称与串数表格参考"]
    Crop --> Read["Node 名称读取：视觉模型或 System One 候选打分"]
    Rows --> Read
    Read --> Match["名称归一化、表格匹配、占位与疑点"]
    Match --> Geometry["几何构建：类型分配、Row 分组、偏移和 Box Position"]
    Parent --> Geometry
    Contract["Tracker 定义、方向、步长与 INV 设置"] --> Geometry
    Geometry --> Page["ElementPageResult + InvDraft + 问题与调试数据"]
    Page --> Merge["跨页聚合：稳定页序、ReviewedTree、疑点"]
```

### 表格识别分支

`BlockDiagramTableRecognizer` 的部署默认值为 `yolo_glm`，也可选择 `mineru_glm`。YOLO 使用 `block_schedule` 模型定位，低可信度或定位异常时按实现进入 MinerU 回退；之后裁剪区域，交给配置的视觉模型提取 INV、Node 和串数等字段。

表格不仅是最终校验参考，也用于约束 Node 名称读取，因此存在真实的数据依赖：**表格结果 → Node 名称读取 → 几何构建**。

### 检测、归属与名称

- `node_tracker_yolov8n.onnx` 检测 Node / Tracker，`box_yolov8n.onnx` 检测 Box。
- 检测使用缩放副本，结果映射回完整页面坐标。可选线条增强只作用于 Tracker / Box 检测副本。
- Tracker 优先根据中心点包含关系归属 Node；Box 使用包含关系，再按最近且未配对的 Node 边缘进行补充分配。
- 归属失败、检测框重叠、缺少 Tracker / Box 或一个 Node 对应多个 Box 等情况进入问题列表。
- Node 名称读取保留原图方向，当前服务路径使用单一原始方向读取。默认的 `AGENT3_NODE_NAME_PROVIDER=llm` 按 `LLM_PROVIDER` 选择 Qwen 或 OpenRouter。设为 `systemone` 时，根据该页表格的候选名称打分，后端由 `SYSTEMONE_BACKEND` 选择。详见 [System One 名称读取](AGENT3_NODE_NAME_SYSTEMONE.md)。
- 名称归一化支持设备标识组件顺序变化，并与表格名称匹配。无匹配或读取失败时保留可追踪的占位名称和疑点。

### 几何构建

`_build_node()` 与 `geometry.py` 将检测和表格信息转换为 `NodeDraft` / `RowDraft`：

1. 根据 Tracker 长度、候选类型和表格串数约束尝试分配 Tracker 类型；失败时记录平衡问题。
2. 识别 Tracker 排列主轴、分组形成 Row，并估计行间距。
3. 使用类型定义换算相对串长尺度，结合方向、Box 和步长计算 Racking 条目及偏移。
4. 根据 Box 相对 Row 的位置计算 `box_position`；单 Row 无可靠行距时采用专门处理并提示歧义。
5. 从生成的 Rows 派生结构 Tracker 计数，同时保留独立的表格 OCR 串数，供 Agent4 对比。
6. 保存来源页、实体 ID、bbox、模型来源、识别状态和问题。

### 单个 Agent3 内部的并发

```mermaid
flowchart TB
    Render["流式渲染 / 供页"] --> Page["page_pool：本地页处理"]
    Render --> Table["table_pool：表格识别"]
    Page --> Detect["detection_pool：检测与裁剪编码"]
    Detect --> Yield["页生成器 yield 依赖，释放页线程"]
    Table --> Ready["依赖 Future 完成"]
    Yield --> Ready
    Ready --> OCR["ocr_pool：Node 名称请求"]
    OCR --> Resume["pipeline.submit_page：恢复页阶段"]
    Resume --> Geometry["page_pool：几何构建与输出"]
    Geometry --> Sort["按原页序聚合结果"]
```

该图按单页依赖关系展开；多个页面可交叠执行。等待网络 Future 时页生成器退出本地工作线程，依赖完成后再恢复，避免慢表格或 OCR 长时间占住页处理线程。裁剪压缩后尽早释放完整位图，线程池及 YOLO 路由继续约束在途工作量和 CPU 预算。

## Agent4 确定性校验与正式项目导入

Agent4 的主要入口为 `Agent4ValidationService.validate()`。输入包含 Agent2 汇总参考和 Agent3 复核结构/表格数据，输出 `ValidationReport`。

```mermaid
flowchart TB
    A2["Agent2：Tracker 汇总与 grand_total"] --> Parse["解析与输入校验"]
    A3["Agent3：ReviewedTree + 表格行"] --> Parse
    Parse --> Node["Node 级：Tracker 类型、计算串数与表格串数"]
    Node --> INV["INV 级：节点与串数聚合"]
    INV --> Type["Tracker 类型级：结构数量与总图汇总比较"]
    Type --> Grand["项目级：总量比较"]
    Grand --> Report["ValidationReport：差异、分组比较、复核结构"]
    Report --> Export["导出 Count 所需 JSON 结构"]
    Export --> Import["GUI 导入：import_agent4_payload_to_project"]
    Import --> Project["正式 Project：Inv / Node / Row / RackingEntry"]
```

关键行为：

- 对表格存在而结构中未匹配的 Node 行，仍保留比较记录，避免漏检项在报告中消失。
- 结构计数和 OCR 参考分别保存，避免把结构计算值覆盖到参考字段后形成自我比较。
- Agent3 阶段确认进入 Validation 时会生成校验报告；纠错预览与汇总也可校验候选或当前结果。
- `validation_report_to_export_payload()` 生成项目类型、长度标识与 INV/Node/Row 结构。
- 既有 GUI 导入调用 `import_agent4_payload_to_project()`，更新正式项目树、合并长度标识并重新绑定引用。当前 MCP 工具集中没有独立的导入 Count 工具。

## 纠错的证据、预览、提交与发布验证

### 处理流程

```mermaid
flowchart TB
    Context["get_project_context：project_id + revision"] --> Proposal["Codex：提出修改与原因"]
    Evidence["get_review_evidence：evidence_id + 原图"] --> Proposal
    Proposal --> Guard["检查项目、版本、空闲状态与证据覆盖"]
    Guard --> Kind{"修改对象"}
    Kind -->|"Agent1 / Agent2"| Early["preview_stage_corrections"]
    Kind -->|"Agent3"| Later["preview_corrections"]
    Later --> Rebuild["correct_result：候选副本与按需几何重建"]
    Rebuild --> Checks["Agent4 + issue_changes + repair_checks"]
    Early --> Preview["保存候选，返回 preview_id"]
    Checks --> Preview
    Preview --> Apply["apply_corrections：检查预览与 request_id"]
    Apply --> Audit["写入 prepared 审计：before / after"]
    Audit --> Publish["由 RecognitionSession 发布结果，刷新 GUI 与 revision"]
    Publish --> Verify["校验实际发布结果与预览是否一致"]
    Verify --> Receipt["保存 applied 审计与回执"]
    Receipt --> Context
```

几何修改复用生产构建算法。预览只重建几何或计数输入变化的 Node，并检查无关页面与未显式删除的 Node 没有丢失。阶段修改则通过既有分类和提取结果更新方法发布，并使下游结果失效。

### Agent3 语义操作

下面的操作作为 `preview_corrections.operations` 传入。它们是同一工具的数据项。

| `op` | 业务含义 |
| --- | --- |
| `initialize_page` | 恢复缺失输出的阵列页，要求原图尺寸和预期 INV |
| `add_detection` | 增加 Node、Tracker 或 Box |
| `update_detection` | 修改 bbox 或父级归属 |
| `delete_detection` | 删除 Tracker 或 Box |
| `rename_node` | 修改 Node 名称 |
| `delete_node` | 删除已无子设备的 Node |
| `rename_inv` | 修改仅属于指定页的 INV 名称 |
| `replace_table_rows` | 替换页面表格行 |
| `mark_node_for_review` | 保存不能确定的 Node 线索，进入人工待处理队列 |
| `resolve_node_review` | 显式解除指定人工待处理项 |

增加 Node 后，应先提交并获得其实际实体 ID，再添加或迁移子设备。人工待处理项保留在问题和导出清单中，不计入正式设备数量。

### 一致性标识

| 标识 | 约束 |
| --- | --- |
| `window_id` | 选择目标桌面窗口 |
| `project_id` | 约束目标识别项目，防止跨项目修改 |
| `base_revision` | 必须等于当前版本，防止覆盖新结果 |
| `evidence_ids` | 必须属于当前版本并覆盖所有修改页 |
| `preview_id` | 指向当前版本已计算好的候选修改 |
| `request_id` | 当前应用会话内幂等；同 ID 同请求返回原回执，同 ID 不同请求拒绝 |

用户修改结果、重新识别、分类/提取数据或相关设置改变时，`ReviewService.sync()` 更新 revision、清除旧预览并使相应下游审阅失效。旧证据索引可能仍在内存中，但其 revision 检查无法通过。纯进度通知不改变这些业务版本。

工具输入 bbox 为完整渲染页面上的归一化 `xyxy`，左上为原点，页码从 1 开始。裁剪图片不改变坐标基准。内部完整结果和审计可能保留像素坐标，应使用页面 `image_width` / `image_height` 换算。

## 结果状态的含义

- `job.status=completed`：识别阶段已产出结果，仍需审阅。
- `review_complete`：Agent1、Agent2、Agent3 审阅记录均已存在。
- `repair_complete`：当前 `repair_checks` 定义的结构/数量、方向、INV 与问题条件通过。
- `preview_matches_published`：实际发布的页面与复核树和候选预览一致。

这些状态各有用途。数量一致、问题记录减少或提交成功，都需要结合原图与业务疑点判断视觉准确性。表格与检测均遗漏的 Node，可能无法由二者对账发现；已有来源线索应保留在人工待处理清单中。

当前支持证据驱动的分类、提取结果、检测与结构纠错，以及失败阵列页恢复；没有自动回滚工具。MCP 调用读取和修改的是选中窗口的识别状态，正式 Count 导入继续走现有 GUI 流程。

## 关键源码索引

以下链接相对于本文所在的 `docs/` 目录，可在仓库 Markdown 查看器中跳转。

| 模块 | 源码 |
| --- | --- |
| EXE / 模块入口分流 | [__main__.py](../src/count_and_design/__main__.py) |
| GUI 启动与桥接安装 | [main.py](../src/count_and_design/main.py) |
| MCP 工具与客户端 | [mcp_server.py](../src/count_and_design/integration/mcp_server.py) |
| 运行路径、发现文件与启动参数 | [runtime.py](../src/count_and_design/integration/runtime.py) |
| Workspace 指令网关 | [gateway.py](../src/count_and_design/application/workspace/gateway.py) |
| Workspace 权威状态组合 | [session.py](../src/count_and_design/application/workspace/session.py) |
| Qt-free 识别生命周期 | [recognition.py](../src/count_and_design/application/workspace/recognition.py) |
| Review 服务与证据/预览/回执 | [review/service.py](../src/count_and_design/application/workspace/review/service.py) |
| 本地 HTTP 传输 | [bridge/server.py](../src/count_and_design/integration/bridge/server.py) |
| Qt 识别适配器 | [gui/adapters/ai_statistics.py](../src/count_and_design/gui/adapters/ai_statistics.py) |
| Project 状态与 revision | [project_session.py](../src/count_and_design/application/project_session.py) |
| Count 编辑核心 | [count/editor.py](../src/count_and_design/application/count/editor.py) |
| Count 命令与分发 | [count/commands.py](../src/count_and_design/application/count/commands.py)、[count/bus.py](../src/count_and_design/application/count/bus.py) |
| Agent1–4 工作流 | [workflow.py](../src/count_and_design/application/ai_statistics/workflow.py) |
| Agent1 分类 | [page_classification.py](../src/count_and_design/application/ai_statistics/page_classification.py) |
| 分类向量评分与存储 | [category_vectors.py](../src/count_and_design/application/ai_statistics/category_vectors.py)、[vector_store.py](../src/count_and_design/application/ai_statistics/vector_store.py) |
| PDF 渲染 | [pdf_rendering.py](../src/count_and_design/application/ai_statistics/pdf_rendering.py) |
| Agent2 总图提取 | [overall_site.py](../src/count_and_design/application/ai_statistics/info_recognition/overall_site.py) |
| Agent3 主流程 | [service.py](../src/count_and_design/application/ai_statistics/element_recognition/service.py) |
| Agent3 子进程与页调度 | [process_runner.py](../src/count_and_design/application/ai_statistics/element_recognition/process_runner.py)、[pipeline.py](../src/count_and_design/application/ai_statistics/element_recognition/pipeline.py) |
| Agent3 表格识别 | [recognizer.py](../src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/recognizer.py) |
| Agent3 名称读取 | [recognizer.py](../src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py) |
| Agent3 几何算法 | [geometry.py](../src/count_and_design/application/ai_statistics/element_recognition/geometry.py) |
| Agent4 校验与导入 | [service.py](../src/count_and_design/application/ai_statistics/validation/service.py)、[import_to_count.py](../src/count_and_design/application/ai_statistics/validation/import_to_count.py) |
| 跨窗口识别队列 | [recognition_queue.py](../src/count_and_design/application/recognition_queue.py) |
| 模型策略与环境配置 | [config.py](../src/count_and_design/application/config.py) |

相关说明：[Codex 接入与复核](CODEX_INTEGRATION.md)、[Agent1 页面分类](AGENT1_PAGE_CLASSIFICATION.md)、[Agent2 总图策略](AGENT2_OVERALL_SITE_VISION.md)、[Agent3 并发](AGENT3_CONCURRENCY.md)、[Block Diagram 表格流程](BLOCK_DIAGRAM_TABLE_FLOW.md)。
