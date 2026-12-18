# Count and Design Agent CLI v1

源码运行使用 `uv run cand`。打包版调用 `Count and Design.exe --cli`，并捕获子进程的 stdout 和退出码。下文以 `cand` 表示这两个入口。

## 选择工作区

```powershell
cand session list
cand session start
cand session attach --window WINDOW_ID
cand --workspace WORKSPACE_ID call get_status
```

`session start` 每次新开一个可见窗口。`session attach` 连接指定窗口并显示状态栏提示。回执中的 `selection_scope: "current_invocation"` 表示选择只在本次调用生效，`next_command` 可直接复制到 PowerShell。写入要用 `--workspace`、`--window` 或固定桥接文件明确目标。只有一个窗口时，查询可省略目标。工作区和作业随窗口关闭而结束，项目保存沿用应用历史。

## 发现和调用

```powershell
cand ops --group recognition
cand schema preview_corrections
cand --workspace WORKSPACE_ID call import_pdf --input .\drawing.json
```

`drawing.json` 包含 `path`、`project_type` 和 `eor`。每项操作接受单个 JSON 对象，可通过 `--input PATH`、`--input -` 或 `--json JSON` 传入。`schema` 可查询公共响应和退出码。单项 schema 声明静态约束和版本参数的来源，`preconditions` 提供依赖当前状态的业务条件，`starts_job` 说明是否会启动作业。

stdout 是单行 UTF-8 JSON。读取 `result` 或 `error.code`、`error.details` 和 `error.retryable`。日志走 stderr 或应用日志。`ok` 表示调用成功，异步结果看 `job.status`。

写操作可以提供自己的 `request_id`。同一工作区内使用同一 ID 和同一请求重取已成功的回执。对异步命令，这会返回原来的作业 ID。确认作业已失败且需要重新执行时，使用新 ID。提交结果未知时先查工作区或作业状态，重取回执时保持原请求 ID 和参数。旧 `list`、`focus`、`--window` 和位置 JSON 参数仍可使用，解析结果时按 v1 的 `result` 和 `error` 读取。

## 状态、版本和默认摘要

`get_status` 用于决定下一步，包含阶段进度、待填写项、Agent4 结论及 Count 导入条件。`get_snapshot` 用于查看工作区版本和已有作业。判断阶段进展用 `stages` 或 `validation.stage_status`。其中 `selected_stage` 记录当前选中的阶段，`has_result` 表示已有 Agent3 输出，也可能是部分结果。

| 写入参数 | 读取来源及校验范围 |
| --- | --- |
| `expected_workspace_revision` | 回执顶层的 `workspace_revision`。精确校验工作区版本，识别进度更新也可能使其变化 |
| `expected_project_revision` | `get_status.result.project_revision`。精确校验 Count 项目版本，覆盖已有 Count 树时必填 |
| `expected_review_revision` | `get_status.result.review_revision`。精确校验复核版本，证据和预览也必须属于该版本 |
| `expected_revision` | 旧兼容参数，允许匹配工作区或复核版本。新调用使用上面对应的参数 |

CLI v1 保留 `result.revision`。它在 `get_status`、`get_snapshot` 和 `focus` 中是工作区版本，在 `import_pdf` 和复核回执中是复核版本。新调用按具名字段读取。Agent3 发布部分结果时会更新 `review_revision`，复核写入前应等相关作业结束，再读取状态和证据。翻页过程中若版本改变，从第一页重查。

`get_review_summary` 默认保留校验摘要、阻塞项、问题分类计数和文件引用。`repair_checks.detail_counts` 给出明细条数，完整 CAB 折线和其他几何明细在 `result_path` 指向的文件中。`get_project_context` 默认给出执行问题、页比例尺等明细的计数。需要完整嵌套数据时用 `--detail full`，或用 `get_artifact` 读取所需阶段的文件。

### 错误恢复

业务错误仍使用原有 `error.code`。固定参数边界由 CLI 提前校验，拒绝时返回退出码 2。回执有 `error.details.recovery.kind` 时，可用它选择恢复步骤。

| 恢复类型 | 怎么继续 |
| --- | --- |
| `select_workspace` | 用回执的发现命令列出实例，再通过 `flags` 中的选项指定目标 |
| `read_evidence` | 按 `missing_pages` 调用 `get_review_evidence`，再把新 ID 传入预览 |
| `remove_invalid_evidence` | 当前页面已有足够证据，去掉 `invalid_evidence_ids` 后重新预览 |
| `refresh_state` | 重新读 `get_status` 的具名版本，重新取证并生成依赖旧版本的预览 |
| `refresh_evidence`、`review_stage` | 查对应阶段上下文，再按当前阶段的要求取证和确认 |
| `read_schema` | 用 `schema OP` 核对出错参数的类型和范围 |
| `locate_job`、`query_job` | 未知作业先从 `get_snapshot` 查当前工作区的作业，等待超时则用给出的 ID 查看状态 |
| `check_write_outcome` | 查询同一工作区或作业。如果要重取回执，沿用原请求 ID 和参数 |

参数 schema 拒绝会提供 `issues[].path` 和 `field`。证据不足时，`affected_operations` 可定位受影响的操作，`operation_index` 从 0 开始。跨页续接的 `missing_pages` 也可能包含操作页之外的关联页。

## 从识别到 Count

1. 用 `start_recognition` 分别运行阶段 `0`、`1`、`2`。通过 `get_job_status` 或 `wait_for_job` 查询，用 `cancel_recognition` 和明确的 `job_id` 取消。等待超时后可继续查询。
2. 用 `get_project_context(stage=0)` 查分类复核发现，用 `get_project_context(stage=1)` 查 Overall 复核发现。`list_review_issues` 固定作用于 Agent3 元素识别，回执带 `scope: "agent3_elements"` 和 `stage: 2`。阶段 0 完成时，该清单仍可能为 `unavailable`。`missing_result_page_count` 计入所有尚无 Agent3 输出的 Layout 页，Agent3 等待时可见 `pending_layout_page_count`，这些页尚不能据此判为识别失败。问题列表按 `limit`（1 到 100）和 `next_offset` 分页，默认只带诊断汇总。识别在运行或只有部分结果时，`result_state` 为 `provisional`。识别成功后从第一页重查，确认状态为 `complete`。
3. 用 `preview_stage_corrections` 修正分类或 Overall 提取，用 `preview_corrections` 修正 Layout 元素。提交时传预览 ID、项目 ID 和复核版本。Overall 修正可用 `partial: true` 替换指定页组，保留该组原始页映射，并提供覆盖该组的证据。
4. 用 `confirm_stage_review` 提交审阅决定。确认阶段 1 时，如果 `get_status` 的 `panel_orientation` 为 `unknown`，必须依据项目资料或图纸填入 `P-N`、`P-S`、`P-E`、`P-W`、`P-B` 或 `N-B`。已经设置有效方向时可以省略。阶段 2 确认后启动 Agent4，失败或取消时可用 `retry_validation`。用 `get_validation_diff` 按 `page_number`、`inv` 或 `node` 查询，INV 和 Node 可使用名称或识别 ID。
5. Agent4 作业回执与 `get_status` 同时提供 `validation.passed` 和 `count_import`。查询旧作业时，`validation.current` 表示该作业报告当前是否仍有效，`count_import` 始终描述当前工作区。导入前检查 `count_import.ready` 和 `blockers`。校验差异会进入 `warnings`，满足导入条件时仍可交接。覆盖已有树须同时传 `replace_existing: true` 和阻塞项给出的 `expected_project_revision`。

## 快速入门：取证、预览和提交

复核命令的 `expected_review_revision` 来自 `get_status.result.review_revision`。取证后核对 `metadata.review_revision`，再用预览回执的 `review_revision` 提交。顶层 `workspace_revision` 和 `get_status.result.revision` 是工作区版本。复核回执保留原有的 `revision` 字段供旧调用使用。

下面以具备原图依据的 Label-Box 关联为例。先从 `get_review_evidence --detail full` 或证据文件核对 Node 和 Label-Box 的实体 ID，再替换示例变量。PowerShell 包装脚本应在原生命令返回后立即保存 `$LASTEXITCODE`，再解析 stdout。向外层传递退出码时用 `exit $code`。

```powershell
$workspace = 'WORKSPACE_ID'
$page = 33
$node = 'NODE_ENTITY_ID'
$box = 'LABEL_BOX_ENTITY_ID'

$statusJson = uv run cand --workspace $workspace call get_status
$statusExit = $LASTEXITCODE
$status = $statusJson | ConvertFrom-Json
$evidenceJson = @{page_number = $page} | ConvertTo-Json -Compress |
    uv run cand --workspace $workspace call get_review_evidence --input -
$evidenceExit = $LASTEXITCODE
$evidence = $evidenceJson | ConvertFrom-Json
if ($statusExit -or $evidenceExit -or !$status.ok -or !$evidence.ok) { throw '读取工作区或证据失败' }
if ($evidence.result.metadata.review_revision -ne $status.result.review_revision) {
    throw '复核版本已变化，请重新读取状态和证据'
}

$previewJson = @{
    project_id = $status.result.project_id
    expected_review_revision = $status.result.review_revision
    evidence_ids = @($evidence.result.metadata.evidence_id)
    operations = @(@{
        op = 'set_node_box'
        page_number = $page
        entity_id = $node
        associated_box_id = $box
        reason = 'Verified Label-Box ownership against the original PDF'
    })
} | ConvertTo-Json -Depth 8 -Compress |
    uv run cand --workspace $workspace call preview_corrections --input - --detail full
$previewExit = $LASTEXITCODE
$preview = $previewJson | ConvertFrom-Json
if ($previewExit -or !$preview.ok) {
    $preview.error | ConvertTo-Json -Depth 8
    throw '预览失败'
}
$preview.result
```

核对预览中的关联、CAB 测量及校验差异后，再提交。预览成功时 `preview_created` 为真且 `changes_applied` 为假。业务校验拒绝时，错误详情会标明预览和变更均未产生。Box 或 CAB 字段错误同时给出页码、实体 ID 和字段名。

```powershell
$apply = @{
    project_id = $preview.result.project_id
    expected_review_revision = $preview.result.review_revision
    preview_id = $preview.result.preview_id
    request_id = [guid]::NewGuid().ToString('N')
} | ConvertTo-Json -Compress
$apply | uv run cand --workspace $workspace call apply_corrections --input -
```

如果只遇到通信超时，保留 `$apply` 中的请求 ID 和参数，用相同请求查询成功回执。

## 局部重识别

| 操作 | 典型输入 |
| --- | --- |
| `probe_overall_page` | Overall 页号 |
| `probe_yolo` | 注册在通用 YOLO 客户端的 `tracker` 或 `box` 模型，外加 PDF 页号或本地图片路径，可带 `bbox` |
| `probe_block_table` | PDF 页号或本地图片路径。省略 `regions` 时自动定位，传入区域时直接抽取 |
| `probe_node_name` | PDF 页号和 Node `entity_id` 或 `bbox` |

区域用相对于完整输入图的左上原点归一化 `[x1,y1,x2,y2]`。PDF 图像遵循页面旋转。作业成功后从 `job.artifact.path` 读取候选，使用复核命令将所选修正写回。比例尺可在 `preview_corrections` 中用 `recognize_scale_region` 复测。

## 外部文件

`get_artifact` 支持 `source_pdf`、`page_png` 和 `stage_json`。页面图提供 `page_number`，指定 `resolution: "recognition"` 可取得与该页识别坐标对齐的尺寸。阶段 JSON 提供 `stage`，取值 `0` 至 `3`，包含应用实际保留的数据和诊断。

默认返回文件引用及 SHA-256。给 `call get_artifact` 或查询候选作业的调用加 `--out PATH` 可复制到外部目录。已有同名文件须显式传 `--overwrite`。复制完成的文件可在窗口关闭后继续使用。

证据图和元数据是会话文件，窗口正常关闭时清理。可按路径复制需要留存的原图、叠加图或元数据。`evidence_id` 随会话结束或复核版本变更失效，留存文件可供人工核对。恢复归档项目后，可用 `get_artifact(kind="source_pdf")` 返回的 SHA-256 与原文件核对内容。
