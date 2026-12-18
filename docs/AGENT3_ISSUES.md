# Agent3 问题管理

## 维护入口

- `application/ai_statistics/element_recognition/issues.py`：问题枚举、级别、消息模板与生命周期。
- `service.py`：业务触发条件，以及检测、OCR、几何计算等阶段的降级处理。
- `issue_review.py`：人工编辑后重新检查受影响的问题，并同步树、标注和检测框的问题引用。
- `contracts.py`：问题数据结构、稳定标识和 `ElementRecognitionResult.all_issues`。
- `issue_causality.py`：实例级原因链接、根因/派生/复核层级和两级分组。
- `workflow.py`：运行异常和取消的边界，以及人工编辑结果的保存入口。

新增规则时，先在 `IssueCode` 和 `ISSUE_DEFINITIONS` 注册，再在拥有相关输入的业务分支调用 `create_issue(...)`。调用处传递页码、实体、框位置和模板参数，不自行选择严重级别。不需要新增规则引擎，也不要把所有业务判断搬到目录文件中。

调整已有问题的级别，修改目录；展示措辞按下文维护翻译表。IoU 和长度偏差阈值继续由业务侧的具名常量管理；IoU 提示使用实际阈值作为模板参数。

## LYNX Cluster 与 CAB

`lynx_service.py` 负责 Node–Box 关联、CAB 测量及人工修改后的问题刷新；`workflow.replace_element_result` 在接收人工编辑结果时同步这些问题。

| 问题代码 | 基础层级 | 触发条件 |
| --- | --- | --- |
| `lynx_provider_unavailable` | Root cause / 执行记录 | 按 Cluster、Label–Box、Label OCR、CAB、Scale、Preview 组件记录结构化诊断；同组件同错误类型合并 |
| `node_box_unmatched` | Review finding / 可派生 | Node 未关联到唯一有效 Box |
| `box_node_unmatched` | Review finding / 可派生 | Box 尚未关联 Node |
| `cab_path_unreachable` | Review finding / 可派生 | Node 边界到关联 Box 的 CAB 路径不连通 |
| `cab_rows_from_local_geometry` | Review finding / 可派生 | 依据局部 CAB 推算了 Racking Entries，完整路径仍待确认 |
| `cab_connectivity_review` | Review finding | 同页多个 Node 的 CAB 路径待确认，集中复核连通性和 Node–Box 关联 |
| `page_scale_missing` | Review finding / 可派生 | 缺少有效逐页比例尺，长度保持空值 |
| `page_scale_coordinates_mismatch` | Root cause | 比例尺或接口的坐标帧与原始渲染页不一致 |
| `cab_row_unreachable` | Review finding / 可派生 | 无法生成 Racking Entries；原因参数区分 Tracker 分类缺失与几何/极性证据不足 |

存在完整路径时，Row 的自动落点取自 Node 边界到 Box 的 CAB 路径。CAB 在 Node 框内侧提前结束时，先沿原方向补齐到框边（最多一个 Box 符号的尺寸）。Box 附近的转向把某排甩在路径之外时，改用该排自身在 Box 连通 CAB 网络上的唯一交点。两者都不成立才报 `cab_row_unreachable`。

缺少完整路径时，局部估算提示归到同页同一 Node 的 `cab_path_unreachable` 或 `node_box_unmatched` 下。没有上游问题时，估算提示单独保留。若同页有多个 Node 路径不通或仅有局部估算且未匹配 Box，生成一条页级复核摘要。只有组内存在未匹配的 Node 时，才把同页待匹配的 Box 一起列入。分组不推断配对关系，也不补线或写入测量值。摘要单独计入完整列表，每次刷新按剩余问题重建，剩余不足两个 Node 时自动撤掉。

关系和比例尺修改后重检结果问题，删除 Box 不删除 Node。人工修改 Row 后，其 offset 不再由 CAB 自动覆盖；对应 Row 的自动几何提示随输入更新。执行记录继续保留。多 Box 提示是独立复核项。

## 页面归属与 INV 重名

每张阵列布置图固定对应一个独立 INV 分支，Node 及其 Rows、检测标识和几何来源始终保留在原页面分支中。不同页面识别到同名 INV 时也不合并；`duplicate_inv_name` 为每个冲突分支生成一个独立复核项，显示名称和全部冲突页码，支持定位到各自页面。

重名比较忽略大小写、空格、分隔符和可选的 `INV` 前缀；空名称不算重名。人工修改 INV 名称或删除分支后重新检查，清除已解决的告警。Agent4 的表格比较与导航继续按页面或识别标识区分这些同名分支。

## Node 排间距异常

`node_row_pitch_outlier` 是独立复核项。识别完成后，按每个 Node 原始 Tracker 检测框调用 `group_rows`，取得生成 Row 编号和 Box 位置时使用的排距估计。使用同一 INV 分支内各可测 Node 的排距中位数作为参考。偏差严格超过 30% 时在该 Node 上生成提示，携带页码、Node 标识和框位置，供问题列表定位及预览着色。阈值由 `AGENT3_NODE_ROW_PITCH_TOLERANCE` 配置项管理。

单排、没有 Tracker、没有识别标识或页面来源的 Node 不参与；至少需要两个可测 Node。检查比较的是像素排距估计，同名的其他页面分支不参与本分支的基准。均值包含被检查的 Node，因此少量样本的差异可能使多个 Node 同时报错，提示用户复核，不自动修改排距或 Row。

人工复核时按当前 INV 分组重新计算本规则并替换旧提示，删除 Node 后不再保留它的告警。仅修改 Node/Row 名称或手工排结构不会改变原始检测排距，相关告警继续保留；重新识别或更新检测数据后才会重新测量。

## 国际化

`create_issue` 保存英文诊断消息及结构化 `params`，不读取 UI 语言。UI 使用 `format_issue_message(issue, tr)` 在显示时翻译，所以已有结果可以直接切换语言，后台子进程也不依赖 GUI 翻译状态。

三种语言的文案位于 `i18n/translations/{en_US,zh_CN,pl_PL}.json`，键名为 `ai_statistics.element_recognition.issue.<code>`。修改展示文案时更新翻译表；目录中的英文模板作为诊断消息和缺少翻译时的回退。新增规则需要同时补充三种语言，模板参数名及数字格式应保持一致。

问题搜索支持当前语言提示、原始英文消息和问题代码。代码、定位标识和忽略状态不受语言影响。第三方服务返回的错误详情保持原文，前面附上翻译后的操作失败说明。旧结果缺少参数、未知代码或模板格式错误时回退到原始消息。

JSON 导出新增 `params` 字段，保留英文 `message` 供诊断；参数可随 Agent3 子进程结果一起传输。

## 问题列表操作

问题列表右键菜单的“复制此问题”把该条问题写入剪贴板：第一行与列表显示的正文一致，第二行为问题代码、页码与识别标识（已忽略的问题附“已忽略”）。两行都取当前界面语言，复制不改变忽略状态；忽略/恢复仍由同一菜单的第二个菜单项完成。

## 因果层级与运行失败

`root_cause` 表示当前可处理的上游原因，`derived_impact` 表示由 `cause_key` 链接的下游影响，`review_finding` 表示没有已证明上游原因的独立复核项。层级属于问题实例，不属于固定错误码；同一错误码可随当前证据改变角色。

Issues 窗口默认只显示根因组和独立复核组，角标统计未忽略组数。勾选“显示派生影响”后展开下层观察；搜索可匹配根因、派生项、阶段和原始诊断。原始观察全部保留，不因折叠而删除。

每次结果刷新都会重算因果链接。原因消失后，条件仍成立的问题会重新成为独立复核组，而不是随原因一起被删除。

检测到 Matchline 时，同页的结果问题默认归到 `matchline_detected`，不再另建 CAB 摘要。已有关联的派生项保留直接原因，展开后同组显示。执行失败及其已有派生链仍单列，无页码的项目问题和其他页面不受影响。

输入非法、无法生成任何 Node、子进程退出等不能继续执行的情况，仍走异常路径，由工作流标记 `FAILED`。用户取消单独处理。此次修改没有改变识别时的触发条件、级别或工作流阻断策略。

`EXECUTION` 问题记录检测/OCR/复核调用失败，人工修正结构不会删除这些执行记录。`RESULT` 问题随其输入的编辑而更新；与本次编辑无关的检测证据继续保留。

## 存储和读取

页面问题仅存于 `page.issues`；跨页问题存于 `result.issues`。读取完整列表、统计总数或提供 UI 数据，统一使用 `result.all_issues`。它也能读取旧结果中重复存于根和页面的问题，并优先采用页面版本。

JSON 导出仍按页面/项目分别保存问题，根级 `issues` 不再重复包含页面问题。消费导出的程序应读取这两个作用域。

问题标识为 `(code, page_number, entity_id)`，不含文案、严重级别或坐标；改提示文案不会重置 UI 的忽略状态。同一页、同一对象、同一代码应聚合为一条问题。新增不同对象的问题必须提供不同的实体标识。

`RecognitionIssue` 必须提供 `stage` 和 `level`；生产规则使用 `create_issue` 从目录取得基础值，再由因果解析器设置实例级 `cause_key`。

## 人工编辑后的处理

- 修改已有识别 Node 的名称或组串表：重新检查页面内重名和表格匹配；名称被修正后清除占位名提示。
- 修改已有识别 Node 的排结构或 OCR 参考数量：重新检查当前排结构的 Tracker/组串数量，不覆盖 OCR 来源值。
- 修改 INV 名称：清理已解决的名称歧义和跨页重名，并重新匹配 Agent2 名单。
- 修改 Box 位置：清除对应的单排位置歧义。不会将缺少 Box 检测或重叠检测框当作已经修复。
- 应用组串表并重建几何：保存新产生的问题，替换旧几何问题，并重新检查 Tracker 长度偏差。
- 删除识别 Node：移除它及下属检测对象的结果问题，保留执行失败记录。

没有识别标识/页面来源的纯手工 Node 不参与页面检测问题的刷新，其业务数量仍由 Agent4 校验。检测框重叠、未归属对象等问题在仅编辑结构时保留，因为原始检测数据没有被修改。以后若增加检测框编辑功能，应在该编辑入口重算这些规则。

## 验证

Box 检查由 `box_review.py` 统一计算。识别完成时写入问题，纠错后只刷新修改页；MCP 读取问题和完成检查时也会检查旧结果的当前几何，无需重跑识别。具体规则包括无有效本页归属、Node 缺少或包含多个 Box、Box 重复框（IoU 严格大于 30%），以及位于所属 Node 边界外的自动归属。多个 Box 和重复框为独立复核项。

## MCP 与 CLI

`list_review_issues` 使用 `level`、`stage` 和 `view=groups|flat`。默认 `groups` 返回 `{root, derived, derived_count}`，并在过滤和分组后分页；`flat` 返回全部原始观察。`total` 是顶层结果数，`total_observations` 是匹配的原始观察数。

阶段 2 compact context 的 `repair_worklist.groups` 保留全部 Node／页面作用域、错误码与观察总数；
`causal_groups` 只摘要有派生影响的共享原因，避免重复展开独立复核项。
顶层 `issue_counts_by_level` 保留三种角色的总数，非空 `depends_on_scope_keys` 提供跨作用域链接。
`total_causal_group_count` 是完整因果组数；详细观察用定向 `list_review_issues` 或 full context 查询。

full context 的 `repair_worklist.causal_groups` 提供完整的根因／独立复核组和派生观察，
每条观察携带稳定身份、`level`、`stage`、直接 `cause_key` 和所属 `scope_key`。
组内的 `scope_keys`、`page_numbers`、`node_ids` 表示该因果组影响的实际对象范围；
顶层和 Node／页面组的 `issue_counts_by_level` 分开统计三种角色，原 `issue_count` 仍是原始观察数。
Node／页面组的 `causal_group_keys` 指向因果组根问题，`depends_on_scope_keys` 只记录跨作用域的直接原因链接。
根因作用域优先列出，其次是独立复核作用域，最后是仅含派生影响的作用域。
这些顺序和链接用于取证与规划，不是新增的原子批次边界，也不自动重排操作。

先核查根因与独立复核项，合并所有已具备证据和明确操作的修复。
只有当派生项的判断依赖上游修复结果时才暂缓它；修后只复查残留、变化或新增目标。
不能因根因数归零跳过独立复核，不能把历史执行失败当作可用结构编辑消除的问题。
详细原始记录继续使用 `list_review_issues` 查询，无需为规划重复获取整份问题列表。

`issue_changes.causality_changes` 和 `repair_effects.causality_changes` 返回同一稳定问题在修复前后的
层级、阶段或原因链接变化，`issue_counts_by_level_before/after` 返回两侧原始观察数。
`introduced_root_cause_count` 仍只统计新身份的根因；`escalated_root_cause_count` 单独统计已有问题升级为根因。
派生项成为独立复核或根因不等于问题消失；完成条件和后台计划的防劣化规则保持不变。

MCP `get_review_summary` 默认 compact：保留未通过的 Node／INV 比较、缺失 OCR 的 Node、
Tracker 总量及修复完成状态，不重复发送完整 Count 导入树。`detail=full` 读取全部比较和修改记录，
完整导出仍位于 `result_path`。CLI 紧凑输出复用同一比较摘要，重复压缩不会丢失原始比较计数。

标签诊断可以合并多个 `occurrences`。只有每个明确目标都经语义编辑复核，且当前标签唯一匹配 Node
或目标已作为重复 Box 显式删除时，才从活动问题归档到 `raw.resolved_execution_issues`。
已复核目标记录在 `raw.reviewed_label_box_ids`，支持跨批完成；无法解析的目标及服务异常继续保留。
这不会清除其他执行失败，不放宽结构、归属、数量或原图证据校验。

`repair_checks.box_review_queue` 包含页码、实体 ID、问题代码和原因；未解决的 Box 问题会产生 `unresolved_box_review`，阻止 `repair_complete`。队列也写入人工接手文件。总数吻合不能替代 Box 归属检查。

外置 Box 可能是合法符号。依据原图核实后，可用 `update_detection` 显式提供 `parent_id`（允许保持当前父节点）确认归属；该证据支持的操作保存 `codex:box-parent-reviewed` 来源。只修改 bbox 不代表确认归属。多个 Box 必须分别判断为重复检测、误检或归属错误，再选择删除或重新归属；缺失 Box 必须找到原图符号后补录，手工修改 Box 排位置不代表补回检测。

`tests/test_agent3_issues.py` 覆盖目录约束、稳定标识、旧结果去重、人工编辑修复和执行记录保留。`tests/test_agent3_inv_ownership.py` 覆盖页面独立归属及 INV 重名的新增和清除。`tests/test_agent3_row_pitch.py` 覆盖 INV 排距中位数、单排排除、同名分支隔离及复核刷新。几何与 UI 测试覆盖表格错误的新增/消除、检测框引用同步和忽略状态。保留原有识别、降级、工作流、导出和取消测试以防行为回归。
