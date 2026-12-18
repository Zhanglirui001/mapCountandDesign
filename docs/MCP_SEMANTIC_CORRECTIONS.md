# CAB、Cluster、续接与项目属性纠错

## 修复诊断、效果对比与依赖批次

`get_review_evidence(native=true, bbox=..., max_size=...)` 可直接渲染 PDF 高清局部，
避免放大已有低分辨率 PNG。默认仍使用原有渲染。`image_frame` 和实际 `bbox` 标明
图像对应的整页识别坐标，证据缓存、修订号与发布守卫继续生效；`native` 必须提供 bbox。

- 阶段 2 compact context 的 `repair_worklist.groups` 保留完整作用域清单，
  `causal_groups` 只摘要共享原因；定向查询或 full context 才展开全部根因／独立复核与派生项。
  full context 的 Node／页面组保留分层计数、`causal_group_keys` 与跨作用域 `depends_on_scope_keys`。
  compact 清单按页/Node 展示；原因链接作为可选诊断，不强制增加一次根因优先复核。
  单个完整关联计划先 `preview_corrections`，检查新路径、Rows 和新增问题，修订后一次应用。
  需要候选结构明细时传 `detail="full"`；默认 compact 省略 `changed_node_details`、
  `semantic_pages`、`continuation_layouts` 及复杂 `repair_checks`，可从返回的 `details_path`
  检查同一 preview_id 的完整候选。再次预览会生成新候选，提交前须检查对应候选。
  后台比例尺完成后使用 `get_job_status(job_id, detail="full").job.preview` 读取已有候选。
  不通过部分发布发现依赖；后台计划用于多批或长时间工作，仍应先预览关联修改。
  原始问题数、计算依赖边界、证据守卫和提交操作顺序不变。根因分级不是自动修复指令。
- `get_review_evidence.metadata.repair_diagnostics` 返回页面 Node 的 CAB 原因。
  不可达时区分 `box_not_on_network`、`node_not_on_network`、`disconnected_components`
  和 `ambiguous_route`，同时返回全部 `causes`、实际 Box 吸附点、Row 交点和连通分量。
  无 CAB、缺少几何、未配对 Box 或失效续图有独立原因码。
  路由诊断复用生产寻路的吸附规则和续图虚拟计算视图，不修改识别结果或放宽容差。
  吸附段的索引明确标为计算视图索引，不能直接用于源 CAB 删除操作；同时返回段端点。
- 失败 Node 同时返回 `box_candidates`：同 INV 的候选 Box、已占用 Node、
  `exclusion_reasons`、标签匹配情况和中心距离。标签不同只作为提示；
  不把空间可配对的对象直接判为无效。候选路由未逐一计算，明确标记
  `route_evaluation: not_evaluated`；可配对不代表 CAB 已连通。
  无效 `set_node_box` 的结构化错误也附带候选诊断，且不创建预览或应用修改。
- `preview_corrections.repair_effects` 和提交回执增加只读前后对比：
  改变的路径、CAB 长度、Box 关联、手工字段、行及条目、结构计数和原 OCR 数值；
  Box 几何/标签变化、CAB 增删和索引重排；已解决问题、新增问题和新增根因数量。
  实际行模式、生产结构汇总、缓存和原 OCR 数量独立展示，避免未放置行被缓存数量掩盖。
  原 `issue_changes` 保留具体问题记录；`causality_changes` 显示同一问题的前后层级和原因链接。
  `issue_counts_by_level_before/after` 分开统计根因、派生和独立复核；
  `escalated_root_cause_count` 区分已有问题升级为根因与新产生的根因。
  未改变的行和路径不重复展开。
  紧凑响应仍保留 `repair_effects`，坐标标注为参考页识别像素。
- MCP `get_review_summary(detail="compact")` 默认只返回不一致的 Node／INV 比较、缺失 OCR 的目标和
  Tracker 总量，不发送完整 Count 导入树；`detail="full"` 和 `result_path` 保留详细数据。
  应保留已解析回执和一次最终摘要，仅为残留／新增目标或具体视觉疑点继续获取证据。
- 应用拒绝 `preview_corrections` 时，MCP 保留 JSON `ok:false` 与 `error.code/message/details`。
  客户端先检查 MCP `isError` 和 JSON `ok`，不要把协议错误文本当 JSON，也不要原样重试来读取错误。
- 后台修复计划沿用当前断点续跑、证据绑定、发布一致性和防劣化校验。
  每批检查报告也保留 `repair_effects`，计划摘要返回 `latest_effects`。
  这些信息不改变校验是否通过的条件。
- 操作上限沿用共享契约 **300**。现有依赖分组和合批机制继续使用，
  LYNX Tracker/Node 几何修改按页与同页其他修正合组，因为行距和寻路会影响兄弟 Node。
  续图关联页一并加入依赖组。IBEX 的独立 Node 仍可拆批。
  超过上限的依赖组明确拒绝，不截断、不暗中拆分。
- `repair_effects.dependency_groups` 解释各操作的原子作用域及既有执行阶段：
  源几何/元数据、CAB/Box 关系、续图、显式行结构。它不自动重排输入操作；
  同类操作的顺序及 CAB 删除索引语义保持原样。创建 Box 仍应位于引用它的操作之前。
  旧计划若不再覆盖当前计算所需的依赖范围，会在发布前要求重新生成计划。

上述字段为增量返回。证据、revision、幂等请求和原有操作参数保持兼容。

这些能力需要更新后的 MCP 服务及 GUI 程序，更新源码不会改变已运行的旧 EXE。
通过 `get_project_context.supported_operations` 和工具列表确认运行版本。
除项目属性外，下列操作全部放入 `preview_corrections.operations`，再用
`apply_corrections` 提交预览，保留项目 ID、revision、证据、审计和幂等请求规则。
每条操作必须有 `page_number` 和基于原图的 `reason`。

## 1. CAB 线段与指定路径

先获取相关页面的原图证据。`get_review_evidence.cab_segments` 返回归一化坐标和
当前版本的 `segment_index`（从 0 开始）。完整结果的 `page.cab_segments` 仍为像素坐标，
不要混用两者。

| op | 额外参数 | 含义 |
| --- | --- | --- |
| `replace_cab_segments` | `segments: [{start:[x,y], end:[x,y]}]` | 完整替换该页线段，可用于修改端点；未列出的线段会删除 |
| `add_cab_segment` | `start`、`end` | 补入经原图确认的线段，包括明确的断口连接 |
| `delete_cab_segment` | `segment_index` | 删除该版本的一条线段；索引按操作后的列表解释；删除同一证据快照中的多段时先按索引降序删除，再新增，或全量替换 |
| `set_node_cab_path` | `entity_id`、`points:[[x,y],...]` | 指定 Node 到语义 Label-Box 的路线 |
| `clear_node_cab_path` | `entity_id` | 清除指定路线，恢复自动寻路 |

所有输入坐标均为所在原始全页的归一化坐标。零长度、越界/非有限坐标会拒绝。
`add_cab_segment` 对端点完全相同（含反向）的已有线段不重复添加，可安全重试；
原有重复线段不会阻止新增或删除，也不会被自动去重，以保持续图引用索引稳定。
`replace_cab_segments` 仍拒绝重复的新列表。这里的幂等比较不包含近似坐标或重叠线段。
路径每一段都必须沿现有 CAB 线段，起点为有证据的 Node Row 连接点或受支持的 Node 边界点，终点靠近其已配对语义 Label-Box。检查测长和 Row 顺序。
不允许用穿过空白区域的折线伪造长度。后续修改线段时会重新检查指定路线；失效则
拒绝预览，需要先明确清除或修正路线。修改比例尺会重新计算自动长度，保留其他显式手工值。

## 2. LYNX Cluster / Label-Box 语义关系

`get_review_evidence.clusters` 返回 Cluster 和语义 Box 的稳定 ID、名称、归一化几何及标签框。
这些对象与普通检测框的父子归属不是同一种编辑。

```json
{
  "op": "replace_lynx_clusters",
  "page_number": 18,
  "reason": "已核对原图中的 Cluster 边界、Box 和标签",
  "clusters": [{
    "entity_id": "p18:cluster:reviewed-1",
    "name": "Cluster 1",
    "bbox": [0.1, 0.1, 0.4, 0.4],
    "boxes": [{
      "entity_id": "p18:box:reviewed-1",
      "name": "Box 1",
      "bbox": [0.2, 0.2, 0.22, 0.22],
      "label": "INV1106-LBD-01",
      "label_bbox": [0.23, 0.2, 0.3, 0.22]
    }]
  }]
}
```

这是该页 INV 的**完整** Cluster 列表，包含未修改对象。保留旧对象 ID；新对象使用唯一新 ID。
通过调整 Box 所在 Cluster 完成重新分组，通过 bbox/label_bbox 修正几何配对。
Box 必须位于 Cluster 内，ID 不能与其他页或 Node 冲突。

`set_node_box` 使用 Node 的 `entity_id` 和语义 Box 的 `associated_box_id`；传空字符串解除配对。
Box 必须属于同页 INV，不能被多个 Node 同时配对。删除仍被引用的 Box 时，必须在同批
操作中先后完成对应 Node 的解除或重新配对。该关联改变会清除旧的指定路线，再重新寻路；
其他显式手工字段保留。无法找到新路径时保留问题，并清除失效的自动长度。

### 优先使用局部 Box 操作

| op | 额外参数 | 含义 |
| --- | --- | --- |
| `add_lynx_box` | `cluster_id`、`box`、可选 `node_entity_id` | 在已有 Cluster 添加一个 Box；可在同一操作中完成 Node 配对 |
| `update_lynx_box` | `entity_id`，以及至少一个 `name` / `label` / `bbox` / `label_bbox` | 只修改指定 Box；`label_bbox:null` 清除标签框 |
| `delete_lynx_box` | `entity_id` | 只删除指定 Box；被引用时仍须同批解除或重新配对 |

`box` 与完整替换中单个 Box 的格式相同。无需重传整页的 Cluster/Box 清单，
其他对象的 ID、几何及来源信息保留。移动 Box 到其他 Cluster 或修改 Cluster 边界时，
仍使用完整替换。所有局部操作继续校验同页归属、唯一 ID、Cluster 包含关系和 Node 引用。
修改 Box 的 bbox 会清除旧的 CAB 匹配点，并重新检查 Node 的路径和长度。

局部编辑或完整替换后，仅清除相应对象已经解决的“无唯一可读标签”历史提示：
Box 已删除，或其标签在该 INV 中唯一且唯一匹配一个 Node。其他 OCR/模型失败提示保留。

### 行修正与后续重算

LYNX 的 `replace_node_rows`、`update_racking` 会标记手工行，使修正能够跨 CAB、
Box、比例尺及续图重算保留。批处理中先完成几何重建，再应用显式结构编辑；
最后从保留的手工行重新汇总 Tracker 计数，防止“行正确、缓存计数错误”。

手工行的 Tracker 数与逻辑物理数量一致时，长度检查使用复核后的行总串数，
续图片段先在虚拟视图合并再检查，并把告警定位回每个原始片段。
数量不一致时由计数校验报告冲突，暂不推断逐 Tracker 的长度分类。
原 OCR 数值不被覆盖，表格与实际结构不一致的问题仍保留。

`get_review_evidence.nodes` 同时返回 `cab_status`、Box 关联、手工字段和行信息，
可先区分未配对、不可达、缺少比例尺等状态，再决定修复对象。
这些改动不自动猜测缺失 CAB，也不提高每批操作数量限制；仍需核对原图及预览。

## 3. 跨页、旋转、比例不同的续接

`set_continuation_layout` 建立**计算视图**，不移动源检测框和源 CAB 线段。
目标是参考页已有的 Node，输入包括 `entity_id`、`alignment_confirmed:true`、`parts`：

```json
{
  "op": "set_continuation_layout",
  "page_number": 18,
  "entity_id": "p18:node:1",
  "reason": "已核对两页 MATCHLINE 标注、对应边界及设备身份",
  "alignment_confirmed": true,
  "parts": [{
    "page_number": 19,
    "source_label": "MATCHLINE A",
    "reference_label": "MATCHLINE A",
    "source_line": [0.1, 0.2, 0.5, 0.2],
    "reference_line": [0.3, 0.1, 0.3, 0.9],
    "source_region": [0.0, 0.1, 0.6, 0.5],
    "tracker_ids": ["p19:tracker:1", "p19:tracker:2"],
    "cab_segment_indices": [0, 1]
  }],
  "tracker_pairs": []
}
```

每个 `source_line` 是源页上的有向边界，`reference_line` 是参考页上对应的有向边界。
程序根据像素尺寸推导旋转、统一缩放和平移；不支持镜像、剪切或横纵不同倍数缩放。
已知两页物理比例尺时，变换必须与其一致。区域内必须完整包含指定 Tracker/CAB 线段。
任意角度旋转使用变换后的轴对齐包围框进行 Rows 计算，务必检查预览结构。

必须查看所有源页和参考页原图，提供这些页当前 revision 的证据。一个 Tracker 不能重复
参与多个 part/目标。跨页源 Tracker 必须先明确解除原 Node 归属（`update_detection` 的
`parent_id:""`），不能抢走其他设备的子项。若源 Node 只是重复识别的续接片段，应在
证据明确后使用已有操作处理空 Node 和相关表格，不能自动删除有效设备或 OCR 参考。

参考 Node 原有、未列入 part 的 Tracker 保持参考页位置。独立完整 Tracker 不合并。
仅当两个检测确定属于同一物理 Tracker 的片段时，使用 `tracker_pairs:[[参考ID,续接ID]]`；
程序检查两片段在对应边界处接触、对齐、位于两侧，逻辑数量只计一个，原始片段仍保留。

CAB 线段索引是可选的：指定的源线段在虚拟计算页中同样变换，供 LYNX 重算路径和长度。
只有 CAB 线段需要续接时可传 `tracker_ids:[]`，但每个 part 至少指定一条 Tracker 或 CAB 线段。
源 Tracker 物理 parent 保持为空，`logical_tracker_owners` 返回其虚拟归属；
`repair_checks` 区分原始片段数和逻辑物理数量。
`clear_continuation_layout` 用 Node ID 移除映射，恢复原始几何计算，源未归属问题重新出现。
需要改动已关联源设备的归属或删除它时，先清除映射，再修改并重新建立映射。

## 4. 已有项目原地修改 Project Type / EOR

使用新工具 `preview_project_context(project_id, base_revision, project_type, eor, reason)`，
不是重新导入。传入当前图纸对应的 `Harness or IBEX` / `LYNX Plus Cluster` 与 `Revamp` / `EVS`。
返回 before/after、预览 ID、保留结果提示；仍用 `apply_corrections` 提交。
此项用户元数据修正不要求图像证据或已设置安装朝向，因此可用于补救旧项目的缺失属性。

提交保留 PDF、页数、分类、提取和识别结果，写入历史及前后审计，增加 revision、使旧证据
和预览失效，并清除阶段复核记录、撤销旧的验证结论。**不会自动补跑识别，也不会把保留的
结果宣称为适用于新上下文的正确结果。** 应根据诊断重新检查必需步骤，必要时重跑相应阶段。

以上示例坐标和 ID 仅说明参数格式，不能直接用于真实图纸修复。
