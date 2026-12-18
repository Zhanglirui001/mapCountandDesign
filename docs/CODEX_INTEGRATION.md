# Codex 接入、识别与复核

CAB 线段/指定路径、LYNX Cluster/Label-Box 配对、跨页旋转缩放续接，以及已有项目属性
原地修正已提供 MCP 操作。参数与约束见 [语义纠错接口](MCP_SEMANTIC_CORRECTIONS.md)。

MCP 与 `cand` 可直接执行当前任务中的导入、纠错和阶段确认。导入 PDF 需要提供
**Project Type** 和 **EOR**。可从已提供的项目设置、项目记录或图纸依据取得这些值。
MCP 在缺少图纸属性时可打开表单。客户端不支持表单时，`requires_user_input` 返回有效选项。
取消或拒绝表单后，本次操作结束。已导入的项目可用 `preview_project_context` 与
`apply_corrections` 原地更新。表单提交仍针对发起时的窗口，并检查相关版本。

同类识别错误可用独立脚本按规则生成批量操作，复用现有 MCP 的证据、预览和审计接口。
使用方法见 [脚本批量纠错](BATCH_CORRECTIONS.md)，默认仅预览，提交需执行独立命令。

局部结构修正也可通过 `preview_corrections` → `apply_corrections` 完成：

明确标有 MATCHLINE 的同页分段布局可用 `set_matchline_layout` 专门修正：传目标 Node、`matchline_confirmed=true`、两侧原图标签 `reference_label`/`continuation_label`、两条对应边界 `reference_line`/`continuation_line`（归一化 `[x1,y1,x2,y2]`，水平线允许 y1=y2、垂直线允许 x1=x2）和两侧互不重叠的区域 `reference_region`/`continuation_region`。程序将 continuation 边界平移到 reference 边界，仅在计算视图中还原连续布局，重算 Row、偏移与 Box position，原始检测坐标保持不变。适用范围为同页、同尺度、平行且位于对应区域相反边缘的边界，不自动猜测旋转、缩放或跨页配对。

两段检测明确属于同一条物理 Tracker 时，额外传 `tracker_pairs: [[reference_tracker_id, continuation_tracker_id]]`；程序校验片段接触边界且拼接后对齐，每个 ID 只能使用一次。未明确配对的完整 Tracker 不会自动合并。先用已有 MCP 操作确认并修正 Node 归属，再设置拼接关系。不得仅根据虚线、总数差异或 Row40/Row78 等跳号启用。普通页面继续使用原逻辑。

关系保存在结果 `raw.matchline_layouts` 和修正审计中；后续几何或表格重建复用该关系。`clear_matchline_layout` 可针对单个 Node 撤销并恢复原页面坐标重建。预览和回执的 `repair_checks.matchline_nodes` 列出原始片段与物理 Tracker 的对应，`detected_trackers` 保留原始检测数量，`logical_detected_trackers` 是明确配对后的物理数量，不应删除原始片段强行对齐计数。上述能力需使用更新后的运行程序。

- `update_node_properties`：传 `page_number`、Node 的 `entity_id`，以及 `box_position`、`panel_orientation`、`offset_snap_step_strings` 中需要修改的字段。`box_position` 是兼容输入名，实际更新 `special_row`，不移动检测框。LYNX 从内部 CAB 远端朝内外部交界起数，取对齐 Row 的 1-based 编号；CAB 横跨线延伸出 Node 时为 0，不能唯一对齐时保留待评。旧工程/人工小数可保留。方向/步长重算只作用于目标 Node。
- `replace_node_rows`：传 Node 和完整 `rows: [{row_id?, name, entries: [{rackings, length_str}]}]`。用于增删、排序、合并行或调整行内条目；保留现有行的 `row_id`，新行省略 ID。未传入的行会移除。
- `update_racking`：传 Node、`row_id`、从 0 开始的 `entry_index`，以及 `rackings` 和/或 `length_str`，局部修改单个条目。

行 ID、条目、Node 当前属性由 `get_review_evidence` 返回。需要检查候选 Rows/路径时，使用 `preview_corrections(detail="full", ...)` 获取 `changed_node_details`、`semantic_pages`、`continuation_layouts` 及详细 `repair_checks`。默认 compact 会省略这些明细，可读取返回的 `details_path` 检查同一个 `preview_id`；再次调用预览会生成新候选，不能把已检查旧候选当作新候选的检查结果。后台比例尺任务完成后，使用 `get_job_status(job_id, detail="full")` 读取已有的 `job.preview`，不会重跑识别。

所有操作都有明确参数 schema，继续执行页面证据、revision、预览和审计检查。结构编辑在同批检测几何重建后按顺序应用；不修改原始检测、OCR 参考值或其他 Node。后续修改同一 Node 的几何/串数仍可能重建其 Rows，应检查预览并在需要时同时提交结构修正。这些操作不建立跨页片段续接模型。

名称、检测框、归属和上述结构编辑优先使用 MCP；只为运行版本缺失的具体能力使用 GUI。更新源码或 Skill 不会更新已部署 EXE，打包版需重新构建并更新配置后才具有新接口，不应为升级而重启未保存的图纸窗口。

本文面向 Windows 打包版 Count and Design。一个 EXE 同时提供桌面界面和 MCP 服务，无需安装 Python、uv 或项目源码。

接入后，可以在本地 Codex 桌面应用、CLI 或 IDE 扩展中要求：启动 Count and Design → 导入 PDF → 执行识别 → 查看疑点原图 → 提交修正。应用负责重算、保存修正记录和刷新界面。

## 首次接入：按这 5 步操作

### 第 1 步：放置桌面 EXE

把打包后的 EXE 放在准备长期使用的位置。下文以本次生成的文件为例：

```text
C:\Projects\count-and-design\dist\Count and Design v1.7.10.exe
```

实际位置或版本号不同时，修改下方 `command` 为实际 EXE 的绝对路径。移动 EXE 或升级后文件名变化，也需要同步更新该路径。

本地 MCP 推荐使用目录包（构建命令末尾加 `-- --onedir`）。目录包的 EXE 和
旁边的 `_internal` 目录必须一起部署，不能只复制 EXE。可将它们一起放到原安装
目录，保留原 EXE 名称和 MCP 配置路径。目录包直接读取依赖，避免单文件包每次
启动展开全部模型和 DLL；在磁盘较慢或文件检查开销较大时，这一步可能耗尽 MCP
启动等待时间。默认单文件构建仍用于现有发布和自动更新流程。

### 第 2 步：打开 Codex 配置文件

在 PowerShell 中执行：

```powershell
notepad "$env:USERPROFILE\.codex\config.toml"
```

如果目录或文件不存在，可以创建 `.codex` 文件夹及 `config.toml`，避免保存成 `config.toml.txt`。如果设置过 `CODEX_HOME`，编辑该目录中实际使用的 `config.toml`。

这里修改的是用户目录下的 Codex 配置。直接在 ChatGPT 网页填写本地配置不会生效。

### 第 3 步：添加或替换 Count and Design 配置

已有 `[mcp_servers.count-and-design]` 时，替换整个旧表，并删除对应的 `[mcp_servers.count-and-design.env]` 旧子表。保留其他 MCP 服务和 Codex 设置，不要重复添加同名表。

```toml
[mcp_servers.count-and-design]
command = 'C:\Projects\count-and-design\dist\Count and Design v1.7.10.exe'
args = ['--mcp']
startup_timeout_sec = 120
tool_timeout_sec = 180
```

直接保留示例中的英文单引号和反斜杠。可复制仓库中的 [打包版 MCP 配置示例](../integrations/codex/mcp-config.packaged.example.toml)。

| 配置项 | 作用 |
| --- | --- |
| `command` | 启动包含 MCP 服务的桌面 EXE，必须使用实际绝对路径 |
| `args` | `--mcp` 让同一个 EXE 以 STDIO MCP 服务模式运行 |
| `startup_timeout_sec` | MCP 服务启动等待时间，单位为秒 |
| `tool_timeout_sec` | 单次工具调用等待时间，单位为秒 |

从源码版迁移时，移除旧的 Python 启动路径、模块参数、`cwd` 和 `COUNT_DESIGN_PROJECT_ROOT`；打包版默认不需要这些设置。

MCP 接入配置不需要额外填写 OpenAI API Key。实际识别仍依赖应用的 OCR、LLM、Embedding 服务配置及本地模型。打包版支持读取内置配置，也支持通过 EXE 旁的 `.env` 覆盖配置；`.env` 中的非空值优先，进程环境变量仅在 `.env` 未提供该配置时作为回退，启动时状态栏会提示回退的配置项。

### 第 4 步：保存配置并重启 Codex

保存后完全退出并重新打开 Codex；若使用 IDE 扩展，重启扩展或重新加载窗口，然后新开一个本地聊天。

两种应用启动方式都支持：

- 先双击 EXE，再让 Codex 调用 `start_session` 连接当前窗口。
- 直接让 Codex 调用 `start_session`，应用尚未运行时会自动启动。

Codex 根据配置启动 MCP 服务；注册 MCP 本身不会立即打开桌面窗口。双击 EXE 会自动开启私有本地应用桥接，无须另外启动服务或配置 HTTP 端口。

### 第 5 步：发送一句话验证接入

在新的 Codex 聊天中发送：

> 请调用 count-and-design 的 start_session，连接或启动 Count and Design，并告诉我是否连接成功。

成功时，工具返回包含 `window_id`、`project_id`、`revision`、`page_count` 等字段的状态。没有选中窗口时，`start_session()` 连接唯一已打开的窗口，或在没有窗口时新建一个；已有多个窗口时，必须明确选择。选中窗口后，重复调用会复用该窗口。

应以实际工具调用及返回结果为准，仅回复“可以启动”或输出命令不能证明接入成功。

## 多窗口与识别队列

每次普通双击 EXE 都会新开一个独立窗口。每个窗口拥有独立的桥接地址、项目状态和复核数据。工具通过 `list_sessions` 获取窗口 ID。

同一个 Codex 会话可使用以下工具管理窗口：

| 调用 | 行为 |
| --- | --- |
| `start_session(new_window=True)` | 新建独立窗口，并将后续工具调用指向该窗口 |
| `list_sessions()` | 列出当前可连接窗口的 ID、项目/PDF 状态和当前选择 |
| `start_session(window_id="列表中的 ID")` | 切换到指定窗口，后续导入、识别和修正均针对该窗口 |
| `start_session()` | 复用本 MCP 会话已选窗口；首次连接存在多个窗口时要求明确选择 |
| `cancel_recognition()` | 取消当前所选窗口中排队或运行的识别阶段 |

例如可以告诉 Codex：“新建两个独立窗口，分别导入 A.pdf 和 B.pdf，并依次提交识别。”Codex 应记住每份图纸对应的 `window_id`，切换后核对 `project_id`，再继续操作。预览和提交修正期间应保持选中同一窗口。

Agent1、Agent2 在各窗口独立运行。为限制内存叠加，Agent3 跨窗口共用 FIFO 队列，同时只运行一个，其余等待。窗口一运行 Agent3 时，窗口二仍可立即运行 Agent1 或 Agent2；窗口二提交的 Agent3 则显示排队。同一窗口同时只运行一个阶段。一个任务是当前 PDF 的一个阶段；阶段内部仍按现有规则处理多页。界面按钮和 MCP 调用遵循相同规则。

`start_recognition` 接受请求后立即返回 `job_id`，通过 `get_job_status(job_id=...)` 查询。`job.status` 区分 `queued`、`running`、`completed`、`failed` 和 `cancelled`；`queue_position` 表示当前阶段所属队列的前方任务数，运行时为 0。Agent3 的前方任务可以来自其他窗口，Agent1/2 不受该共享队列影响。取消按钮可移除等待中的任务。

运行任务完成、失败或取消且工作线程实际停止后才释放名额；关闭等待窗口会移除其排队任务。进程异常退出留下的失效队列项会在后续调度时清理。Codex 看图、复核和修正不占识别名额。等待期间不能替换该窗口的 PDF；可取消等待，或切换到其他独立窗口操作。

Agent3 子进程会监测主窗口进程的退出，并持有独立的任务租约；即使主窗口崩溃，子进程实际退出前仍不会放行下一任务。数据库暂时被占用时，等待中的任务会保留位置并自动重试，取消操作不依赖数据库写锁。排队期间可以浏览已开放阶段，任务开始时自动切回原来提交的识别阶段。

## 接入成功后，如何开始识别

### 方式 A：在应用窗口选择 PDF

双击 EXE，或通过 `start_session` 打开应用，然后在该窗口上传 PDF。上传完成后回到 Codex，说：

> 我已在 Count and Design 中上传 PDF。请读取当前项目上下文，执行识别，查看疑点的原图，自动修正证据明确的问题，并报告修改内容和剩余问题。

### 方式 B：把本地 PDF 路径告诉 Codex

例如发送以下内容，把示例路径替换成真实存在的文件：

> 请使用 count-and-design 工具导入 `C:\drawings\project.pdf`，执行识别，然后查看疑点原图并修正证据明确的错误。不要为了让数量相等而强行补框，最后给出修改摘要和剩余问题。

不必自己输入 `import_pdf`、`preview_corrections` 等 JSON 参数，Codex 会根据工具说明调用。导入前先调用 `list_sessions`，复用已选中的空窗口或目标明确的唯一空窗口；无窗口时调用 `start_session()`。明确要求另开窗口或目标窗口已有 PDF 时才新建窗口；多个窗口目标不明确时，用 `start_session()` 请求选窗表单。使用 MCP 的 `import_pdf` 导入，不通过鼠标点击上传对话框。沿用用户已明确提供的 Project Type/EOR（如 Harness-Revamp），不重复询问。`import_pdf` 默认拒绝覆盖已导入的 PDF，即使尚未开始识别；只有明确要求替换当前图纸时才传入 `replace_existing=True`。同一路径重复导入也受此保护。

导入缺少或无效的 Project Type/EOR 时，工具返回 `requires_user_input` 和缺少项的选项，不再请求原生 MCP 导入表单。Codex 使用客户端提问工具收集缺少项，等待明确提交后携带完整参数重新导入；没有提问工具时在聊天中询问。沿用已经明确提供的有效选择，用户取消则停止。

在 Agent2 审阅时从项目设置或图纸依据取得面板安装方向。可选 P-N（正极朝北）、P-S（正极朝南）、P-E（正极朝东）、P-W（正极朝西）、P-B（正极朝汇流箱）、N-B（负极朝汇流箱）。通过 `confirm_stage_review(stage=1, panel_orientation=<方向编码>, ...)` 保存后继续。该方向是 Agent3 计算所需的项目参数。

### 自动安装配套复核 Skill

MCP 提供操作能力，Skill 规定复核流程。Count and Design 的 GUI 和 MCP 服务启动时都会检查当前用户的 `count-design-review` 技能目录，缺失时自动安装完整文件夹，包括 `SKILL.md`、`agents` 和所有 `references` 文档。源码运行、Python wheel 和按本仓库 spec 重新构建的 EXE 均支持此行为；旧 EXE 需要重新打包才会获得此能力。

默认安装位置：

```text
%USERPROFILE%\.codex\skills\count-design-review\SKILL.md
```

如果启动进程设置了 `CODEX_HOME`，则安装到 `CODEX_HOME\skills\count-design-review`。它是 Codex 的进程环境变量，不从应用的 `.env` 读取。应用与 Codex 应在同一用户下运行，并使用相同的 `CODEX_HOME`。

已有同名目录会原样保留，不自动更新或覆盖用户修改。复制失败不会阻止应用启动，日志会记录原因；解决权限或资源问题后，下次启动会重试。安装不修改 Codex 的 MCP 连接配置，MCP 仍需按前文接入。安装完成后重启 Codex 并新开聊天，以便发现新技能，然后可明确要求使用 `count-design-review`。

需要手动安装时，将仓库的 `integrations\codex\skills\count-design-review` 整个文件夹复制到上述技能目录，保留全部子文件。

## 常见问题：先按现象排查

| 现象 | 检查方法 |
| --- | --- |
| 提示 EXE 不存在或无法启动 | 确认 `command` 指向实际 EXE，检查文件移动或版本文件名变化，并确认使用本次支持 `--mcp` 的打包版本。 |
| 提示 TOML 重复定义或配置解析失败 | 只保留一个 `[mcp_servers.count-and-design]`，删除旧 `.env` 子表；检查中文引号或 `.toml.txt` 扩展名。 |
| 仍提示 Python 或模块不存在 | Codex 仍在使用旧的源码配置；按第 3 步替换配置，重启 Codex 并新开会话。打包版无需安装 Python。 |
| Codex 找不到 `start_session` | 检查是否编辑了实际使用的用户配置，以及配置是否保存、Codex 是否完全重启。 |
| MCP 已连接，但应用未启动 | 让 Codex 实际调用 `start_session`。只有 MCP 握手不会打开应用窗口。 |
| `start_session` 报启动失败 | 查看 `%LOCALAPPDATA%\CountAndDesign\runtime\windows\<实例目录>\app.log`，或工具错误中给出的完整日志路径；双击启动的应用不一定生成该文件。 |
| 窗口打开了，但识别失败 | 查询 `get_job_status` 的具体错误，再检查应用服务配置、本地模型和 OCR/LLM/Embedding 连接。 |
| 已有多个窗口，提示选择窗口 | 调用 `list_sessions`，核对 PDF 与项目后，使用 `start_session(window_id=...)` 选择。 |
| 某个窗口一直显示排队 | 查询该窗口的 `get_job_status`。前方阶段结束后会自动开始；如需放弃，调用 `cancel_recognition` 或在该窗口点击取消。 |
| 手动修改后出现 revision 冲突 | 让 Codex 重新读取当前证据并生成修正预览。 |

不要在普通终端用 `--mcp` 检查窗口是否出现：该模式等待 MCP 客户端的 STDIO 消息。日常打开界面直接双击即可，完整接入按第 5 步验证。

## 运行数据与更新

Windows 打包版的每个普通窗口默认在 `%LOCALAPPDATA%\CountAndDesign\runtime\windows\<实例目录>` 存放运行数据。源码窗口默认使用 `.codex-runtime/windows/<实例目录>`。

- `bridge.json` 保存本地桥接地址、进程和窗口标识，正常关闭时删除。
- `app.log` 记录由 MCP 启动的桌面进程的标准输出和错误输出。
- `count-and-design-review-*/<project_id>/` 保存本次会话的证据图片、纠错记录和复核汇总，正常关闭时清理。跨会话交接时，请在关闭前复制工具返回的文件。

历史项目库独立保存在 `%LOCALAPPDATA%\CountAndDesign\projects\history.sqlite3`。保存后的图纸、识别结果和 Count 项目可从 History Projects 打开。规则见 [历史项目存储](project-history.md)。

Agent1/2 的租约默认位于 `%LOCALAPPDATA%\CountAndDesign\recognition-queue\windows` 的各窗口子目录，Agent3 使用同一根目录下的 `agent3` 共享队列。`COUNT_DESIGN_QUEUE_DIR` 可覆盖租约根目录。调试时可用 `COUNT_DESIGN_BRIDGE_FILE` 固定发现路径，相同路径只对应一个窗口。

更新 EXE 前先保存项目，并复制需要留存的复核文件，再关闭应用及对应 MCP 会话。替换文件后检查 `command` 路径并重启 Codex。需要继续项目时，从 History Projects 打开已保存的进度。若使用自行安装的复核 Skill 副本，也应更新该副本。

## 源码开发与重新打包

开发者使用的 Python 接入配置、依赖安装、调试和打包命令已移至 [源码开发接入说明](CODEX_SOURCE_DEVELOPMENT.md)。普通打包版用户按本文的 EXE 配置操作即可。

## 开发参考：一次完整工具调用

当前 MCP 工具完整清单见 [工具与业务映射](CODEX_MCP_AGENT_ARCHITECTURE.md#mcp-工具清单与业务映射)，以运行实例的 `tools/list` 为准；包括批量 INV 重命名及后台修复计划工具。语义 op 不单独计为工具。下面的参数示例供开发和排查使用，普通用户可以直接通过上面的自然语言提示词操作。

1. `start_session()`：连接已有桥接实例或启动带界面的实例。
2. 在应用上传 PDF，或调用 `import_pdf(path="绝对路径", project_type="Harness or IBEX", eor="EVS")`，传入图纸对应的项目类型和 EOR。已有项目可用 `preview_project_context` 原地调整。
3. `get_project_context()` 查看目标、Tracker 定义和业务规则。
4. `start_recognition(stage="all")` 启动下一阶段，通过 `get_job_status(job_id)` 查询进度。显式 stage=0/1/2 分别运行分类、Overall 信息、Layout 元素。Agent2 确认时通过 `panel_orientation` 提供图纸的安装方向，输入提示会列出有效方向。可从项目资料或图纸读取所需信息。
5. `list_review_issues()`，随后 `get_review_evidence(page_number=12)`。工具返回真实 MCP ImageContent 原图和标注图，以及当前 revision、实体、表格与 evidence_id。小符号使用 bbox 请求局部图片。
6. 提交预览，例如：

```json
{
  "project_id": "从上下文读取",
  "base_revision": 17,
  "evidence_ids": ["从图片工具读取"],
  "operations": [
    {
      "op": "add_detection",
      "page_number": 12,
      "kind": "Tracker",
      "bbox": [0.21, 0.35, 0.24, 0.62],
      "parent_id": "从检测数据读取的 Node ID",
      "reason": "原图存在一条独立 Tracker，现有检测框遗漏"
    }
  ]
}
```

7. 检查预览的 changed_nodes、issues 和 validation，再以同一 project_id/base_revision 调用 `apply_corrections(preview_id=..., request_id="本次唯一标识")`。
8. `get_review_summary()` 输出修正记录、剩余疑点、Agent4 比较和保存路径。

## 三个 Agent 怎样核验和写回

流程为：Agent1 → Codex 核验分类 → Agent2 → Codex 核验基础数据 → Agent3 → Codex 定位与修正 → Agent4 校验。

默认采用快速结果审阅：直接读取已有识别结果，先列出“页码、可疑点、原因”，正常页不重复看图。用户只要疑点清单时，输出清单即结束；需要确认或修正具体疑点时，才读取对应原图或局部截图。不得把“已根据结果筛查”描述为“已逐页核对原图”。

**Agent1：** `get_project_context().agent1_review` 返回 `overall_pages`、`layout_pages`、每页 score/threshold/category_scores、临界分数候选页（范围由 `CLASSIFICATION_REVIEW_MARGIN` 控制）、Layout 中断页和边界邻页。`suspicious_pages` 附带疑点原因，`review_pages` 仅含中断页和近阈值页，汇总待复核页。先查阅 Array Layout 中断页的原图，依据原图更正分类。确为其他类型的中断页需提供当前证据和 `gap_resolutions`。临界分数页可选择性复核，跳过时省略 `threshold_review_decision`。显式传入 `reviewed` 时，当前证据须覆盖所有临界分数页。分类分数来自 embedding 相似度，边界邻页与连续性可协助判断。

GUI 提示阵列布置图页码通常连续，建议到对应页码复核。用户可选择「返回并检查」，回到分类页面查看和修改；也可明确选择「保留当前分类并继续」进入 Agent2。审阅记录以 `user_accepted_layout_gaps` 单独保存接受的页码，不声称已逐页查看原图。该选项仅接受 GUI 用户操作，MCP/CLI 仍需原图证据与逐页说明。

快速调用：使用 `get_project_context(detail="compact", stage=0)`，保留所有页面和疑点信息，每页只返回前三个分类候选；`detail="full"` 可读取全部候选及原始诊断。`stage=1/2` 分别只加载 Agent2/3 的复核区段，省略 stage 则返回所有区段。Agent2 extraction 仍保留完整结构。

同一会话和 revision 下，已查看原图的 evidence_id 可以复用，`available_evidence` 列出当前仍有效的 ID。后续“修改刚才四页”只需确认版本、复用证据、批量预览、提交；无须再次渲染原图。分类提交回执包含 `applied_changes` 和 `classification_counts`，可直接核对写入结果；提交后旧证据失效。可在 `notes` 保留此前看图结论，并仅为确认时仍需证明的页面获取当前证据。

分类修正调用 `preview_stage_corrections(project_id, base_revision, stage=0, changes=[{"page_number": 3, "page_type": "Array Layout"}], evidence_ids=[...], reason="原图依据")`。合法类型为 `Overall Layout`、`Array Layout`、`Other`。检查预览后，用原有 `apply_corrections` 提交。分类修改会使下游结果失效。

**Agent2：** `agent2_review.extractions` 返回完整 Tracker 字段、模块列、各 Tracker 数量、INV 列表与逐行计数、warnings、OCR 文本及 raw；`derived_totals` 返回用于校验的结构。先根据已有字段、findings、warnings 和合计列出缺失、重复或不一致项，只为具体疑点查看原图。当前 Agent2 的 INV 行结构不等于 Agent3 的完整 Node 树。

修正时复制 `extractions` 的完整结构，修改对应字段，再调用 `preview_stage_corrections(stage=1, changes=<所有 Overall 页的完整 extraction 列表>, ...)`。预览返回重建后的 Tracker 定义；提交会清除旧 Agent3/4 结果。保留未修改页和字段，不能只传一个局部字段。Agent2 可能合并重复图纸，`raw.consolidated_page_numbers` 标识同组原页；保留该映射，并查看组内所有页的证据，避免重复统计。若合并判断错误，应依据原图拆分 extraction，而不能直接累加重复总数。

**每阶段完成结果审阅：** 调用 `confirm_stage_review(project_id, base_revision, stage=0或1或2, evidence_ids=[], notes="结果摘要与可疑点")` 可记录结果审阅。若有当前版本的图片证据，可提交 `evidence_ids` 记录已核对页。Agent1 中断页仍按上述规则处理，Agent2 需要面板方向，Agent3 需要完整的 Layout 页输出。工具启动后续阶段时要求已确认前序阶段并记录审阅。GUI 的阶段确认也会写入该记录，记录保存在会话临时目录的 `stage-reviews.json`。

**Agent3：** `list_review_issues` 和 context 中 `diagnostics` 即使没有最终结果也可读取；返回错误、最后步骤/页码/详情、并行任务、应识别页与缺少输出页。`last_failure` 保存失败瞬间的任务上下文，生产子进程异常包含 Python 堆栈，便于 Codex 定位代码。最后页和并行任务只是定位线索，不保证就是根因。`get_review_evidence` 可读取任意原 PDF 页，失败页也能检查。已有输出返回原图与叠加图；无输出页返回原图、完整渲染尺寸和现有分类/OCR 数据。

除 Tracker/Box 修正外，支持 `add_detection(kind="Node", name=..., inv_name=..., bbox=...)` 补漏检 Node。先提交 Node，再读取生成的 ID，为其补充 Tracker/Box。对完全无结果的 Layout 页，可先用 `initialize_page`，传 `page_number`、Agent2 中的 `inv_name`、原图证据元数据的 `image_width/image_height`，然后补 Node、表格和子元素。这些操作同样通过 `preview_corrections` → `apply_corrections`，重算几何并写审计。缺少任何 Layout 页输出时，不允许完成 Agent3 核验。

服务连接失败可以修复环境后重跑 `stage=2`。当前重跑是整个 Agent3 阶段，不是单页模型重试；进程崩溃前尚未返回的局部结果不保证保留。Codex 可以根据原图和本地脚本恢复草稿，但不能将未核实的页面补成空白后宣称识别成功。

## 状态与一致性

- 每个桌面窗口持有自己的项目与识别状态。MCP 和 `cand` 通过 `127.0.0.1` 的 HTTP 端点调用 Gateway，无需额外令牌或授权弹窗。窗口选择、项目资料、阶段前置条件和证据校验仍适用。线程和协议见 [桌面会话架构](SESSION_ARCHITECTURE.md)。
- 打包 EXE 默认开启桥接，每次普通双击创建独立窗口；MCP 可选择已有窗口或新建窗口。显式指定同一桥接文件时复用对应窗口。源码普通启动也发布独立发现文件；调试方式见单独的源码开发接入说明。
- GUI 与工具共用窗口的识别工作流。识别结果、分类或相关设置改变后，纠错须使用当前版本的预览和证据。进度通知沿用当前版本。识别与上传期间拒绝纠错写入。
- 只有几何输入或匹配表格串数发生变化的 Node 才重建几何；同页其他 Node 和仅修改 INV 名称时的 Row 结构保留。目标 Node 的几何编辑仍可能替换其手工 Row，必须查看预览。
- 修正预览和提交回执提供 `issue_changes`（消失、仍存、新增的问题记录）和 `repair_checks`（检测 Tracker 数、结构 Tracker 数、逐 Node 差异、校验状态与阻塞原因）。提交回执还提供 `preview_matches_published`，根据界面实际发布结果复核。问题记录消失不等于视觉正确；总数量接近不代表逐 Node 已正确。
- `review_complete` 仅表示阶段审阅已记录；`repair_complete` 要求结构/数量检查通过、无错误问题、方向已知且 INV 参考不冲突，仍不代表已验证所有图纸的视觉准确率。残留问题需按根因标记待处理，不能仅以提交次数或问题数下降宣称全部修复。
- Node 完整性独立检查：`table_node_not_detected` 表示表格中存在、已识别 Node 中未匹配的名称；`repair_checks.missing_node_candidates` 保留页码、候选名称和待确认状态。它是漏检/遮挡/名称或表格错误的候选，不直接证明实际缺少设备。确定位置和归属后用 `add_detection(kind="Node")` 补入，不能为了通过对账删除未确认的表格条目。
- 无法确定的遮挡节点可通过 `mark_node_for_review` 操作保存：传 page_number、name（可用临时描述）、reason，bbox 可选且仍为归一化全页坐标。不创建正式 Node、不计入数量；记录留在页面问题、修正审计和导出的 `repair_checks.manual_review_queue` 中。其他修改不会清除它；经人工或明确证据确认后，用 `resolve_node_review` 传 entity_id 和 reason 显式解除。以上操作沿用修正预览/提交与页面证据要求。存在待确认项时不宣称修复完成。
- 如果节点同时未出现在表格和检测结果里，仅靠表格对账无法发现；需结合具体区域的原图、未归属 Tracker/Box 或人工线索继续定位，不默认全图重查。
- `get_review_summary` 额外导出 `manual-review.json` 并返回 `manual_review_path`，包含 PDF 路径、页码、缺失 Node 候选及显式人工待确认项，便于后续人工接手。候选项不计入正式设备数量；问题列表与导出汇总都会反映这些未解决项。
- 修正操作不直接修改生产 Count 项目；先更新 AI Statistics 的识别草稿。原有确认/校验/导入 Count 流程继续可用。
- 纠错提交把前后快照和回执写入本次会话的复核目录。发布后的结果通过识别状态更新到界面，成功纠错也会保存到已绑定的历史项目。
- request_id 在当前应用会话内幂等。重试完全相同的请求返回原回执；同 ID 不同请求会被拒绝。

## 坐标与证据

用户要求核实或修复时，Codex 沿用 `list_review_issues` → `get_review_evidence` → `preview_corrections` → `apply_corrections`，由当前智能体查看原图及叠加图，结合具体问题判断原因。只有列疑点的请求止于初筛；核实请求应报告看图结论，修复请求则继续完成有依据的修改及回执验证。细小符号看不清时缩小 bbox，并按需把 max_size 提高到 2400；归属不清时另取包含标签、连线和相邻分组的较大范围，保留局部细节图。原图仍无法确认的项目记录页码、实体和具体证据缺口。此流程复用现有工具，不增加专用批量视觉模型调用。

工具输入框、图片工具的 detections/issues 框：页码从 1 开始，左上原点，xyxy 归一化到完整渲染页面（遵循 PDF 页面旋转），不包含 GUI 留白。截图缩放或裁剪不改变该坐标定义；bbox 仍相对于完整页面。

完整 `result.json`、审计 before/after、table_bbox/table_bboxes 和 trace 中的 bbox 保留内部像素坐标，使用对应 page 的 image_width/image_height 转换。证据包含原始 PDF 路径、无图像增强的原图哈希，以及原图/叠加图本地文件；PDF 改动后应重新导入并识别。

## 当前边界

- 支持分类及完整 Agent2 数据修正、失败 Layout 页恢复、Node 新建、Tracker/Box 补删、检测框移动/归属、Node 改名、整页表格行替换。`delete_node` 仅允许删除已无子设备的 Node，需先转移或删除子设备；`rename_inv` 支持仅属于指定页的 INV，跨页合并分支会被拒绝。尚不支持自动回滚工具。
- 纠错重建按 INV 分支身份保留节点，不使用可能重复或为空的名称作为唯一键。预览还会校验原有页面及未显式删除的节点未丢失。
- 使用生产几何算法，Tracker 类型分配仍以当前串数与长度约束为依据。矛盾不会通过人为凑数解决；不确定情况继续留待复核。
- 重新打开历史项目时可继续使用已保存的结果和修改。作业、待提交预览、证据 ID 和请求回执属于原会话。
- MCP 不能自行唤醒已经结束的 Codex 对话。当前对话查询任务并完成复核；应用中的识别任务可继续运行。
- 阶段审阅记录属于当次会话。恢复项目后如需再次纠错，应重新获取当前版本和修改页的证据。

## 开发验证

以下命令仅供源码开发环境使用；打包版接入按前文第 5 步验证。

```powershell
uv sync --extra mcp --dev
.\scripts\test.ps1 -Tier affected -Changed src/count_and_design/integration/mcp_server.py
```

测试使用生成的 PDF 和离线识别草稿，验证真实几何重算、Agent4 数量、原图/叠加图、Qt 界面同步、本地 HTTP 调用、MCP 工具 schema 与原生图片、非法操作原子拒绝、版本冲突和幂等提交。真实模型/远程服务准确率还需要用实际项目 PDF 另外验收。

## 参考资料

- [Codex 官方 MCP 接入文档](https://learn.chatgpt.com/docs/extend/mcp)：本地配置位置、STDIO 启动参数和 CLI 注册方式。
- [打包版 MCP 配置示例](../integrations/codex/mcp-config.packaged.example.toml)。
- [源码开发接入说明](CODEX_SOURCE_DEVELOPMENT.md)。
- [本项目自动复核 Skill](../integrations/codex/skills/count-design-review/SKILL.md)。
