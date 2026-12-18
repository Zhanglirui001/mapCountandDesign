# 历史项目存储设计

## 存储位置与一致性

默认位置：`%LOCALAPPDATA%/CountAndDesign/projects/history.sqlite3`。
可通过 `COUNT_DESIGN_HISTORY_DIR` 指定目录（例如测试隔离目录）。首次打开应用自动建表。

SQLite 使用外键和 `synchronous=FULL`。导入图纸与创建项目记录在同一事务提交；保存时原子更新快照、摘要、状态和更新时间。异常退出只会丢弃尚未提交的事务，先前成功保存的快照保持可用。应用在正常关闭和离开当前项目之前等待保存结果。保存失败会中止正常关闭或切换。

## 表结构

### history_projects

| 字段 | 类型 | 规则 / 内容 |
| --- | --- | --- |
| id | TEXT PRIMARY KEY | 本地日期 `yyyymmdd` + 当日至少三位递增序号，例如 `20261112001` |
| created_at | TEXT NOT NULL | 首次导入成功时间，ISO 8601，微秒精度，之后不改变 |
| updated_at | TEXT NOT NULL | 最近一次实际内容成功提交时间 |
| drawing_name | TEXT NOT NULL | 原导入文件名，允许重名，支持按名称子串搜索 |
| status | TEXT NOT NULL | CHECK 限定 Agent1 / Agent2 / Agent3 / Agent4 / Completed |
| schema_version | INTEGER NOT NULL | 当前为 1；不支持的版本拒绝恢复 |
| snapshot | BLOB NOT NULL | UTF-8 JSON 经 zlib 压缩后的完整工作快照 |
| snapshot_sha256 | TEXT NOT NULL | 压缩快照的 SHA-256 摘要 |

索引：`(created_at DESC, id DESC)`。历史查询按创建时间倒序排列，创建时间相同时按 ID 倒序；更新已有项目不改变其排序位置。查询只读取列表字段，不加载图纸和快照大字段。

### history_drawings

| 字段 | 类型 | 规则 / 内容 |
| --- | --- | --- |
| project_id | TEXT PRIMARY KEY | 外键关联 history_projects.id，ON DELETE CASCADE |
| sha256 | TEXT NOT NULL | 外键关联 history_pdf_assets.sha256，按此字段建立索引 |

### history_pdf_assets

| 字段 | 类型 | 规则 / 内容 |
| --- | --- | --- |
| sha256 | TEXT PRIMARY KEY | PDF 原始字节的 SHA-256，相同内容只保存一份 |
| content | BLOB NOT NULL | 导入 PDF 原始字节 |
| cache_project_id | TEXT NOT NULL | 首次归档的项目 ID，仅用于稳定的缓存命名，不是项目外键 |
| drawing_name | TEXT NOT NULL | 首次归档文件名，用于缓存命名 |

重复上传（包括改名后的相同文件）仅新增项目记录和 PDF 引用，各次执行的快照、状态、原文件名及操作历史保持独立。相同文件名但不同内容会建立不同 PDF 资源。

恢复时校验数据库原图纸和快照摘要，再使用原子替换生成共享工作缓存。缓存沿用首次归档时的 `<项目ID>_<原PDF文件名（不含扩展名）>.pdf` 名称，例如 `20261112001_施工图纸.pdf`。这个 ID 仅表示缓存的首次命名；删除该项目后，只要仍有其他项目引用，缓存仍然保留。文件名中的 Windows 非法字符替换为下划线，过长名称截断；每个项目的数据库记录仍保留各自完整原文件名。原始文件被移动或删除不会影响项目恢复。缓存缺失或被改动时从数据库重建，所有引用复用同一路径。

创建、缓存发布和删除通过 SQLite 写事务串行协调，避免多窗口同时产生多个缓存或误删其他项目仍在使用的 PDF。删除项目仅移除该项目的引用；最后一个引用删除后才移除 PDF 资源及可删除缓存。数据库释放的页可供后续写入复用。

### 旧数据迁移与缓存清理

首次打开旧数据库时，在同一事务内校验旧 PDF 摘要、按内容合并为共享资源，并替换项目与 PDF 的关联表。所有项目 ID、快照、状态、时间和序号保持不变；发现损坏或写入失败时回滚迁移。成功后执行一次 `VACUUM` 回收旧数据库的空闲页；若其他连接占用或磁盘等原因导致压缩失败，迁移结果仍保留，空闲页可供后续写入复用。

`history_obsolete_caches(project_id, drawing_name)` 记录待清理的旧缓存名称。迁移后删除重复的项目缓存及旧版 `<项目ID>.pdf`，保留共享缓存。仅处理明确登记的缓存，不扫描删除目录中的其他 PDF。被其他窗口占用的文件暂时保留，并在下次初始化或删除项目时重试。最后一个引用删除后的缓存也使用同一机制；缓存清理失败不影响已提交的数据库删除结果。

### history_sequence

| 字段 | 类型 | 规则 / 内容 |
| --- | --- | --- |
| day | TEXT PRIMARY KEY | `yyyymmdd` |
| value | INTEGER NOT NULL | 当日已分配序号 |

`BEGIN IMMEDIATE` 串行分配 ID，支持多窗口并发导入。删除项目不回退序号；超过 999 时扩展位数以保持唯一性。

## 快照字段

顶层 `format=1`，包含 `project`、`workflow`、`export_path`：

- `project`：现有项目模型所有字段、Count 人工编辑、产品和线长等数据，以及完整操作版本树和文件完整性摘要。
- `workflow.snapshot`：图纸页数、Project Type/EOR、当前/最远/活动阶段、四阶段确认状态、Agent1 分类和缩略图、Agent2 OCR 和表格人工修改、方向、Agent3 识别结果与人工结构修正、Agent4 校验报告及来源信息。
- `workflow.settings`：Agent2 INV 名称和预期串数、tracker 定义、全局方向/偏移步长、各 INV 识别配置。
- `export_path`：原 JSON 导出路径，仅供追踪；恢复历史项目后 Save 写回历史项目，用户仍可显式另存为 JSON。

工作流值采用白名单类型的带标签 JSON，保留 dataclass、enum、tuple、整数键和 bytes；禁止从存档导入任意 Python 类型，不使用 pickle。惰性大图仅保存渲染参数，不触发全图渲染，恢复时绑定本项目缓存 PDF。进度计数和线程对象不持久化。

## 保存、状态和恢复规则

- GUI 和工具经同一个 Gateway 导入 PDF。每次成功导入创建一个项目 ID，重复导入同一文件仍保留独立执行历史，共用 PDF 原始内容和工作缓存。先校验并写入候选记录，采用前出错时保留原项目。
- 识别结果、确认状态及其他已提交的编辑会触发自动保存。Agent3 的人工编辑在界面中显示为未保存草稿，由 Save、Ctrl+S、Confirm 或项目离开操作触发保存。草稿存在时暂缓该项目的其他自动保存，避免随整份快照一并写入。纯阶段浏览和识别进度变化不触发快照写入。
- 窗口线程在项目写锁保护下捕获快照，后台任务串行完成编码、压缩和 SQLite 写入。同一项目版本的保存请求共用写入结果，写入期间的新请求合并到下一份快照。手动保存结果显示在状态栏。Agent2 的 Save Table 和工具提交纠错会等待当前快照写入。新建、打开、切换历史项目、替换或清空图纸及正常关闭窗口前会保存当前项目。保存期间请求关闭时，窗口等候写入结果，失败可通过 Save 重试。内容与上次保存相同时保持原更新时间。
- Agent2 表格草稿可先保存，确认阶段时需要填写面板方向。
- `AgentN` 依次取最远阶段、活动阶段、选中阶段。前三阶段均已确认且已生成 Agent4 报告时显示 `Completed`。
- 继续当前项目只返回工作区。打开其他历史项目时，先校验摘要、解码数据、验证 PDF 页数，再保存当前项目并停止当前识别任务，最后采用目标项目。复用已验证的 PDF，从已保存的最新结果恢复，优先显示 Agent4、Agent3、Agent2、Agent1。仅查看历史不会改写目标记录，后续保存沿用原项目 ID。
- 快照中处于 `RUNNING` 的阶段恢复为 `WAITING`，保留原项目 ID 和已保存结果。作业、临时证据、预览及阶段审阅记录属于先前会话。
- 删除前弹窗确认。删除当前历史项目时，先停止任务，再删除数据库记录和可移除的工作缓存，解除历史绑定并清空窗口中的图纸和项目。

History Projects 提供项目级记录、文件名搜索、继续/查看与删除入口。History 标签显示当前项目的操作版本树。新版应用可继续打开已保存的格式 1 项目。
