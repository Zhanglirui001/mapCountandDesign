# 桌面会话架构

每个桌面窗口拥有独立的 Count 项目、识别工作流和本地工具端点。多个窗口共用历史项目库，并按识别阶段使用各自或共享的调度队列。

## 状态归属

| 组件 | 职责 |
| --- | --- |
| [WindowSession](../src/count_and_design/workspace/window.py) | 组装窗口的应用状态与 Gateway，拥有临时复核目录 |
| [ProjectSession](../src/count_and_design/application/project_session.py) | 持有正式 Count 项目、JSON 文件绑定和操作版本树 |
| [WorkspaceSession](../src/count_and_design/application/workspace/session.py) | 关联项目、识别、复核和事件，提供项目写入的线程切换入口 |
| [RecognitionSession](../src/count_and_design/application/workspace/recognition.py) | 管理 PDF 工作流、阶段结果、作业和取消 |
| [ReviewService](../src/count_and_design/application/workspace/review/service.py) | 管理复核版本、证据、纠错预览、提交回执和阶段审阅 |
| [WorkspaceGateway](../src/count_and_design/application/workspace/gateway.py) | 分发 [已注册操作](../src/count_and_design/application/workspace/registry.py)，检查版本、串行化命令并去重写请求 |
| [ProjectHistoryController](../src/count_and_design/gui/controllers/project_history.py) | 连接历史项目与窗口，协调保存、恢复和删除 |

窗口会话贯穿图纸切换。新图纸或存档通过验证后才采用。窗口的发现地址和标识在切换时保持稳定。GUI 展示产品状态。工具成功修改窗口状态时，状态栏短暂显示操作来自 MCP 或 CLI。

## 线程与调度

- HTTP 桥接在后台处理请求。识别编排、图像证据生成和复核操作可在后台执行。Count 写入、正式项目导入及图纸状态的最终采用在 Qt 所在线程完成。
- Gateway 的命令遇到同窗口已有操作时返回 `busy`。一般查询与命令共用锁。`wait_for_job` 在锁外等待。收到超时或断开时，已经开始的操作仍可能完成，应查询回执或当前状态后再重试。
- [Qt 识别适配器](../src/count_and_design/gui/adapters/ai_statistics.py) 合并状态刷新，读取识别状态遇到忙锁时保留当前视图并稍后刷新。各阶段用独立的进度信号更新控件，Agent2 页面预览复用已有缩略图和缓存。
- [文件任务](../src/count_and_design/gui/window_tasks.py) 在后台处理项目 JSON 解析、保存及 SQLite 读写。窗口从业务状态捕获保存所需数据，文件任务完成后回到 Qt 发布结果。
- 每窗口一次执行一个识别阶段。Agent1 和 Agent2 使用窗口独立的队列。共享同一租约根目录的窗口按 FIFO 调度 Agent3，一次只运行一个。取消只作用于目标窗口的作业。详见 [Agent3 并发](AGENT3_CONCURRENCY.md)。

## 本地工具协议

源码与打包版普通启动都发布发现文件。`--codex-bridge PATH` 或 `COUNT_DESIGN_BRIDGE_FILE` 可指定固定路径。普通窗口默认在运行时根目录的 `windows/<实例目录>/bridge.json` 发布。发现文件包含端点、进程、窗口和会话标识，正常退出时移除。使用同一个显式路径启动时，应用尝试聚焦已有窗口。

[BridgeServer](../src/count_and_design/integration/bridge/server.py) 绑定 `127.0.0.1` 的动态端口。`POST /tools` 要求使用绑定地址的 `Host` 和 `application/json`，携带 `Origin` 的请求会被拒绝。MCP 和 `cand` 共享这条本地通道，调用无需令牌或用户授权弹窗。业务必填字段、复核证据与版本检查适用于工具调用。

[协议解析器](../src/count_and_design/integration/bridge/protocol.py) 接受工具格式和 Gateway 格式。

- 工具格式 `{"tool":"get_status","arguments":{}}`。
- Gateway 格式 `{"api_version":1,"op":"get_status","args":{}}`，可附带 `workspace_id`。写操作按需使用 `request_id`、`expected_revision` 和 `expected_project_revision`。

成功响应使用 `result` 字段，失败响应包含 `error`、`code` 和 `details`。MCP 的 `base_revision` 映射到 Gateway 的版本约束。复核写入还会验证当前项目、复核版本及相关证据。Count 写入可检查独立的项目版本。对成功写操作，使用原请求 ID 和相同参数可在当前会话内取得原回执。

[MCP 接入](CODEX_INTEGRATION.md) 提供窗口启动及识别复核工具。[源码接入](CODEX_SOURCE_DEVELOPMENT.md) 给出 `cand` 的窗口选择与调用命令。

## 文件与生命周期

- 历史项目库按保存节点提交 PDF 和项目快照。图纸导入先准备归档记录，再在 Qt 线程采用。若验证失败或采用前窗口状态发生冲突，保留原项目。恢复存档会核对摘要和页数，在成功切换后展示已保存的结果。详细规则见 [历史项目存储](project-history.md)。
- 用户的项目 JSON 可独立打开和另存。历史项目恢复后，Save 写回历史项目库。
- 证据图片、纠错记录与复核汇总写入发现文件同级的 `count-and-design-review-*/<project_id>/`，随窗口正常关闭清理。识别作业、待提交预览、证据索引、阶段审阅记录和幂等回执属于本次运行。长期留存的文件应使用产品导出，或在关闭前复制工具返回的文件。
