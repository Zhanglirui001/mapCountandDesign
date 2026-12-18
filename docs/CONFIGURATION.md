# 配置入口与步骤限时

`application/env.py` 负责配置 I/O，`application/config.py` 提供有类型且经过验证的配置对象。
公开默认值只维护在 `src/count_and_design/resources/defaults.env`；`.env.example` 是空值覆盖模板。
开发机和构建机的常驻 `.env` 只保留 API 密钥和 GitLab 令牌。
服务 URL、GitLab 项目路径、模型、提供商、并发、识别阈值、重试次数和超时统一修改 Git 跟踪的 `defaults.env`。
服务地址不得包含凭据。打包时 `write_embedded_env()` 仅提取允许的凭据，忽略 runner 旧文件中的地址和运行参数。
内嵌凭据仍可从 EXE 中提取。运行时外置 `.env` 和进程变量仍可按下述优先级临时覆盖默认值。

GUI、MCP 和模型自检入口先调用 `load_configuration()`。普通 `from_env()` 只读取当前有效值，
不会重新加载文件；指定 `from_env(env_path)` 才显式加载文件。业务对象在一次操作开始时保存快照，
修改部署文件后应重新启动应用。没有全局配置缓存、刷新协议或第二套配置框架。

Agent3 的 Node/Tracker 从 PDF 按 `AGENT3_TRACKER_RENDER_MAX_SIDE` 渲染，再缩放并补边到 ONNX 的输入尺寸。
页面预览仍使用 `AGENT3_RENDER_MAX_SIDE`，Box 继续使用 `AGENT3_YOLO_MAX_SIDE` 控制推理前的缩放。
Agent3 使用随应用打包的 `matchline_26n1210.onnx` 检测 Array Layout 页上的 Matchline，
置信度可通过 `AGENT3_YOLO_MATCHLINE_CONFIDENCE` 覆盖，取值范围为 0 到 1。

优先级保持原有约定：`ENV_FILE` 显式选择文件，否则按现有发现顺序加载；后加载文件中的非空值
覆盖先前文件和进程环境，空值不覆盖进程值，公开默认值最低。默认值不写入进程环境。

## 每个步骤只有一个限时来源

| 步骤 | 环境变量 |
| --- | --- |
| Agent1 单次 Embedding（含名额等待、fallback） | `AGENT1_EMBEDDING_TIMEOUT_SECONDS` |
| Agent2 表格定位（含 MinerU 重试） | `AGENT2_TABLE_LOCATION_TIMEOUT_SECONDS` |
| Agent2 单次表格/批次提取（含 JSON 重试） | `AGENT2_TABLE_EXTRACTION_TIMEOUT_SECONDS` |
| Agent3 表格定位 | `AGENT3_TABLE_LOCATION_TIMEOUT_SECONDS` |
| Agent3 表格提取 | `AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS` |
| Agent3 单个 Node 命名（所有 provider、候选分批和重试） | `AGENT3_NODE_NAME_TIMEOUT_SECONDS` |
| Agent3 单个 Cluster 识别 | `AGENT3_CLUSTER_RECOGNITION_TIMEOUT_SECONDS` |
| Agent3 一批标签 OCR | `AGENT3_LABEL_OCR_TIMEOUT_SECONDS` |
| Agent3 比例尺 OCR | `AGENT3_SCALE_OCR_TIMEOUT_SECONDS` |
| CLI 独立 YOLO 识别 | `CLI_YOLO_PROBE_TIMEOUT_SECONDS` |
| 截图 OCR（含模型发现和兼容重试） | `SCREENSHOT_OCR_TIMEOUT_SECONDS` |
| 单次 Roboflow workflow | `ROBOFLOW_WORKFLOW_TIMEOUT_SECONDS` |
| 数据填充求解 | `DATA_FILL_SOLVER_TIMEOUT_SECONDS` |
| MCP/GUI 一次桥接调用 | `BRIDGE_CALL_TIMEOUT_SECONDS` |
| 会话探测 | `BRIDGE_PROBE_TIMEOUT_SECONDS` |
| GUI 启动等待及其中的探测 | `BRIDGE_START_TIMEOUT` |

同一步骤中，排队、请求、模型 fallback 和重试消耗同一份剩余时间，不重新计时。
不同步骤独立；定位用时不会扣减后续表格提取或 Node 命名预算。批次提取的变量作用于一次批次调用，
不会把整页或整个项目圈进一个总限时。后台预处理中的延后 MinerU 定位在其 worker 中单独开始该步骤。
提示词使用构造识别器时的同一份预算快照。单独使用通用 LLM/MinerU client 的脚本必须提供明确的
`timeout` 或进入所属步骤的 `recognition_deadline`，没有通用 provider 默认限时。

OpenRouter/Roboflow 沿用现有异步传输，统一的 `asyncio.timeout` 覆盖等待与完整网络交换。
同步 `requests` 客户端按步骤剩余时间设置请求超时，并在步骤返回时检查是否超时；
`requests` 的读取超时仍是网络无活动超时，不能强制中断持续返回数据的连接或本地 CPU 工作。
本次没有引入新的传输框架或无法终止的后台线程来伪装硬限时。模型发现变量只用于独立探测；
在识别步骤内发现模型时使用该步骤剩余时间。

关闭工作线程、终止/强杀子进程各有对应的独立步骤变量。`*_POLL_INTERVAL_SECONDS` 是取消检查的
轮询间隔，不会因到期而判定识别失败，不属于额外的识别总限时。状态栏消息显示使用
`STATUS_NOTICE_DURATION_MS`，与线程关闭预算分开。

桥接客户端用 `X-Step-Timeout-Seconds` 把本次调用预算传给本地 HTTP 服务端。读取请求和等待处理结果共用这个预算，启动循环传递启动步骤的剩余时间。桥接等待超时后，已经开始执行的操作仍可能完成。

## 迁移旧配置

以下旧键已删除，不保留兼容别名；本机/部署 `.env` 中的旧键不会再影响执行。
按上表为需要调整的步骤设置新键，未设置的步骤读取公开默认值。

- `AGENT2_TASK_DEADLINE_SECONDS`：拆成 Agent2 定位和提取两个步骤。
- `AGENT3_TABLE_DEADLINE_SECONDS`：拆成 Agent3 定位和提取两个步骤。
- `AGENT3_NODE_DEADLINE_SECONDS`：改用 Node 命名步骤变量。
- `LLM_TIMEOUT`、`OPENROUTER_TIMEOUT`、`BEDROCK_TIMEOUT`、`SYSTEMONE_TIMEOUT`、
  `MINERU_TIMEOUT`、`PROVIDER_QUEUE_TIMEOUT`：删除共享上限，按实际调用步骤设置。
- `MINERU_CONNECT_TIMEOUT`、`SYSTEMONE_CONNECT_TIMEOUT`、`ROBOFLOW_CONNECT_TIMEOUT`：
  删除额外连接上限，连接消耗所属步骤预算。
- `EMBEDDING_TIMEOUT`、`ROBOFLOW_TIMEOUT`、`COUNT_AND_DESIGN_OCR_TIMEOUT`：分别迁移到
  Embedding、Roboflow workflow、截图 OCR 的新键。
- `BRIDGE_CONNECT_TIMEOUT`、`BRIDGE_RESPONSE_TIMEOUT`、`BRIDGE_REQUEST_TIMEOUT`、
  `BRIDGE_SOCKET_TIMEOUT`：合并成桥接调用步骤变量。
- `BRIDGE_PROBE_CONNECT_TIMEOUT`、`BRIDGE_PROBE_RESPONSE_TIMEOUT`：合并成会话探测步骤变量。

## 门禁与验证

快测 `tests/test_config_boundary.py` 扫描全部生产 Python 源码，检查原始环境/偏好 I/O、配置字段
和函数默认值、字面量超时、配置 fallback、隐式重新加载、键登记和打包，并验证真实调用边界上的
步骤隔离、重试预算、提示词、启动顺序。没有历史白名单或 inline ignore。

离线测试清空应用环境键并选择临时文件，不依赖开发机 `.env`。真实端到端用例显式使用
`live_configuration` 标记。遵守 `AGENTS.md` 的 fast → affected → 一次 full 测试流程。
GitLab 阻塞配置门禁独立安装依赖。仓库内的 AST 检查不能证明任意代码都不可绕过；
服务端仍需保护主分支、要求成功流水线，并对门禁本身的修改进行审查。
