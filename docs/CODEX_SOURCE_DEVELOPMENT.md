# Codex MCP 源码开发接入

本文仅适用于维护源码、调试 Python 服务或重新打包。使用桌面 EXE 时，按 [打包版接入说明](CODEX_INTEGRATION.md) 操作，无需执行本页命令。

## 安装开发依赖

```powershell
Set-Location 'C:\Projects\count-and-design'
uv sync --extra mcp --dev
```

## 源码模式配置

开发者可使用 [源码 MCP 配置示例](../integrations/codex/mcp-config.example.toml)。该配置通过项目虚拟环境启动 Python 模块，依赖源码目录和 Python 环境。将其中路径改为实际开发目录。

在 Codex 中选择源码配置或打包版配置之一，替换已有的同名 MCP 表，避免重复定义。从打包版切换到源码版后，保存配置、重启 Codex，并新开会话。

普通 `start.bat` 和 `start_session` 启动的 GUI 都能接入本地工具。窗口默认在 `.codex-runtime/windows/<实例目录>/bridge.json` 发布地址。需要使用固定发现文件时，可显式传路径。

```powershell
uv run python -m count_and_design --codex-bridge .codex-runtime/bridge.json
```

使用同一固定路径再次启动时，应用尝试聚焦已有窗口。通过 `COUNT_DESIGN_BRIDGE_FILE` 可让应用与客户端使用同一个自定义发现文件。复核文件保存在发现文件同级的临时目录中，持久项目保存在 [历史项目库](project-history.md)。

MCP 用 `list_sessions` 列出窗口，用 `start_session(window_id=...)` 选择已有窗口，用 `start_session(new_window=True)` 新建窗口。多个未选中的窗口之间需要选择时，`start_session()` 会请求 MCP 表单。

### 使用 cand 操作工作区

```powershell
uv run cand session list
uv run cand session attach --window '列表中对应的窗口 ID'
uv run cand --workspace '连接回执中的工作区 ID' call get_status
```

可用 `uv run cand session start` 新开窗口。命令发现、JSON 契约、局部重识别和文件交付见 [Agent CLI](AGENT_CLI.md)。也可执行 `uv run python -m count_and_design --cli` 并传入相同参数。

## 测试与打包

```powershell
.\scripts\test.ps1
.\scripts\test.ps1 -Tier affected -Changed src/count_and_design/integration/mcp_server.py
uv run pyinstaller count_and_design.spec --clean
```

安装依赖时必须包含 `mcp` extra。打包后的同一个 EXE 支持直接打开 GUI，也支持 `--mcp` STDIO 入口。分发后使用打包版配置，不能继续指向开发机的 Python 路径。

源码运行与打包必须使用同一个解释器：`.python-version` 固定版本（当前 3.12.13），`uv sync` 与 `start.bat` 按它创建 `.venv`，spec 在构建开始时拒绝其它解释器并打印 Python 与 OpenSSL 版本。这样源码与 EXE 的标准库、TLS 栈和二进制 wheel 才一致；不要用系统 Python 直接运行 `pyinstaller`。

Windows 无控制台打包会恢复 MCP 客户端继承的标准输入输出管道。打包规则只使用当前解释器自带的 OpenSSL DLL（`DLLs`、解释器根目录或 conda 的 `Library/bin`），找不到对应副本时构建失败，而不是静默使用 PATH 中同名的 Conda 库。

打包验收需额外检查：从不含源码的目录运行 EXE、MCP 握手和工具列表、自动启动 GUI、连接已双击打开的 GUI、多个窗口的 PDF/项目隔离与切换，以及 Agent3 跨窗口排队、独立取消和 Agent1/2 不被 Agent3 阻塞。Agent3 同时只运行一个，且只有工作线程和子进程真正结束才释放名额。离线测试不代表真实 OCR/LLM 服务准确率已通过验收。
