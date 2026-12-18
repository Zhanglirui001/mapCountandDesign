# Count and Design

Count and Design 是基于 Python 和 PySide6 的电气项目统计与设计桌面应用，提供 AI 图纸统计、项目数据编辑、产品生成、压降报告、数据填充与版本历史等功能。

## 环境要求

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Windows 为主要开发和发布平台

## 快速开始

Windows：

```powershell
.\start.bat
```

Linux / macOS：

```bash
./start.sh
```

手动安装与启动：

```powershell
uv sync --dev
uv run python -m count_and_design
```

## 本地 YOLO：默认 WebGPU 优先

本地 ONNX detector 默认使用原生 `onnxruntime-ep-webgpu` 插件，在支持的 Windows / Linux / Apple Silicon Mac 上优先 GPU；不依赖 CUDA，可使用兼容的 NVIDIA / AMD / Intel / Apple GPU（取决于驱动与设备能力）。

- `YOLO_DEVICE=webgpu` 为默认值，`gpu` / `auto` 同义；`cpu` 显式使用 CPU。
- `YOLO_GPU_FALLBACK=true` 默认允许 GPU 初始化或执行失败后回退 CPU；硬件验收请设为 `false`，避免把 CPU 成功误认为 GPU 成功。
- Windows 需要 D3D12 驱动；Linux 需要 Vulkan loader 与 GPU 的 Vulkan ICD；macOS arm64 使用 Metal，要求 macOS 14+。
- Intel Mac 无官方支持的 WebGPU GPU wheel，使用 CPU-only ONNX Runtime 1.23.x（Python 3.11–3.13）；不能承诺 GPU，Python 3.14+ 也没有该 CPU 分支的官方 wheel。

GPU 每个 detector 仅保留一个持久会话以控制显存；CPU 保持原会话池。平台支持、严格验收、原生插件 API 与打包说明见 [YOLO WebGPU](<docs/YOLO_WEBGPU.md>)。

## AI 服务配置

需要使用 OCR、LLM 或 Embedding 服务时，复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

根据开发环境填写 `.env`。真实服务地址、API Key 和 Token 不得提交到版本库。

`.env` 中的非空值优先于同名进程环境变量；只有 `.env` 未提供（或值为空）的配置才回退到系统环境变量。发生回退时，应用启动后会在状态栏提示具体配置项，并写入运行日志。

Roboflow 通用调用入口为 `application.ai.roboflow.RoboflowClient`，配置使用
`ROBOFLOW_API_URL`、`ROBOFLOW_API_KEY`、`ROBOFLOW_TIMEOUT` 和
`ROBOFLOW_CONNECT_TIMEOUT`；须在 `.env` 中填写推理服务地址与 Key（示例见
`.env.example`），`RoboflowConfig` 不预设默认连接。
`ROBOFLOW_VLM` 默认是 `gpt-6.1-sol`，通过 `client.config.vlm` 读取，供 LYNX
内置工作流填写 `model_version`。`ROBOFLOW_BLOCK_TYPE` 指定内置 workflow 的模型
步骤类型（必填）。`ROBOFLOW_MAX_TOKENS` 由 `RoboflowConfig.from_env()` 读取，供 LYNX
内置图使用；`task_type` 与模型步骤 `api_key` 固定写在
`lynx_cluster_recognition.py`（`instance-segmentation`、`rf_key:account`）。通用客户端只接受内联
`specification`，不会改写调用方传入的工作流定义。
`ROBOFLOW_JOBS` 默认是 `15`，必须为正整数，通过 `client.config.jobs` 读取，供调用方
控制批量图片并发数；当前 `run_workflow` 只执行一次请求，不会自动启动批量任务。

```python
from count_and_design.application.ai.roboflow import RoboflowClient

client = RoboflowClient.from_env()
outputs = client.run_workflow(
    specification=workflow_spec,
    images={"image": "drawing.png"},
    parameters={"classes": ["your-class"]},
)
```

图片支持本地路径、URL 和 bytes；返回
完整的输出对象列表，保留服务端的 JSON 表示。工作流、类别提示词、图片缩放、结果
关联和文件导出由后续业务层负责。
接口路径和请求结构参照 [Roboflow 官方客户端实现](https://github.com/roboflow/inference/blob/main/inference_sdk/http/client.py)。

LYNX Cluster 识别业务位于 `application/ai_statistics/lynx_cluster_recognition.py`：

```python
from count_and_design.application.ai_statistics.lynx_cluster_recognition import (
    LynxClusterRecognizer,
)

recognizer = LynxClusterRecognizer.from_env()
output = recognizer.recognize("cluster.png")
outputs = recognizer.recognize_images(["cluster_1.png", "cluster_2.png"])
predictions = output["model"]["predictions"]
```

内置工作流分割 Box、Label、Arrowhead、LeaderLine 四类，读取 `ROBOFLOW_VLM` 作为
`model_version`，读取 `ROBOFLOW_BLOCK_TYPE` 作为 workflow 模型步骤类型（必填），
读取 `ROBOFLOW_JOBS` 控制批量并发，
返回结果顺序与图片输入一致。可通过 `vlm=`、`max_concurrent=` 分别覆盖本次模型与并发数。
图片按原尺寸发送，坐标以返回的 `model.image` 尺寸为准。识别后自动执行
“Label → LeaderLine → Arrowhead → Box”几何关联，沿用参考项目的端点计算、箭头尖端估计、
距离阈值和一对一全局分配。返回结果保留 `model`，并增加：

- `relations`：每个有效标签的匹配结果、连接路径、部件 ID 和未匹配原因。
- `summary`：各类有效检测数、匹配数和未匹配数。
- `detections`：各类检测的边界框及 `prediction_index`，用于定位原始预测。
- `skipped_prediction_indices`：未知类别、缺少掩码或空掩码的预测索引。

部件 ID 按各类保留的有效预测从零编号。掩码支持 COCO 压缩和非压缩 RLE；尺寸不一致时
按最近邻缩放到 `model.image` 尺寸。无效 RLE 抛出 `RoboflowServiceError`，不会静默忽略。
已有模型输出可单独调用
`application.ai_statistics.lynx_cluster_geometry.associate_lynx_cluster_parts(output["model"])`
完成关联，无需再次请求服务。导出使用同一业务模块中的 `export_lynx_cluster_json`：

```python
from count_and_design.application.ai_statistics.lynx_cluster_recognition import (
    export_lynx_cluster_json,
)

export_lynx_cluster_json(output, "outputs/cluster.json")
```

JSON 顶层仅包含 `detections` 和 `relations`。`detections` 仅包含 `labels`、`boxes`，
每项字段为 `id`、`xyxy`、`conf`。`relations` 保留部件 ID、匹配状态、代价、策略和完整
`geometry`，未匹配 ID 导出为 `null`。导出为 UTF-8 缩进 JSON，保留浮点精度，
不包含原始模型输出和内部诊断。只需字典时调用 `format_lynx_cluster_export(output)`。
本模块尚未接入界面流程。

## 测试

全量测试使用 pytest-xdist 按文件分发（每个文件固定在一个 worker，避免拆分模块级 fixture）：

```powershell
uv run pytest -n auto --dist loadfile
```

worker 数量默认按逻辑核数自动确定；核数很多时每个 worker 的模块导入开销会摊薄收益，可用 `-n 4` 之类的手动指定。单文件或调试时去掉 `-n auto`（或加 `-n0`）：

```powershell
uv run pytest tests/test_application_workflows.py
```

## 项目结构

```text
src/count_and_design/
├─ models/          # 领域模型
├─ application/     # 工作流、服务、算法和 AI 适配
│  └─ workspace/    # Qt-free 权威状态、Command/Query、Review 核心
├─ gui/             # Views、ViewModels、Qt adapters 和 Controllers
├─ integration/     # MCP、bridge、Codex 接入
├─ i18n/            # 国际化资源
└─ resources/       # 应用资源和本地模型

tests/              # 自动测试
test_scripts/       # AI 试验、诊断与性能脚本
docs/               # 开发文档
```

依赖方向：

```text
GUI Views / Controllers
        ↓
ViewModels
        ↓
Application Session / Workflows / Services
        ↓
Domain Models
```

## 分支与发布

- `master`：发布主干；正式版由 **semver tag** 触发 CI 打包（见下）；
- `dev`：集成分支，生成开发预览包；
- `feature/<topic>`：新功能；
- `fix/<topic>`：缺陷修复；
- `refactor/<topic>`：重构；
- `docs/<topic>`：文档。

提交前至少执行：

```powershell
uv sync --frozen
uv run pytest
git diff --check
```

### 正式发布（先 tag，MR 合并后自动 release）

在 **MR 分支**（勿直接在 master 上改）完成版本与说明后：

1. 更新 `src/count_and_design/__init__.py`，必要时更新 `CHANGELOG.md` 与 `RELEASE_NOTES.md`。
2. 在该 MR 的**最后一个 commit** 上打 semver tag 并推到远端（可与分支一起推）：

```powershell
git tag v1.8.1
git push origin HEAD
git push origin v1.8.1
```

3. 提 MR 合并进 `master`。合并后 **master 流水线** 会检查：当前 `master` HEAD（或 merge commit 的父提交）是否带有 `v主.次.修订` tag；若有则运行 `build-release`（打 EXE、创建 GitLab Release、挂下载链接）。
4. 仅推送 tag、尚未合并到 `master` 时 **不会** 发正式包（避免未发布代码提前打包）。
5. 合并后若没有 `vX.Y.Z` tag，`build-release` 在流水线里显示为 **skipped**（`detect-release-tag` 仍会短暂运行以判定是否有 tag）。

注意：

- 合并方式建议 **merge commit** 或 **fast-forward**（tag 在并入的提交上，CI 能从父提交解析到 tag）。
- **Squash merge** 会生成新 commit，原先打在分支上的 tag 不会对齐到新 commit；若使用 squash，请在合并后在 `master` 上该 squash commit **重新打 tag** 再推一次，或改用 merge commit。

## 文档

- [Agent1 页面分类说明](docs/AGENT1_PAGE_CLASSIFICATION.md)
- [Codex 工具接入与自动复核](docs/CODEX_INTEGRATION.md)
- [桌面会话架构](docs/SESSION_ARCHITECTURE.md)
- [历史项目存储](docs/project-history.md)
- [MCP 与识别工作流](docs/CODEX_MCP_AGENT_ARCHITECTURE.md)
- [Agent CLI](docs/AGENT_CLI.md)
- [源码接入和打包](docs/CODEX_SOURCE_DEVELOPMENT.md)
- [Agent2 Overall Site 视觉模型与策略](docs/AGENT2_OVERALL_SITE_VISION.md)
- [YOLO WebGPU 平台支持、配置与打包](<docs/YOLO_WEBGPU.md>)
- [Agent3 并发说明](docs/AGENT3_CONCURRENCY.md)
- [Agent3 v1.1 接口与迁移](docs/AGENT3_V1_1.md)
- [Block Diagram 表格流程](docs/BLOCK_DIAGRAM_TABLE_FLOW.md)
- [数据类型说明](DATA_TYPES.md)
- [版本变更记录](CHANGELOG.md)
- [发布说明](RELEASE_NOTES.md)

## 打包

```powershell
uv sync --extra mcp --dev
uv run pyinstaller count_and_design.spec --clean
```

本地 MCP 使用推荐目录包，避免每次启动解压全部模型和 DLL，造成连接超时：

```powershell
uv run pyinstaller count_and_design.spec --clean -- --onedir
```

产物位于 `dist/Count and Design v<版本>/`。部署或复制时必须同时保留 EXE 和
旁边的 `_internal` 目录；MCP 的 `command` 指向该目录中的 EXE。
默认单文件打包保留给现有发布和自动更新流程。

打包后的 EXE 支持双击启动界面，以及通过 `--mcp` 启动内置 MCP 服务。
Codex 可连接已打开的窗口，也可自动启动应用，无需源码或 Python 环境。
通过 `start_session(new_window=True)` 可新建独立窗口，使用 `list_sessions` 和
`start_session(window_id=...)` 切换项目。Agent1、Agent2 在各窗口独立运行；
为限制内存叠加，Agent3 跨窗口共用 FIFO 队列，同时仅运行一个，其余显示排队。
同一窗口同时仅运行一个阶段；支持取消等待或运行中的任务，且不取消其他窗口的任务。
配置示例见 [打包版 MCP 配置](integrations/codex/mcp-config.packaged.example.toml)。

正式发布由 GitLab CI 在 Windows Runner 上完成。
