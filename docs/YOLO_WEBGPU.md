# 本地 YOLO：原生 ONNX Runtime WebGPU

## 默认行为与范围

所有接入统一 ONNX detector 的本地模型默认 `YOLO_DEVICE=webgpu`，`gpu`、`auto` 是同义值，`cpu` 显式禁用 GPU。这里的 WebGPU 是 ONNX Runtime **原生插件执行提供程序**，不是浏览器/WebView 推理，也不是 CUDA 或 DirectML 专用后端。

`YOLO_GPU_FALLBACK=true` 为默认值：插件缺失、注册失败、找不到设备、GPU 会话初始化失败或执行失败时记录警告并回退 CPU。运行时执行失败会一次性切换到 CPU，后续复用 CPU 路径，而非每张图片重复尝试失败的 GPU。设置 `YOLO_GPU_FALLBACK=false` 则抛出错误，不允许静默 CPU 兜底。构造 detector 时可通过 `allow_cpu_fallback` 覆盖环境配置，`backend` 属性报告当前 `webgpu` / `cpu`。

GPU 每个 detector 仅持有一个持久会话，复用 GPU 资源并限制显存放大，不为并发任务复制 GPU 会话；CPU 维持原有会话池。不同 detector 仍各自占用资源，并非全应用共享一个会话。由于原生插件的兼容模式要求，**同一进程内所有模型的 GPU 会话创建、完整 Run（含 CPU/GPU 数据拷贝）和会话释放使用同一把锁**，不能只按模型限流。CPU 推理和图像准备仍可并发；不同工作进程分别管理自己的原生上下文。驱动、模型算子覆盖和显存决定实际可用性，不能承诺所有设备/模型都在 GPU 完整执行。

## CAB 流水线与渲染供料优化

动态批次模式允许跨页同时准备两批切片。每次推理前重新检查可用内存和显存，必要时再拆批。文档临时目录会缓存 CAB 线段。缓存键包含图纸与模型的路径、大小和修改时间、页面图像摘要、检测参数和启用筛选时的检测框。命中后调试记录显示 `cache_hit`，不重放旧耗时。

### 根据阵列凸包选择 CAB 切片

原生 PDF 对每页 Node 和 Tracker 检测框的四角计算凸包，按页面长边的比例在两个坐标轴上留边，渲染相交的原始网格切片。安全边距由 `AGENT3_CAB_HULL_PADDING_RATIO` 指定，取值范围为 0 到 1。输入框使用页面预览坐标。每次启动识别进程时读取配置。

每轮推理后，如果某个 CAB 检测框触及相邻切片的覆盖范围，下一轮就补检该切片。包含对角方向，每块最多检测一次。全部轮次按网格顺序统一合并线段。缺少 Node 或 Tracker、没有有效命中或只有 PNG 输入时，识别整页。凸包之外且与已检区域断开的线路仍可能漏掉。可通过调试记录中的 `tile_rounds` 核对每轮切片数量，结合 `tiles` 复核覆盖范围。

### 离线复测

使用同一份 PDF 和匹配的 Agent3 调试导出。以下命令复用已导出的 Node Tracker 框，本地运行 PDFium 和 CAB 模型，输出每页线段及切片检测数量。计时不包含在线识别或重新检测 Tracker。

```powershell
.venv\Scripts\python.exe test_scripts/bench_agent3_cab.py drawing.pdf agent3-debug.json 0 full.json --no-boxes
.venv\Scripts\python.exe test_scripts/bench_agent3_cab.py drawing.pdf agent3-debug.json 0 hull.json --reference full.json
```

第三个参数指定独立渲染进程数。测速脚本中的 `--no-boxes` 模拟缺失检测框以获取全页基准。可追加 `--cache <临时目录>`，连续执行两次比较首次计算和缓存读取。追加 `--previews` 则只比较已有高清裁剪图缩放与单独渲染预览的耗时，均含 PNG 编码。

### 渲染与日志

- CPU 预处理在借用模型会话之前完成；推理结束立即归还会话，再进行 CPU 后处理。CAB 既有切片 worker/位图名额继续限制在途工作量，GPU 全局互斥锁不变。
- 原生 PDF 切片默认在进程内逐片渲染；设置 `AGENT3_CAB_RENDER_WORKERS=1–4` 可启用共享、有界的独立 `spawn` PDFium 进程预取，每个 worker 仅缓存一个文档/页面。保留逐切片的 DPI、整数裁剪、重叠与坐标映射，不采用条带裁剪（实测 PDFium 抗锯齿会随裁剪窗口变化，条带裁剪与逐片渲染像素不一致）。
- `AGENT3_CAB_RENDER_WORKERS` 允许 0–4，默认 0（进程内逐片渲染）。合成基准中进程预取未稳定快于进程内流水线，故默认关闭；真实图纸上渲染成为瓶颈时再显式启用。渲染池懒启动，非 PDF 输入不创建额外进程。调试导出 `cab_detection.rendering` 记录实际模式/进程数/切片数。
- 日志区分 `preprocess`、`pool_wait`、`infer`、`postprocess`、`gpu_wait`、`native_run`。`native_run` 包含原生拷贝和 CPU 分区，不是纯 GPU kernel 时间。
- 截止用户要求停止测试，相关既有/流水线回归 176 项通过。新增进程渲染专用测试尚未执行，完整性能基准已按要求终止；不宣称跨平台或最终加速比已经验收。

## 平台与安装条件

| 平台 / Python 架构 | 插件 wheel / 后端 | 系统要求 |
| --- | --- | --- |
| Windows x64 / arm64 | `win_amd64` / `win_arm64`，D3D12 | 支持 D3D12 的 GPU、对应厂商驱动；插件附带 DXC 编译器 DLL |
| Linux x86_64 / aarch64 | `manylinux_2_28`，Vulkan | glibc 2.28+、`libvulkan.so.1` loader、匹配 GPU 的 Vulkan ICD 和驱动 |
| macOS arm64（Apple Silicon） | macOS 14+，Metal | 使用原生 arm64 Python，系统 Metal 驱动 |
| macOS x86_64（Intel / Rosetta Python） | CPU-only，不安装插件 | ONNX Runtime 1.23.x、Python 3.11–3.13；没有 Python 3.14+ 的对应官方 CPU wheel |

GPU 可来自 NVIDIA / AMD / Intel / Apple，无需额外安装 CUDA；是否实际可用仍以原生插件发现设备与推理结果为准。Linux 的 musl/Alpine 不在这些 manylinux wheels 支持范围内。以上仅列插件及 ORT 条件，不代表项目其他依赖已在每个架构完成发布验收。

### Linux：loader 与 ICD 缺一不可

插件不携带系统 Vulkan loader 或 GPU 驱动。Debian/Ubuntu 可先安装：

```bash
sudo apt-get install libvulkan1 vulkan-tools
vulkaninfo --summary
```

还需要 GPU 厂商的 Vulkan ICD：例如 Intel/AMD 通常使用发行版的 `mesa-vulkan-drivers`，NVIDIA 使用匹配 GPU 的官方/发行版驱动。`libvulkan.so.1` 存在不代表 ICD 或硬件可用；容器还需要映射 GPU 设备、驱动与 ICD。`vulkaninfo` 只看到软件适配器不能作为硬件 GPU 验收依据。

### Windows 与 macOS

Windows 使用 D3D12；更新 NVIDIA / AMD / Intel 等厂商 GPU 驱动。打包必须包含插件自带的 `dxcompiler.dll`，不能只复制提供程序 DLL。0.5.0 的 Windows x64 / arm64 wheels 不单独携带 `dxil.dll`；若插件 wheel 包含它（例如其他版本），收集规则也会保留，不能要求上游未提供的文件。

macOS 使用系统 Metal，只承诺官方列出的 arm64 支持范围。当前 PyPI 的 macOS wheel 文件名虽然标记 `universal2`，实际提供程序 dylib 是单架构 arm64 Mach-O（CPU type `0x0100000c`），没有 x86_64 slice；官方支持列表也只列 **macOS arm64**，不能据文件名承诺 Intel Mac GPU。依赖 marker 排除 Intel Mac 插件，并为其选用仍提供 x86_64 wheel 的 ORT 1.23.x CPU 分支。该分支仅支持 Python 3.11–3.13；项目全局 Python 下限仍为 3.11，不意味着每个平台都有任意更高 Python 版本的原生 wheel。Apple Silicon 上的 x86_64/Rosetta Python 同样走 CPU 分支。

## 依赖与原生注册方式

[项目依赖](<../pyproject.toml>) 对支持的平台安装 `onnxruntime-ep-webgpu>=0.5.0,<0.6`，并要求 `onnxruntime>=1.24.4`；Intel Mac 的 ORT 独立约束为 `>=1.23.2,<1.24`。插件本身不声明对 ORT 的 Python 包依赖，因此必须在项目中显式声明兼容版本。[锁文件](<../uv.lock>) 固定具体解析结果；更新依赖时运行 `uv lock`，无需同步其他开发者正在使用的环境。

原生 API 的关键顺序如下（示意，不是设置 GPU 编号的接口）：

```python
import onnxruntime as ort
import onnxruntime_ep_webgpu as webgpu

ort.register_execution_provider_library("webgpu", webgpu.get_library_path())
devices = [d for d in ort.get_ep_devices() if d.ep_name == webgpu.get_ep_name()]
if not devices:
    raise RuntimeError("No WebGPU EP device found")
options = ort.SessionOptions()
options.add_provider_for_devices([devices[0]], {})
session = ort.InferenceSession("model.onnx", sess_options=options)
```

注册应由运行时统一管理，避免多个 detector 重复注册。不能仅传 `providers=["WebGpuExecutionProvider"]` 替代原生插件注册/设备绑定。此处选中的是插件暴露的 EP 设备，不等于物理 GPU 选择。

默认省略插件 `adapterIndex`，由 Dawn 结合 `powerPreference=high-performance` 自动选择。需要诊断双显卡时，可选 `YOLO_WEBGPU_ADAPTER` 非负整数原样传给 Dawn 的 `adapterIndex`；它是 Dawn 在所选后端中的适配器枚举索引，**不是 ORT `get_ep_devices()` 的列表索引**，也不是硬件 `device_id` 或 ORT `deviceId`。两种枚举不能据设备 metadata 直接映射。

官方插件默认每进程共用一个设备上下文，切换适配器必须重启进程；不要在同一进程里切换环境变量后据此声称已使用另一张卡。用下面的严格验收脚本分别启动独立进程，并结合系统 GPU 监控确认所选物理设备，不能只看 provider 名称或 EP metadata。

## PyInstaller 打包

[打包配置](<../count_and_design.spec>) 在 wheel 支持的平台上显式导入插件，加入 hidden import，并按包内相对路径收集原生库：

- Windows：`onnxruntime_ep_webgpu/onnxruntime_providers_webgpu.dll`、`dxcompiler.dll` 及包内其他 DLL（包括 wheel 提供时的 `dxil.dll`）。
- Linux：`onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.so`，以及包内其他 `.so` / `.so.*`。
- macOS arm64：`onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.dylib`，以及包内其他 `.dylib`。

保留提供程序与 Python 包的相对位置，确保 one-file 解包后 `get_library_path()` 仍能定位。支持平台缺插件包、缺必需库或未被收集会使构建失败，而不是警告后生成 CPU-only 成品；Intel Mac 等不支持平台不导入、不收集插件。CPU Runtime 库仍保留用于显式 CPU 和运行时回退。系统 Vulkan loader/ICD、Windows GPU 驱动和 Metal 不由 Python 包打包替代。

```powershell
uv sync --extra mcp --dev --frozen
uv run pyinstaller count_and_design.spec --clean
```

上述是发布者安装/构建命令；多人并行开发仅更新锁时不要运行 `uv sync`。

## 验收与排障

先执行项目测试，再在真实 GPU 机器和打包产物分别验收。仅通过 mock/CPU 单元测试、看到库文件或 `get_available_providers()` 列表，均不能证明 GPU 推理成功。

Windows PowerShell 严格模式：

```powershell
$env:YOLO_DEVICE = "webgpu"
$env:YOLO_GPU_FALLBACK = "false"
uv run python -m count_and_design
```

Linux / macOS：

```bash
YOLO_DEVICE=webgpu YOLO_GPU_FALLBACK=false uv run python -m count_and_design
```

[独立验收脚本](<../test_scripts/verify_yolo_webgpu.py>) 默认遍历全部内置 ONNX 模型，严格禁用应用 CPU 回退，并要求 ORT profile 中出现 WebGPU kernel events：

```powershell
uv run python test_scripts/verify_yolo_webgpu.py --compare-cpu --runs 3
# 可重复 --model <model.onnx> 缩小范围；可加 --image <drawing.png> 使用真实图纸。
# 多卡诊断：以下每条命令均启动独立进程，索引按 Dawn 解释。
uv run python test_scripts/verify_yolo_webgpu.py --adapter 0 --compare-cpu --runs 3
uv run python test_scripts/verify_yolo_webgpu.py --adapter 1 --compare-cpu --runs 3
```

脚本报告 `gpu_ms`、`cpu_ms`、`speedup`、原始输出最大误差与置信度 0.25 以上的检测数量，并拒绝非有限 GPU 输出。加 `--compare-cpu --assert-close` 可要求原始张量通过 `atol=0.05, rtol=0.001` 的数值比较；该阈值是诊断容差，不是业务精度标准，E2E TopK 行重排可能导致比较失败。这些数值是诊断报告，不是已验证业务精度等价；尤其 E2E TopK 输出中低分/相近分项的坐标顺序可能不同，需要真实图纸人工/业务指标复核。没有第二个 Dawn 适配器时 `--adapter 1` 应失败，而非保证所有机器都支持该索引。

使用真实本地模型执行一次检测，检查 detector 的 `backend == "webgpu"`、没有 CPU 回退警告，并使用系统 GPU 监控/ORT profiling 确认实际硬件执行。某些算子仍可能由 ORT 分配给 CPU，严格模式只禁止应用整会话回退，不能据此声称每个算子都在 GPU。

随后设置 `YOLO_DEVICE=cpu` 验证 CPU 路径，并比较检测输出、取消行为及重复调用。最后验证无可用 GPU 时 `YOLO_GPU_FALLBACK=true` 能记录原因并继续 CPU，而 `false` 明确报错。特别检查包内原生库缺失、Linux loader/ICD 缺失、旧 Windows 驱动及显存不足；不要把默认 CPU 回退成功当作跨平台 GPU 验收通过。

### Windows CommandEncoder 锁冲突

`Some nodes were not assigned to the preferred execution providers` 表示 ORT 将部分算子（常见是 Shape 类）交给 CPU，不等于整次推理回退；这条警告本身不是设备故障。

`Recording in CommandEncoder ... which is locked ... BeginComputePass ... Finish` 是 Dawn 的命令录制状态错误。当前锁定 ORT 1.29.0 搭配插件 0.5.0 属于 **serialized compatibility**；官方明确要求同设备跨 Session 的创建、执行、拷贝、释放不得重叠，插件不会替调用者加锁。之前“每模型一个会话”的限制不足以满足此契约，已补进程级 GPU 原生操作互斥，保留顺序图执行；没有通过隐藏警告或关闭校验来掩盖错误。

[官方并发契约](https://github.com/microsoft/onnxruntime/blob/plugin-ep-webgpu/v0.5.0/plugin-ep-webgpu/README.md#runtime-compatibility-and-concurrency) 特别列出 1.29.x 不支持并发，不能仅因其版本高于 1.28.3 就假定支持。项目保守地对所有运行时使用同一串行保护，不依赖版本猜测。

[跨模型压力测试](<../test_scripts/verify_yolo_webgpu_concurrency.py>) 在两个独立模型/工厂间同时提交 GPU 请求，禁用 CPU 回退，并比较每次输出与顺序执行基准：

```powershell
uv run python test_scripts/verify_yolo_webgpu_concurrency.py --rounds 100
```

本机修复后完成 200 次严格 GPU 调用且结果一致。修复前的简单双模型压力测试没有稳定复现用户的原始错误，故这验证的是修复后的并发保护和数值稳定性，不保证排除所有模型/驱动问题。之前的模型 profiling 是顺序测试，没有覆盖跨模型并发边界。

更新源码后需重启工作进程；如果运行打包程序，必须重新构建并启动新成品。如果仍有同样错误，请保留完整后续日志、触发的模型文件名、ORT/插件版本及显卡驱动信息，继续区分单模型执行问题与上下文并发问题。

## 本次验证结果（2026-11-12）

- Windows x64，ORT 1.29.0 / 插件 0.5.0：模型目录中的 7 个 ONNX 模型均通过严格 GPU 执行及 GPU kernel profiling（包括安装包清单中的 6 个模型）。默认自动选卡和独立进程 `adapterIndex=1` 均执行成功；实际适配器索引仍由 Dawn 决定，不通过 EP metadata 推断。
- 默认高性能路径使用确定性随机合成输入、预热一次后测量两次，CPU 对照使用 4 个线程：GPU 单次推理约 54–236ms，CPU 约 281–2125ms。这不是包含 PDF 渲染、图像预处理、网络 OCR 的端到端指标，也不是所有 GPU 都有同样收益的保证。
- 7 个模型的原始 GPU/CPU 输出均通过 `atol=0.05, rtol=0.001` 比较，最大绝对误差约 0.0111；合成输入没有置信度 0.25 以上的检测，不等于真实图纸检测精度验收。
- 相关 detector、路由、后处理、Agent2/Agent3 与并行流水线回归共 219 项通过（含新增的 7 项跨模型上下文并发保护测试）；默认入口的严格模型自检、锁文件一致性及原生 DLL 收集检查通过。
- 尚未完成 Linux、macOS、AMD GPU 的实机验收，也未运行完整 PyInstaller 成品验收；应按上面的步骤在目标机器复核。

## 核实依据（2026-11-12）

- [PyPI 插件项目说明](https://pypi.org/project/onnxruntime-ep-webgpu/0.5.0/) 与 [发布 JSON/wheel 清单](https://pypi.org/pypi/onnxruntime-ep-webgpu/0.5.0/json)：当前版本 0.5.0，Python >=3.11，独立安装 ORT >=1.24.4；官方列出 Windows x64/arm64、Linux x64/aarch64、macOS arm64，并展示 `register_execution_provider_library` / `add_provider_for_devices` API。
- [ORT 1.24.4 wheel 清单](https://pypi.org/pypi/onnxruntime/1.24.4/json)：macOS 仅 arm64；[ORT 1.23.2 wheel 清单](https://pypi.org/pypi/onnxruntime/1.23.2/json)：保留 macOS x86_64 的 CPython 3.11/3.12/3.13 wheels。
