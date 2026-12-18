# Agent3 Node 名称：候选打分读取（System One）

本文描述 v1.1-SIT 起 Agent3 逐框读取 Node 名称的 System One 路径：不再让视觉模型"生成"名称，
而是把该页计划表的 Node 名称作为候选送给 System One 决策服务打分，取分数最高的候选。
目的是用结构化的决策模型取代原先经 OpenRouter 的生成式读取。

同一套 `/v1/systemone` 协议有两个后端，用 `SYSTEMONE_BACKEND` 选择：

| 后端 | 默认地址 | 默认模型 | 说明 |
| --- | --- | --- | --- |
| `openrouter` | `https://openrouter.ai/api` | `typesafe/jev-1.13` | TypeSafe 托管的 Jev，走 OpenRouter 网关与 `OPENROUTER_API_KEY` |
| `local` | `SYSTEMONE_BASE_URL` 必填 | `clef-27b-fp8` | 内网 SGLang 部署，无外部网络依赖 |

两者共用同一份客户端、候选构造与解析逻辑，只有图片传输规则不同（见下文）。
`SYSTEMONE_BACKEND` 未设置时代码默认 `local`（与 v1.1 的 `defaults.env` 一致），
因此启用 `systemone` 通道时必须显式给出 `SYSTEMONE_BASE_URL`，缺失即抛
`ConfigError`，不会静默换成另一台主机。

## 为什么要换成候选打分

生成式读取有两个固有失败模式，与提示词写得多细无关：

- 模型可以吐出一个**长得像但不存在**的名称（错一位序号、把数量/尺寸当成名称、
  把 `CBX13-to-CBX14` 这类接线标注当成设备名）。读错比读空更难发现，因为它在结果里
  看起来完全正常。
- 裁剪图被孤立地读取。模型不知道这一页到底有哪些合法名称，只能凭印象补全。

候选打分把答案空间收窄到"该页计划表的行 + No Match"：

- 返回的名称必然是表格里的原文，不存在拼写错误；
- 同一页的近邻名称（`INV1101-LBD-11` 与 `INV1101-LBD-01`）在**同一次请求**里互相竞争，
  模型只需判断"哪一行与图中文字一致"，而不是"这串字是什么"；
- 服务同时给出选中概率与完整分布，可作为置信度记录到调试导出，也支持按阈值降级为
  人工复核。

代价是：该服务只做候选打分、不做文本生成，因此**没有表格就没有名称**（见下文）。

## 服务契约

真正的入口是 `POST {SYSTEMONE_BASE_URL}/v1/systemone`（`SYSTEMONE_ENDPOINT_PATH`），
两个后端共用同一份请求/响应结构。内网 SGLang 实例上 OpenAI 兼容的 `/v1/models` 仍然
可用，但 `/v1/chat/completions` 会直接返回 400：

```json
{"object": "error", "message": "This checkpoint answers schema decisions, send them to /v1/systemone"}
```

本地方案（`SYSTEMONE_BACKEND=local`）的请求把图片放在顶层 `images`：

```json
{
  "model": "clef-27b-fp8",
  "state": "This is a crop of one region of an engineering drawing. The crop includes the drawing content around that region.",
  "images": [{"url": "data:image/png;base64,..."}],
  "questions": {
    "answer": {
      "type": "choice",
      "instructions": "Look at the region in this crop and choose the single listed result that looks most like the name of this region. ...",
      "criteria": {
        "INV1101-LBD-07": "the name of this region is \"INV1101-LBD-07\"",
        "No Match": "the crop does not show any of the listed names"
      }
    }
  }
}
```

提示文本刻意**不携带任何命名规则**：不提 INV 前缀、CB/CMB/CBX 等价、令牌顺序、破折号、
书写方向或序号补齐。它只说清"这是图纸里的一块区域"以及每个候选的含义，然后要求模型按
截图挑一个最像该区域名称的结果；因此模型只能依据图中内容与候选清单做判断，换一套命名
习惯的图纸也不需要改提示。代价值得知道：当图纸把 `CB` 印在表里写作 `CBX` 时，模型更
可能回答 `No Match`。Agent3 会在此时用 OpenRouter 抄读图面标签，并将读数交给同页表格匹配。

OpenRouter 托管的 Jev（`SYSTEMONE_BACKEND=openrouter`）**不接受顶层 `images`**，图片必须
作为内容片段放进 `state`，并且满足它的尺寸规则：

```json
{
  "model": "typesafe/jev-1.13",
  "state": [
    {"type": "text", "text": "This is a crop of one region of an engineering drawing. ..."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ],
  "questions": {"answer": {"type": "choice", "criteria": {"...": "..."}}}
}
```

| 托管后端的图片规则 | 值 | 客户端处理 |
| --- | --- | --- |
| 每边像素 | 280 – 1568 | 长边先等比缩到 ≤1568 |
| 最小总面积 | 280 × 280 | 短边补白到 280（居中放在白底画布上） |
| 格式与体积 | PNG/JPEG，≤16 MiB | 统一重编码为 PNG |

Node 裁剪常是 150×1100 这样的高位窄图（短边远低于 280），上述补齐是必需的：不补齐会
得到 `Invalid image dimensions`，发成顶层 `images` 会得到 `Top-level images is not
supported`。补齐只增加白边，不重绘图纸内容。

响应在两个后端上一致，给出选中项、其概率与全部分布（`output_tokens` 为 0，因为不生成
文本）；托管后端另外返回 `usage.cost`：

```json
{
  "model": "typesafe/jev-1.13-20260917",
  "answers": {
    "answer": {
      "type": "choice",
      "choice": "INV1101-LBD-07",
      "confidence": 0.8984,
      "probabilities": {"INV1101-LBD-07": 0.9023, "No Match": 0.0081}
    }
  },
  "usage": {"input_tokens": 1940, "output_tokens": 0, "cost": 0.000081}
}
```

候选数量直接决定请求长度（本地约 45 token/候选）。本地部署的 `max_model_len` 为 8192，
因此 `SYSTEMONE_MAX_CANDIDATES`（默认 96）限制单次请求的表格行数，超出的页按批次请求，
再在"真实名称"之间取概率最高者合并；托管模型的上下文远大于此，但同一个上限仍用于控制
单次耗时。

## 代码位置与数据流

| 文件 | 职责 |
| --- | --- |
| `application/ai/systemone/client.py` | `/v1/systemone` 传输：请求体、超时/截止时间、并发配额、响应解析与错误归一 |
| `.../element_recognition/node_label/systemone_reader.py` | 候选构造（表格行 + No Match）、分批、按服务结果产出名称与置信度、`AGENT3_NODE_NAME_PROVIDER` 开关 |
| `.../node_label/recognizer.py` | 选择读取器，处理 System One 的 No Match 回退和名称匹配 |
| `.../element_recognition/service.py` | Worker 分工、将读数匹配到同页表格、记录疑点 |

读取顺序为"表格结果 → Node 名称读取 → 几何构建"。调试导出的 `ocr_node_names`
记录选中读数、置信度和匹配到的表格名称。OpenRouter 成功转录时，选中读数是图面原文，
置信度为空。调用进度会记录触发 OpenRouter 回退的原因。

## 行为约定

- **表格为空**：该页没有任何候选，读取器直接返回空读数、不发请求。调用方保留 `Node{i}`
  占位名并生成 `node_name_no_match` 疑点。这是本方案唯一的功能性取舍：没有计划表时
  不再猜名称。
- **No Match**：System One 明确选中该项后，Agent3 使用同一张裁剪图，经 OpenRouter
  转录图面上的完整标识。转录保留简称，Agent3 随后用现有规则匹配同页表格。OpenRouter
  也读空时，保留占位名并登记 `node_name_no_match`。
- **低置信度（可选）**：`SYSTEMONE_NODE_MIN_CONFIDENCE` 默认 0（不启用）。设为
  0-1 之间的值后，选中概率低于阈值的读数会退化为空读数，避免"最接近但不对"的名称
  继续流向统计。
- **边缘取景重问一次**：实测发现同一张窄长裁剪图只多出几像素图纸内容，判读就会在
  "正确名称"与 No Match 之间摇摆。因此当胜出概率低于 `SYSTEMONE_RETRY_BELOW`
  （默认 0.8）时，同一裁剪图会再问一次，按候选批次取两次采样中更可信的一个；
  置信度已足够高的读数只发一次请求。
- **超时与排队**：排队等待、请求、传输重试及 No Match 后的 OpenRouter 转录共用同一个
  Node 名称步骤时限（`AGENT3_NODE_NAME_TIMEOUT_SECONDS`，默认 60 秒）。预算耗尽时
  立即抛错，该 Node 记 `node_name_ocr_failed`。
  没有额外的 provider / 连接 / 读取上限，连接阶段同样计入本次尝试的份额。
- **传输失败自动重试**：SSL EOF、连接被重置、对端长时间没有响应（读超时）这类"没有
  服务端答复"的失败会重发同一个请求，最多 3 次；HTTP 状态码是服务端的答复，不重试。
  每次尝试只拿剩余预算的一份（最后一次拿走剩下的全部），因此握手卡死不会再吃掉重试
  所需的预算。失败信息带尝试次数与耗时（例如 `after 3 attempts in 12.6s`），日志里
  同时有每次重试的记录，现场可据此区分"重试过仍失败"与"预算不足没重试"
  （`after 1 attempt of 3`）。
- **连接复用与 TLS 上下文**：每个工作线程持有自己的 `requests.Session`（keep-alive），
  同一个 CA 包在进程内只解析一次、所有线程共用一份 `SSLContext`。早期打包版由 CI 解析到
  Python 3.13.5 / OpenSSL 3.0.16，`load_verify_locations` 每次都要重新解析 150 多张证书
  （实测 0.3-0.8 秒），而 urllib3 每建一条连接就会解析一次：一页二十多个并发请求在 GIL
  上排队，最后几条连接握手晚数秒才发出，正好被服务器或中间盒掐掉——这是旧包比源码更
  容易出现 `SSLEOFError` 的原因。现在源码运行与打包构建都由 `.python-version` 固定到
  同一个解释器，客户端启动日志会打印 `openssl=`，可直接确认两边用的是同一套 TLS 库。
  `REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE` 仍然生效（TLS 检查代理的企业根证书照常可用）。
- **调用失败**：System One 或回退的 OpenRouter 调用失败时，该 Node 记
  `node_name_ocr_failed`。其他 Node 继续识别。
- **并发**：`SYSTEMONE_MAX_CONCURRENCY` 同时决定 Node 工作池大小与进程内在飞请求上限：
  托管后端默认 **300**（与 OpenRouter 表格通道一致，可一次排满一页甚至多页的裁剪），
  本地单卡后端默认 16。工作池按 `AGENT3_PAGE_WORKERS` 逐页有界提交，线程按需创建，
  因此调高上限不会立刻占用 300 个线程，只决定"能同时压多少请求"。
  客户端按 `(endpoint, model)` 在进程内共享，同一窗口的多次识别不会重复放大预算。

## 配置

```dotenv
AGENT3_NODE_NAME_PROVIDER=systemone   # systemone | llm
# openrouter | local（默认）
SYSTEMONE_BACKEND=openrouter
SYSTEMONE_BASE_URL=https://openrouter.ai/api
SYSTEMONE_ENDPOINT_PATH=/v1/systemone
SYSTEMONE_MODEL=typesafe/jev-1.13
SYSTEMONE_API_KEY=                     # 空 -> 用 OPENROUTER_API_KEY
# 排队 + 请求 + 传输重试共用这一份 Node 名称步骤预算
AGENT3_NODE_NAME_TIMEOUT_SECONDS=60
SYSTEMONE_MAX_CONCURRENCY=300
SYSTEMONE_MAX_CANDIDATES=96
SYSTEMONE_NO_MATCH_LABEL=No Match
SYSTEMONE_NODE_MIN_CONFIDENCE=0
# 胜出概率低于该值时同一裁剪图再问一次（0 关闭）
SYSTEMONE_RETRY_BELOW=0.8
```

`SYSTEMONE_BACKEND` 只决定默认值与图片传输规则，`SYSTEMONE_*` 显式值始终优先。切换后端
就是把这一段换成：

```dotenv
SYSTEMONE_BACKEND=local
SYSTEMONE_BASE_URL=http://192.168.70.249:8010
SYSTEMONE_MODEL=clef-27b-fp8
SYSTEMONE_API_KEY=
SYSTEMONE_MAX_CONCURRENCY=16
```

`AGENT3_NODE_NAME_PROVIDER` 未设置时代码默认 `llm`（保持旧行为），部署配置显式设为
`systemone`。切换回生成式读取只需把这一个值改成 `llm`，此时仍按 `LLM_PROVIDER` 选择
`openrouter`（`OPENROUTER_MODEL` 链）或 `qwen`（`LLM_*` 地址）。System One 的
No Match 回退固定使用 OpenRouter，需要 `OPENROUTER_API_KEY`，并沿用配置的 OpenRouter
主模型与备用模型。

## 日志

GUI 和 Agent3 工作进程各写一份 `count-and-design-<pid>.log`。工作进程由 runner 显式传入 GUI 的日志目录。
查找 `systemone:` 可以看到重试次数、耗时、出口 `egress=` 和 OpenSSL 版本 `openssl=`。

## 验收方法

```powershell
# 1) 服务连通与契约（不读图纸，只渲染标签裁剪图）
.venv\Scripts\python.exe test_scripts\verify_systemone_node_names.py --verbose

# 同一个脚本临时切后端（不必改 .env）
.venv\Scripts\python.exe test_scripts\verify_systemone_node_names.py `
    --backend local --base-url http://192.168.70.249:8010 --model clef-27b-fp8

# 2) 真实图纸整页：表格识别照旧，Node 名称走新链路
.venv\Scripts\python.exe test_scripts\run_agent3_debug.py `
    --page "15:page15.png" --inv INV1101 --tracker "3P:26" --env .env --output out
```

2026-11-16 在 `clover` 图纸第 15 页（6000×4000，INV1101，21 个 LBD 节点）上的实测
（中性提示文本）：

| 项目 | openrouter（`typesafe/jev-1.13`） | local（`clef-27b-fp8`） |
| --- | --- | --- |
| 候选打分脚本（10 例，其中 2 例缩写变体接受 No Match） | 10/10 | 10/10 |
| 真实页面 21 个 Node 裁剪（脚本直读） | 21/21 全对、无重名、无空读 | 21/21 全对、无重名、无空读 |
| 整页识别 | **21/21 全部命名**，置信度 0.98–1.00 | 21/21（裁剪级读数为 0.76–0.92） |
| 单次决策耗时 | 约 0.88 秒 | 约 1.2 秒 |
| 整页 21 个 Node 的读取阶段 | **约 1.0 秒**（300 路并发） | 约 32 秒（16 路；脚本串行 25 秒） |
| 成本 | 约 $0.00008/次（21 个候选、一张裁剪图） | 0（自建 GPU） |

中性提示比原先那版"写满命名规则"的提示更短（输入 token 更少，因此更快），实测精度也
更高：同一页 21 个 Node 全部读出正确名称，且置信度从 0.62–0.97 提升到 0.98–1.00。
原先因"标签被检测框切掉"被判 No Match 的第 11 个 Node，在中性提示下也按剩余可见笔画
读成了正确的 `INV1101-LBD-01`；但这类残缺裁剪仍可能被判 No Match——那属于框位问题，
可按排障表核对 `node_bbox`。

脚本用例覆盖 INV 前置、`-CBX-` 前置、缺前导零、旁边有尺寸标注，以及接线标注 / 表外
名称 / 空白三种必须读空的情况；`CB`/`CMB` 与表格 `CBX` 的拼写差异不再由提示告知，
脚本把这两例标为 ok*（返回 No Match 可接受，返回其它候选仍算错）。整页识别时名称全部
来自表格原文，调试导出的 `selected.confidence` 记录每次决策的概率，托管后端还在
`usage.cost` 里给出当次花费。

## 排障

| 现象 | 原因与处理 |
| --- | --- |
| `HTTP 400 ... send them to /v1/systemone` | 请求打到了 chat completions；检查 `SYSTEMONE_ENDPOINT_PATH` |
| `HTTP 400 ... max_model_len` / 上下文超限 | 减少 `SYSTEMONE_MAX_CANDIDATES`（本地每候选约 45 token） |
| `Top-level images is not supported` | 后端设成了 local 却请求托管服务；确认 `SYSTEMONE_BACKEND=openrouter` |
| `Invalid image dimensions` | 托管模型只收 280-1568 像素/边；确认走的是本模块的客户端（它会自动缩放补白） |
| `HTTP 401` | 托管后端的密钥为空或用了占位值；把 `SYSTEMONE_API_KEY` 留空以使用 `OPENROUTER_API_KEY` |
| 全部 Node `node_name_ocr_failed` | 服务不可达或正在重启；确认 `SYSTEMONE_BASE_URL` 可达（本地可查 `/v1/models`） |
| `SSLError(SSLEOFError(8, ...))` | 出口（代理/VPN/中间盒）切断了握手。客户端会自动重试 3 次；日志里的 `systemone: attempt n/3 failed ... retrying` 说明重试已发生。若三次都失败（`after 3 attempts`），属链路问题：换网络或等故障窗口过去，并确认启动日志里 `egress=` 指向的代理 |
| 现场没有任何 `systemone:` 日志 | Agent3 跑在子进程里，日志写在 GUI 日志目录下的 `count-and-design-<子进程pid>.log`（`%LOCALAPPDATA%\CountAndDesign\...\logs\`）；GUI 与子进程各一份文件，搜 `systemone:` 即可 |
| 大页出现"读到名字却返回空" | 检查分批合并日志（`systemone:` 前缀的 debug 日志）与置信度阈值 |
| 个别 Node 停在 `Node{i}` + `node_name_no_match` | 先看调试导出的 `node_bbox` 叠加预览：标签若被检测框切掉（只剩 `INV1…`），属框位问题，需调 YOLO 阈值或在校验页手填名称 |
| 名称总在读相邻序号 | 裁剪框偏位；先用调试导出的 `node_bbox` 叠加预览确认框位，再调 YOLO 阈值 |
