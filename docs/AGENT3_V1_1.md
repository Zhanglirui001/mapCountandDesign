# Agent3 v1.1 接口与数据口径

## 已确认的业务规则

- IBEX 的 EVS 与 Revamp 使用相同程序逻辑；分类、Node/Tracker/Box 模型由对应负责人更新。
- EVS 图内的 `CB`、表格中的 `CMB` 以及 `CBX` 均按 Combiner Box 身份比较，显示名称保留表格原文；INV 数字身份包含点号后的完整编号，避免把不同 INV 合并。上传时明确选择的项目类型优先于名称格式推断，防止新缩写导致项目类型为空。
- 碧云提供 Label/Box/箭头检测及几何关联；Agent3 复用该结果，并通过统一 OpenRouter 模型链读取 Label 文字。
- 礼瑞提供 Cluster、比例尺区域模型及 SQLite 分类库；Agent3 接手区域推理、比例尺刻度测量和 OCR。Agent1 按上传时选择的 Revamp/EVS 筛选 SQLite 类别命名空间。
- Node–Box 同名优先，随后将未匹配 Box 按上到下、左到右排序，将 CAB 可连通的 Node 按左到右、上到下依次匹配。不按最近距离选择，不使用过时 PDF 中的北侧编号倒序。
- Cluster 以检测区域为主，按沿 CAB 的路径间距拆分。重叠区域在全页坐标中去重；不连通 Box 分簇，远离其他簇的单 Box 可独立成簇。聚类无需计算单 Box 的群内方差。
- LYNX 自动计算的 `special_row` 从产品内部 CAB 远端朝内外部交界的方向确定起数侧。Agent3 自动 Rows 和导出顺序都从这一侧的 Row 1 开始。CAB 在 Node 内结束或转向 Box 时，使用容差内最近的 Row 的 1-based 编号。CAB 横跨线延伸出 Node 时记为 0。无法对齐到唯一 Row 时提示复核。旧工程及手工输入仍可保存小数。
- CAB 三项长度以 `"120ft"` 等项目长度表达式传递，不含余量。测量从产品内部 CAB 靠 Box 的端点沿实际 CAB 到 Box 在 CAB 上的投影点，对应 Agent3 的黄色高亮。浅蓝虚线用于标明 Box 与投影点的关联，紫色高亮用于显示产品内部 CAB。
- INV 的 RTR 距离取各可测 Node 的排距中位数，再按比例尺换算。`rows_crossed` 由跨排方向的 CAB 长度除以该排距。横向沿 Tracker 排列轴、纵向沿 Tracker 长轴统计，反向绕行的各段长度分别累加。
- 三项长度与 `rows_crossed` 写入 `ReviewedTree` 前按 2 位小数四舍五入（`application/formatting.py`）。自动识别的比例尺以 `feet_per_inch`（ft/in）四舍五入到 3 位小数，再按页面 PPI 换算为测长所需的 `feet_per_pixel`。预览和属性栏均固定显示 3 位小数。长度一致性校验与人工/自动判定同样在 2 位小数上进行，因此自动测量不会因为取整被误判成人工修改。
- 多 Box 保留为独立复核项。无法匹配、路径不连通、比例尺无效等分别生成可定位 Issue，不伪造 `0ft`；已证明的上游原因通过 `cause_key` 关联其派生影响。

## Node 名称读取（候选打分）

逐框读取 Node 名称时，System One 对该页计划表名称和 No Match 打分。同页近邻名称
在同一次请求里互相竞争。System One 明确选中 No Match 时，OpenRouter 转录图面原文，
再由 Agent3 的表格匹配处理简称。两次读取共用一个 Node 名称步骤的时限。
`AGENT3_NODE_NAME_PROVIDER=systemone` 启用这条路径。
`SYSTEMONE_BACKEND` 选择后端：`openrouter`（TypeSafe 托管的 Jev，经 OpenRouter 网关，
本部署默认）或 `local`（内网 SGLang 部署）。设为 `AGENT3_NODE_NAME_PROVIDER=llm` 可切回
`LLM_PROVIDER` 选择的生成式提供方（OpenRouter / 局域网 Qwen）。表格为空的页不猜名称，
保留占位名与 `node_name_no_match` 疑点。配置、契约与验收方法见
`docs/AGENT3_NODE_NAME_SYSTEMONE.md`。

## 外部接口

接口位于 `application/ai_statistics/element_recognition/cab_contracts.py`，由 `CompositeLynxPageProvider` 聚合：

| 接口 | 负责内容 | 坐标约定 |
| --- | --- | --- |
| `ClusterRegionProvider.recognize(page)` | `YoloPageRegionProvider` 调用 Cluster 模型 | 原始渲染页面像素 |
| `ClusterBoxProvider.recognize(page, regions=...)` | `RecognizedClusterBoxProvider` 复用几何关联并读取文字 | 裁剪与放大结果换算回原页面 |
| `PageScaleProvider.recognize(page)` | `GraphicScaleProvider` 检测、测量并校验数字 | `feet_per_pixel` 对应原页面像素 |
| `TiledCabDetector.detect_page(page)` | CAB 模型推理，Agent3 | PDF 高分辨率切片后换算回原页面 |
| `LynxPageProvider.recognize(page)` | 可直接替换整个聚合接口，便于集成测试 | 与 `ElementPageResult.image_width/height` 一致 |

在构造 `Agent3ElementRecognizer(lynx_provider=...)` 时可注入聚合接口。进程模式的默认工厂 `lynx_providers.default_lynx_provider()` 已接通实际模型和 OCR，不向子进程传递 workflow 或 Qt 对象。各阶段失败独立记录诊断；比例尺失败不会丢弃已识别的 Box 或 CAB。

比例尺还可经 `Agent2ElementContract.page_scales` 传入；`ElementRecognitionRequest.page_scales` 的值优先，并跳过相应页面的自动比例尺 OCR。每页一个 INV，因此逐页比例尺同时适用于该页 INV；导出时每个 INV 另带设计文档要求的 `scale` 对象，内部仍保留一份 `page_scales` 供 Count 回读。

## 区域模型与统一 OCR

默认 Node/Tracker 模型为 `node_tracker_8n_reg32_evs_1201.onnx`（3200×3200），Cluster 模型为 `cluster_yolo26n_12_04.onnx`（2176×2176），比例尺模型为 `scale_yolo26n_11_20.onnx`（1088×1088）。模型均随安装包收集。ONNX 运行时从图的输入形状读取画布尺寸，按比例 letterbox，并将检测框还原到原页面坐标；无需把模型输入尺寸写入运行配置。

```dotenv
# 留空时使用随项目提供的区域模型
AGENT3_CLUSTER_MODEL_PATH=
AGENT3_SCALE_MODEL_PATH=
# Cluster 推理裁剪 DPI（送 Roboflow/Bedrock；约 1600px/区域）
AGENT3_CLUSTER_CROP_DPI=1200
# 仅比例尺裁剪使用；1800 DPI 减小刻度量化误差
AGENT3_LYNX_CROP_DPI=1800
AGENT3_CLUSTER_PREVIEW_DPI=600
AGENT3_REGION_THREADS=2
```

Cluster 和比例尺区域先在页面图上检测，随后从 PDF 原生渲染局部裁剪。Cluster 裁剪按 `AGENT3_CLUSTER_CROP_DPI`（默认 1200 DPI，约 1600 px/区域）从原始 PDF 渲染；Roboflow 策略按原尺寸发送，Bedrock 策略按 `detail=high` 视图（长边 2048、2500×32² patch 预算）发送，超过视图上限的裁剪由客户端先缩小；比例尺裁剪按 `AGENT3_LYNX_CROP_DPI`（默认 1800 DPI）从原始 PDF 独立渲染为高清图像，刻度检测及 PNG OCR 均使用该高清图像，两者互不影响。刻度坐标按 PDFium 实际取整后的整页画布和裁剪边距映射回原页面，再以原页面 PPI 换算 ft/in，避免引入裁剪边距的取整误差。仅有 PNG 时保留原图裁剪；调试记录区分 `native_pdf` 与 `page_png` 来源。已有环境配置若把 `AGENT3_LYNX_CROP_DPI` 显式设为 600，需更新为 1800 才会采用新的比例尺分辨率。Label–Box 关联调用现有 Roboflow 接口；嵌套重复区域不重复请求。Label OCR 按最多 12 个裁剪组成一批，保持图像 ID 与文字一一对应；没有 Cluster 检测结果时不向远程发送整页。Label 文字缺失仍保留 Box 几何，供空间排序匹配和人工复核。

Cluster 检测区域在 Label–Box 识别前向四边分别外扩原区域宽、高的 10%，并裁到页面边界；识别裁剪、聚类区域和高清预览共用这份边界，不再重复加额外裁剪边距。预览另外从 PDF 以 600 DPI 渲染，压缩 PNG 随 `LynxPageEvidence`、`ElementPageResult.region_images` 保留到 GUI 进程，即使标签服务失败也可人工查看。贴图按原页面边界缩放并叠加在整页预览之上、检测框之下，直接复用原有画布缩放、平移和选择，不增加窗口或视图开关。推理裁剪 DPI 与预览 DPI 独立，查看高清图不增加模型调用。JSON 导出只记录区域位置和图像尺寸，不嵌入图片；没有 PDF 时保留原始位图裁剪，不伪造高清细节。

Label 使用青色边框，Cluster 使用紫色边框；Cluster 边框取外扩后的检测区域，与预览贴图和模型裁剪共用同一份边界（Box/Label 仍用各自几何）。点击 Label 或 Box 时联动高亮实际关联的 Label、Box、Node 和 CAB 路径；没有关联 Node 时仅高亮已知对象。画布点击更新选择但保持缩放和平移，即使相关 Node 较大且覆盖子框，也可直接点选其内部的 Label/Box。边框及高亮路径的显示线宽保持稳定，放大时不会遮住区域文字。

两类 OCR 共享 `OPENROUTER_API_KEY`、`OPENROUTER_MODEL`、`OPENROUTER_FALLBACK_MODEL`，不设置独立模型变量。主模型遇到网络错误、空输出、截断、非法 JSON 或任务校验失败时，使用同一请求回退一次；回退仍失败则保留诊断。比例尺的数值与刻度拟合校验也在回退判断中。

比例尺长度不交给模型估计。程序去除绿色边框干扰，定位黑白尺条，在高度 1/4 和 3/4 扫描并要求刻度一致；OCR 只读可见数字、数字位置和显式英尺单位。至少三个数字严格递增，末端必须实际读到，数字与像素刻度须线性一致。漏读的起点零只能在拟合可验证时补入，并在 `zero_inferred` 标记；`reference_ticks` 记录原页面像素与英尺读数。最终换算至原页面 `feet_per_pixel`，原页面 PPI 由 PDF 尺寸派生。

## CAB 模型和切片

默认模型为 `cab_yolo26n_11_30_dynamic_neg.onnx`（YOLO26n one-to-many 导出，动态 batch、1440×1440 训练画布，每图输出 `[1,5,anchors]`）。它与 Node/Tracker、Cluster、比例尺模型一起存放在 `src/count_and_design/resources/models/`，由 `bundled_yolo_model_dir()` 解析并随安装包收集，不需要任何环境变量提供路径；`AGENT3_CAB_MODEL_PATH` 只在开发时对比其它导出权重才设置。

```dotenv
# 默认使用内置 CAB 权重；仅开发对比其它导出时覆盖
AGENT3_CAB_MODEL_PATH=
AGENT3_CAB_DPI=250
AGENT3_CAB_TILE_COLUMNS=6
AGENT3_CAB_TILE_ROWS=4
AGENT3_CAB_TILE_OVERLAP=64
# 留空时按逻辑 CPU 与可用内存自动计算线程预算和切片 worker 数
# AGENT3_CAB_THREADS=16
# AGENT3_CAB_WORKERS=8
AGENT3_CAB_CONFIDENCE=0.25
AGENT3_CAB_NMS_IOU=0.45
AGENT3_CAB_MAX_DET=1000
# 动态 batch 的上限，以及每页可占用的空闲显存/内存比例
AGENT3_CAB_MAX_BATCH=8
AGENT3_CAB_BATCH_MEMORY_RATIO=0.6
AGENT3_CAB_BATCH_MIN_BYTES_PER_TILE=805306368
AGENT3_CAB_GAP_BODIES=4
# 交叉点和直角处每条支臂允许补接的最大距离，以中位检测框长度为单位。
AGENT3_CAB_JUNCTION_BODIES=5.0
# 合并容差按检测框厚度取倍数：同一条线在不同采样上会有几个像素的偏移，
# 只用页面像素容差会把同一条线留成多条平行线。
AGENT3_CAB_LINK_BODIES=1.5
```

`ElementRecognitionRequest.pdf_path` 由 workflow 提供。PDF 按 250 DPI、6 列 × 4 行网格逐块原生渲染，内存中仅保留当前切片。检测框恢复至原始页面坐标后，依次按相邻检测框的排布恢复方向、合并共线段、补接共线缺口和交叉点、补接直角，再建图。模型精度提高后不再执行旁侧误检清理、网络数量/种子筛选、短毛刺清理或碎片网络过滤。没有 PDF 路径的调用可使用 PNG 切片，但无法从低分辨率位图恢复训练细节。单片超过 3000 万像素时明确报错，避免整页高 DPI 图占用过多内存。切片数量、DPI 和并发线程可独立调整；并发留空时按机器自动计算，检测阈值保持训练方案。

重复采样合并与补接共用页面像素容差：6000 像素长边时为 2 像素，页面更大时按长边比例放大。这样可合并粗线两侧的重复采样，避免末端 Box 吸附到重复线后绕行；超出容差的平行线保持独立。补接的距离上限以中位检测框的尺寸为单位，预览分辨率变化时不需要重新标定。

ONNX 推理同时支持旧 YOLO `[B,4+C,N]` 输出和动态 batch 的 one-to-many 输出；CAB 权重输出 `[B,5,N]`，每行是 `cx,cy,w,h` 加类别分数，NMS 由运行时执行。

CAB 使用 0.25 置信度、0.45 IoU 和每块最多 1000 个目标，NMS 为 class-aware 实现，不在 ONNX 图内。WebGPU 根据可用内存和显存规划每批切片数，详见 [CAB 并发与批量推理](AGENT3_CONCURRENCY.md)。不同权重的分数需要用原图核对，不能直接套用 Node/Tracker 阈值。PDF 与 PNG 两个入口都不读取页面像素来推断 CAB 几何。方向来自相邻检测框中心的连线：CAB 是鱼骨线，且可能压在填充背景上，按暗像素取样会被鱼骨刺和背景带偏，因此不再把像素作为方向或补接的证据。

普通共线缺口按 `AGENT3_CAB_GAP_BODIES` 补接。交叉支臂沿原方向延伸，只接到最近的贯通线内部。贯通线本身断开时，须有两段对齐的线和至少一条横穿或指向同一交点的支臂，且各端点到交点的距离都在 `AGENT3_CAB_JUNCTION_BODIES` 倍中位检测框长以内。共线合并在交叉补接前完成，使补线端点保留在用于建图的线段上。超限的最近支臂缺口会以 `junction_rejected_gaps_pixels` 写入 CAB 检测调试数据。

直角补接在交叉点补接之后执行，使用 `AGENT3_CAB_ANGLE_TOLERANCE_DEG` 判断两段方向是否接近 90°。交点须靠近两段端部，延伸距离沿用 `AGENT3_CAB_JUNCTION_BODIES` 上限，越过拐点的少量检测偏差按合并容差处理。仅当两个端点互为最近候选且原本在 CAB 图中不连通时，才沿各自方向补到同一交点。新增线段数以 `corner_segment_count` 写入 CAB 检测调试数据。

## 离线集成响应

`AGENT3_LYNX_EVIDENCE_PATH` 可指定包含 `pages` 列表的 JSON，不发起远程请求。每页格式如下：

```json
{
  "page_number": 1,
  "image_width": 6000,
  "image_height": 9000,
  "cluster_regions": [[4000, 1000, 4500, 1800]],
  "boxes": [{
    "id": "box-1",
    "xyxy": [4200, 1200, 4240, 1240],
    "label": "INV1-LBD1",
    "label_xyxy": [4000, 1190, 4180, 1230],
    "confidence": 0.95
  }],
  "cab_segments": [[[1000, 1220], [4220, 1220]]],
  "scale": {
    "feet_per_pixel": 0.32,
    "pixels_per_inch": 250,
    "image_width": 6000,
    "image_height": 9000
  }
}
```

`feet_per_inch` 与 `feet_per_pixel * pixels_per_inch` 对应。帧尺寸不一致的结果不参与长度计算。没有 PDF 页面尺寸时无法得到真实 `pixels_per_inch`，比例尺仍可用于测量 CAB 长度。此时界面提示 ft/in 不可用，导出 Agent4 时报告缺少页面 PPI。

## 人工复核及传递

LYNX 的 Racking Entry 在 `lynx_rows.py` 中独立生成。初始识别分组 Row 并统计 Tracker。随后逐 Row 查找与关联 Box 连通的真实 CAB 交点，即使 CAB 线段完全留在 Node 内也能查找。缺少真实交点时，沿 Row 排列方向用最近有效 Row 的 CAB 延长线定位，仅用于摆放 Entry。普通 Row 按 CAB 两侧分组、排序、计算极性与偏移。没有唯一参考点时，自动条目留空并提示复核。

Node 缺少可用的 Box 路径时，如果实际交点均唯一且在 Node 内连成同一条 CAB，Agent3 按局部交点生成待复核条目。缺少实际交点的 Row 可用相邻 Row 的原始 CAB 线段延长定位。延长结果只用于该 Row，Box 关联和路径测量仍需复核。

CAB 穿过单个 Tracker 时，取交点到该 Tracker 较近端的距离，使用现有单串长度基准和 Node/INV 偏移步长量化。量化为零时视作检测误差，按未相交的正常分组处理。存在非零穿越的 Row 改为每个 Tracker 一个 Racking Entry：相交 Tracker 的近端距离写为负 offset，其余 Tracker 按较近端距离写非负 offset，保留各自的 `str_a` 等长度单位。相交 Tracker 的极性由近端相对 CAB 的方向确定；非零穿越且两端等距时保留整 Row 待复核。示例：相交时近端距离为 0.6str、步长为 0.5str 时，offset 为 `-0.5str_a`，不写负零。

方向重算保留负 offset；Node、INV、项目阈值改变时，有原始 Tracker/CAB 几何的自动 Rows 会重新检查穿越并在普通分组和单 Tracker 条目之间切换。明确手工编辑的 Rows 保留。条目待定不会抹掉独立识别出的 Tracker 统计；产品设计侧仍检查合成后的实际线段长度。

Agent3 保留 Project Structure 和 Node Properties，增加 Node–Box Relation、CAB Route 页签。关系页按 Cluster 编辑 Box 名称、添加/删除 Box、关联/解除 Node，并以稳定 Box 标识保存关系。名称修改不会破坏关系。手动新增 Box 没有伪造的图纸坐标，CAB 数据先留空，由用户填写。

CAB 页按字段维护 Auto 标记；只将实际变更的字段记入 `NodeDraft.manual_fields`。比例尺属于页面即 INV：识别出的逐页比例尺以 ft/in 显示在 INV 属性面板中，并可在该处以 ft/in 人工修改（内部换算回 `feet_per_pixel`，换算沿用该页 PPI）；修改比例尺时重新计算本页未被人工覆盖的值。画布以虚线框渲染比例尺模型检测到的区域，并标注测得的 ft/in，便于核对比例尺来源。像素值（ft/px、PPI）只保留在后端字段与调试导出中，不在界面显示。输入长度支持项目 `Length` 表达式，校验非负及总长等于横纵长度之和。

`ReviewedTree` 保存每页比例尺，INV 保存 Cluster/Box，Node 保存关联标识、测量长度、路径、参考跨 Row 数和人工字段来源。导出给 Agent4 时，每个 INV 携带 `scale` 对象（`pixels_per_inch`、`feet_per_pixel`、`feet_per_inch`）。Node 携带由 Rows 派生的 `product_type`。每个 Row 先表示为各 Racking Entry 之和（忽略 offset），Node 再按 Row 顺序相加，相邻且相同的 Row 用乘法合并，例如 `(2N+3S)*2+((3+3)N+2S)*5`。Agent4 序列化/反序列化及 Count 导入保留新字段，CAB 长度在 Count 中仍使用 `Length` 模型。Agent4 新表格和统计文件由碧云继续实现。

方向及量化阈值的属性重算不会将自动 Rows 标为手工。显式应用组串表并成功重建几何时，Rows 恢复自动来源；无法平衡时保留旧 Rows 及其来源。CAB 手工长度仍独立保护。

## 旧项目迁移

项目 schema 升级为 3，继续读取 schema 1、2 及无版本旧项目。`Node.from_dict` 同时服务普通加载和历史快照回退，读取旧 `cluster_length`、`box_position` 后迁移到新名；小数原样保留，新字段存在时优先使用新字段，不修改传入原数据。保存只写新字段。旧产品元数据也兼容读取旧字段。
