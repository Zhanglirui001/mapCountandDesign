# 图纸类别向量数据库

运行时参考库为 `src/count_and_design/resources/embeddings/category_index.sqlite`。
包含 REVAMP 37 类、83 个样本，以及 EVS 54 类、2454 个样本，共 91 类、2537 个样本。
类别均值另存，共 91 个。向量均为 2048 维，使用小端 float64 BLOB，导入不降低精度。

类别名称由项目类型和原始类别名称组成，例如 `REVAMP+array_layout`、
`EVS+ARRAY LAYOUT`。保留原始类别拼写，包括 EVS 的 `OHTER`。
两套库的 ARRAY LAYOUT 对应 `Array Layout`，OVERALL SITE LAYOUT 对应
`Overall Layout`；`DC COLLECTION SYSTEM SUMMARY` 和 `summary table` 也对应
`Overall Layout`。页面类型映射保存在 categories.page_type。
`REVAMP+single_line_dc` 和 `EVS+DC SINGLE LINE DIAGRAM` 均对应 `Typical DC Wiring`。
其余类别对应 `Other`。
之前新增的 `REVAMP+typical_dc_wiring` 已并入 `REVAMP+single_line_dc`：保留原有 2 张和补充的 5 张，共 7 张参考图；EVS 仍使用 22 张参考图，其中 Chautauqua 记录后续按下节更新。
兼容旧外部向量库中的 `typical_dc_wiring` 映射，但当前内置库不再保留这个重复类别。
识别结果的 purpose 和 matched_category 保留完整的带项目前缀的类别名称。

## 存储结构

- `categories`：项目类型、原始类别、唯一完整名称、页面类型、维度、数据类型、
  原始类别均值、embedding_provider、来源路径和来源元数据。
- `samples`：所属类别、原始图片名称、图片哈希、原始 embedding。
  同一类别内图片名称唯一，删除类别会级联删除样本。
- `PRAGMA user_version = 1`：数据库格式版本。

来源路径仅用于追溯；运行时不需要访问 EVS 外部目录。
EVS 提供的模型信息为 `internal:./models/Qwen3-VL-Embedding-2B|rs1080`。
REVAMP 原 JSON 未记录模型/预处理信息，因此原有类别的 provider 为 NULL。
新增 `REVAMP+summary table` 已记录实际模型、提示词、输入尺寸、哈希算法及生成时间。
下述三个补充的 REVAMP 源类别同样记录了这些生成信息，不属于原始未知 provider 的类别。
相同维度不能证明向量空间相同；后续更换服务或模型时，需要确认两套参考库的生成
模型、prompt、预处理与查询一致，或重新生成参考向量。导入不会自动转换向量空间。

## 重建数据库

在项目根目录执行（仅重建最初的 85 类来源库，会替换输出文件并丢弃后续新增类别，
包括 `REVAMP+summary table`；应先备份当前数据库）：

```powershell
.\.venv\Scripts\python.exe test_scripts/build_category_database.py `
  --revamp src/count_and_design/resources/embeddings/category_index.json `
  --evs C:/Data/2D_design/evs_embeddings `
  --output src/count_and_design/resources/embeddings/category_index.sqlite
```

脚本读取 REVAMP 汇总 JSON 和 EVS 各类别的 `hash_map.json`，校验所有向量，
在临时数据库完成导入和完整性检查后替换输出。原 JSON 保留为迁移来源，
默认加载与 PyInstaller 打包使用 SQLite。

## 增删类别与样本

### 直接调用模型新增图片类别

`scripts/add_category_embeddings.py` 读取指定目录直属的 PNG，不递归读取备份目录，
按 Agent1 分类画布等比缩放、居中补白为 RGB PNG，使用项目 `.env` 中的 embedding 模型和空用户提示词，对所有样本成功生成并校验向量后，
在一个事务中写入类别、各样本向量、SHA-256 哈希和原始向量的算术平均值。
已有同名类别时会拒绝操作，避免意外覆盖或重复调用模型。

`REVAMP+summary table` 已按以下命令生成并写入（四张原始 PNG 均为 1080×720）：

```powershell
.\.venv\Scripts\python.exe scripts/add_category_embeddings.py `
  --database src/count_and_design/resources/embeddings/category_index.sqlite `
  --images 'C:/Data/2D_design/revamp_category/summary table' `
  --project-type REVAMP `
  --source-type 'summary table' `
  --report build/summary-table/embedding-report.json
```

### DC 单线图类别整合

`Typical DC Wiring` 是前端页面类型，原始 `source_type` 仍分别为 REVAMP 的
`single_line_dc`、EVS 的 `DC SINGLE LINE DIAGRAM`，不要求两套来源库使用相同命名。
补充的五张 REVAMP 原图来自 `C:/Data/2D_design/embedding_dc_singal_line/p5`，
已沿用之前生成的 2048 维向量，没有重新调用服务或重复发送图片。

整合脚本先备份数据库，再在同一个事务内迁移五条样本、重算七个原始向量的算术平均值，
删除空的重复类别，并更新两套库的页面类型映射。样本 ID、图片名称、哈希、向量 BLOB 均保留；
EVS 只修改 `page_type`，均值和样本向量不变。
REVAMP 原有未知 provider 保持 NULL，旧均值保存在 `metadata_json.pre_merge_average_embedding`；
补充样本的原类别、模型、来源路径、预处理和哈希等记录保存在 `metadata_json.merged_sources`。
后续更换模型仍需核实向量空间；此次整合不补写未知的原始模型信息。

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts/merge_dc_wiring_references.py `
  --database src/count_and_design/resources/embeddings/category_index.sqlite `
  --backup embedding_backups/dc-wiring-before-merge-20261210.sqlite
```

备份目标必须不存在。对已整合的数据库再次执行不会重复添加样本，但需提供新的备份路径。
遇到同名图片或向量格式不一致时整个整合事务回滚，不会覆盖或丢弃样本。

该页面类型用于 Agent1 分类和复核；Agent2 仍读取 `Overall Layout`，Agent3 仍读取 `Array Layout`。

### 区分容易误判为 DC 单线图的 REVAMP 页面

按目录名新增三个独立的 `source_type`，均映射到 `Other`：

| source_type | 新增参考图 | 来源目录 |
| --- | --- | --- |
| `nec_cable_sizing` | 3 | `C:/Data/2D_design/embedding_dc_singal_line/nec_cable_sizing` |
| `tmeic_inverter_enlarged_plan_view` | 1 | `C:/Data/2D_design/embedding_dc_singal_line/tmeic_inverter_enlarged_plan_view` |
| `typical_series_stringing` | 2 | `C:/Data/2D_design/embedding_dc_singal_line/typical_series_stringing` |

保留既有通用类别 `cable_sizing_calculations`、`pcu_enlarged_plan` 和
`typical_series_stringing_details`，这些新类别依照用户选择单独建库，未合并或覆盖旧样本。
六张原图均为 9000×6000，按 Agent1 相同流程生成 1080×720 PNG，使用空用户提示词与
`Qwen3-VL-Embedding-2B` 生成 2048 维向量。先在库副本中完成三类生成和验证，再写回正式库。

六张参考图均匹配对应新源类别，原有 REVAMP 7 张和 EVS 22 张 DC 单线图样本仍匹配
`Typical DC Wiring`。NEC 三张和串联接线两张的留一检查均匹配对应新类别；
TMEIC 只有一张，无法做留一检查。这是参考样本内部验证，不代表独立测试集准确率。
在新增这三个类别时，原 2531 条样本与所有既有类别记录保持不变，EVS 库未改动。
备份位于 `embedding_backups/dc-confusers-before-add-20261210.sqlite`，
生成报告、输入 PNG、哈希和验证结果位于 `build/dc-confuser-references-20261210/`。

### 更新 EVS Chautauqua 第 33 页参考向量

2026-12-11 使用 `C:/Data/2D_design/embedding_dc_singal_line/evs_+/Moss - Chautauqua 05 IFC 06072022_33.png`
重新生成该页的 2048 维向量。该目录包含一张 9000×6000 原图，按 Agent1 相同流程转换为
1080×720 RGB PNG，使用空用户提示词和 `Qwen3-VL-Embedding-2B`。

库中已有同项目同页码的 `Moss - Chautauqua 05 IFC 06072022_p33.png`。经用户确认，
更新这条既有样本，保留样本 ID 和库内图片名称，不新增重复记录；EVS `DC SINGLE LINE DIAGRAM`
仍为 22 张，所有类别和样本总数不变。该类别均值按当前 22 条原始向量重新计算。
原始类别 provider 信息继续描述既有来源，新生成记录的模型、提示词、预处理、原图/输入哈希、
旧哈希和旧向量/均值校验值保存在 `metadata_json.reference_updates`。

其余 2536 条样本和所有其他类别记录保持不变。更新后该页匹配
`EVS+DC SINGLE LINE DIAGRAM` / `Typical DC Wiring`，原有 29 条 REVAMP/EVS DC 单线图参考检查通过。
完整更新前数据库为 `embedding_backups/evs-dc-before-refresh-20261211.sqlite`；
旧向量、旧类别均值、输入 PNG、生成报告和验证结果位于 `build/evs-dc-reference-20261211/`。

### 存储 API

`application.ai_statistics.vector_store.CategoryVectorStore` 提供：

- `import_category(...)`：新增类别及其初始样本，名称自动加项目前缀。
- `upsert_sample(...)`：新增或替换样本，并在同一事务内重算类别均值。
- `delete_sample(...)`：删除样本并重算均值；无样本的类别保留但不参与分类。
- `delete_category(...)`：删除类别和全部样本。

导入保留来源均值；编辑后均值按该类别当前原始样本向量的算术平均重算。
向量维度错误、非有限值、零向量或重算后的零均值会导致整个编辑事务回滚。
实际编辑 API 目前没有 GUI，调用方需要操作可写的数据库文件。
打包资源以只读方式加载；用户编辑库应复制到持久的用户数据目录，
然后通过 `load_category_index(path)` 加载，并传入分类 provider 的 `library` 参数。

分类仍使用 NumPy，完整保留“类别均值相似度”和“最佳样本相似度”取最大值的算法。
默认参考库通过 `bundled_category_index()` 缓存。编辑后需要重新加载库；
如修改了默认库，先调用 `bundled_category_index.cache_clear()`，
再重新创建分类任务，避免正在执行的任务混用不同版本。
