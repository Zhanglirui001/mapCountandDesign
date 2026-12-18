# 通过现有 MCP 批量纠错

完整计划执行、续修和增量审计见 [修复计划说明](REPAIR_PLANS.md)。

Python 客户端通过 stdio 使用应用的上下文、证据和修复接口。
新版本支持将完整计划交给应用后台执行；也保留原来的单批预览/提交模式。
先在应用中打开目标项目，完成必要的识别及安装朝向设置。
脚本不会自动打开项目、导入 PDF 或确认识别阶段。

## 规则与支持范围

| source | 可匹配字段 | action.op |
| --- | --- | --- |
| `nodes` | `page_number`、`entity_id`、`name` | `rename_node`、`update_node_properties` |
| `detections` | `page_number`、`entity_id`、`kind`、`parent_id`、`name`（字段须实际存在） | `update_detection`、`delete_detection`、`merge_trackers` |

规则由 `source`、非空 `where`、`action` 组成，所有条件完全相等才命中。
`action` 必须包含 `op`、具体的 `reason` 和对应操作参数，不允许覆盖对象 ID、页码。
检测规则只允许操作 Tracker/Box。参考 [规则示例](../integrations/codex/batch-rules.example.json)：

```json
[
  {
    "source": "nodes",
    "where": {"page_number": 1, "name": "CBX-O1"},
    "action": {
      "op": "rename_node",
      "name": "CBX-01",
      "reason": "已查看原图，标注中的 O 实际是数字 0"
    }
  }
]
```

同一对象被多条规则命中时停止，避免覆盖；已等于目标值的对象跳过。
无匹配时输出零操作计划和各规则命中数，不提交修改。名称规则应限定页码或实体身份，
避免把不同设备改成同一个名字。属性规则可统一设置 `panel_orientation`、
`offset_snap_step_strings` 等已支持字段，检测规则可按明确 ID/父节点筛选后重新归属。

不做模糊匹配、正则替换或根据数量差异猜测漏检。不支持的规则操作仍走原有 MCP 流程，
例如新增 Node 后添加子设备、替换完整表格、MATCHLINE 拼接。规则不执行任意脚本。

## 连接配置

在仓库根目录使用已安装项目和 MCP 可选依赖的 Python 环境（`uv sync --extra mcp`）。
复制并调整 [连接示例](../integrations/codex/batch-connection.example.json) 为 `connection.json`；
字段与现有 MCP 配置的 `command`、`args`、`cwd`、`env` 对应。
打包版服务可改成 EXE 的绝对路径，`args` 使用 `["--mcp"]`，无需 `cwd`、`env`。
脚本仍由开发环境 Python 执行，目标服务可以是打包 EXE。

通过现有 MCP 的 `list_sessions` 获取真实 `window_id`，替换以下 `WINDOW_ID`。
脚本验证窗口在线再选择，不自动改选其他项目。

## 四步操作

以下 PowerShell 命令使用工作目录中的 `connection.json`、`rules.json`。

1. 导出指定页的上下文、原图和标注图：

   ```powershell
   .venv\Scripts\python.exe -m count_and_design.integration.batch_corrections snapshot --connection connection.json --window-id WINDOW_ID --pages 1 2 --output batch-work/snapshot.json
   ```

   查看 `snapshot.json` 和旁边 `images/` 中的原图/标注图，确认规则对所有命中对象成立。
   细小符号可用 `--bbox 0.1 0.2 0.5 0.6` 导出局部；归属判断需要足够的周边上下文。
   裁剪范围外的对象不能当成已检查。

2. 明确列出已查看证据的 ID（从 snapshot 输出获取），离线生成计划：

   ```powershell
   .venv\Scripts\python.exe -m count_and_design.integration.batch_corrections plan --snapshot batch-work/snapshot.json --rules rules.json --reviewed-evidence EVIDENCE_ID_1 EVIDENCE_ID_2 --output batch-work/plan.json
   ```

   `--reviewed-evidence` 是调用者对已检查图像的明确声明，脚本不会自动断言完成视觉复核。
   获取图片或发现同一种报错，不等于确认每个对象都需要同样修改。

3. 预览一批，生成完整的改动/校验报告：

   ```powershell
   .venv\Scripts\python.exe -m count_and_design.integration.batch_corrections preview --connection connection.json --plan batch-work/plan.json --batch 0 --report batch-work/report-01.json
   ```

   到此不修改识别结果。查看 `operations`、`preview.changed_node_details`、`issue_changes`、
   `repair_checks`。新增问题、校验失败、过期证据或版本变化都会停止；被拦截预览也保留。
   报告必须使用新路径，避免覆盖提交记录。

4. 提交报告中保存的确切预览：

   ```powershell
   .venv\Scripts\python.exe -m count_and_design.integration.batch_corrections apply --connection connection.json --report batch-work/report-01.json
   ```

   发送前保存 `request_id`。返回后保存完整 receipt、实际 `repair_checks`、`issue_changes`、
   `audit_path`、`next_revision`。`published` 表示预览与发布一致且基础校验通过；是否还有
   待修复内容看 `repair_status` 和完整回执。`needs_follow_up` 不代表全部修复完成。

## 分批和故障恢复

每批最多 300 条，默认使用 300；`--batch-size` 可调小。脚本和服务共用上限常量。
同一 Node 的相关操作原子分组，同页的独立 Node 可以分批；跨 Node 归属修改会连接两个组。
页级表格、比例尺、INV 等修改会连接相关页组，continuation 的源页/参考页也作为依赖。
任何依赖组超过上限都在执行前拒绝，不静默拆散。批次编号从 0 开始。

旧的 `preview`/`apply` 模式仍使用确切版本，不能将旧版本的多个预览顺序全部提交。
推荐完整计划执行，让应用内部管理版本和进度。原图证据可在其源文件、识别参数、
目标 Node/检测框及依赖未改变时复用；覆盖图保持原版本，不伪装成最新结果。
目标发生变化时必须核对新证据；无关 Node 的修改不会迫使整页重新渲染。

提交超时或连接断开，报告记录为 `submission_unknown`，结果可能已发布。
核对项目状态/日志后，可对**同一报告**再次执行 `apply`，使用相同请求 ID、原版本、
预览 ID 查询/重试原提交。不要修改报告或更换请求 ID 盲目重试。
应用重启后，请打开已保存的历史项目，根据批次报告和当前结果核实哪些修改已保存，再为剩余目标获取新证据并重新导出。若需要保留会话中的纠错记录，关闭窗口前复制 `audit_path` 指向的文件。
`published_needs_investigation` 保留实际回执，阻止直接重试。

成功退出码为 0，校验/连接/一致性失败为 1，参数错误为 2。
不会自动回滚已提交批次或确认 Agent3 复核完成。

## 合并被拆成两框的组件台

确认原图中两个框是同一完整组件台后，可用一个原子操作替代改框加删框：

```json
{"op":"merge_trackers","page_number":10,"entity_id":"left-id","other_entity_id":"right-id","fragments_confirmed":true,"reason":"已核对原图，为同一完整组件台的两个半框"}
```

保留 `entity_id`、其父级及其余属性，边界取两框并集，移除 `other_entity_id`，
在同一预览内重建受影响的 Node。两框必须在同页、同 Node、竖向范围相交；
禁止合并独立完整组件台或通过合并强行配平 OCR。被 continuation/MATCHLINE 映射引用的框
必须先清除相应映射并重新核对。重复 ID、缺失对象和非 Tracker 均拒绝，失败不发布部分结果。

规则计划支持 `source: "detections"`、按保留 ID 精确选择，以及上述 action；
同一计划会为两框同时保留修改目标，阻止其他规则再次修改被合并框。

例如一页 200 对半框，以前需 400 项操作和至少 4 批；现在为 200 项，可放入一批。
版本、证据、预览和发布一致性检查仍保留。此轮未改变检测模型，也未降低最终全项目校验要求。
