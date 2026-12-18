import json

import pytest

from count_and_design.application.project_session import (
    NegativeBoxPositionError,
    ProjectSession,
)
from count_and_design.application.version_manager import VersionManager
from count_and_design.file_integrity import (
    IntegrityStatus,
    attach_file_integrity,
    verify_file_integrity,
)
from count_and_design.models import Inv, Node, Project
from conftest import tr_fallback


pytestmark = pytest.mark.integration


def test_saved_payload_hash_covers_project_and_history(tmp_path) -> None:
    """存档的完整性哈希必须同时覆盖项目内容与版本历史。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/file_integrity.py`` 的加哈希与校验能力，以及
    ``src/count_and_design/application/core/persistence.py`` 构建存档载荷的约定：
    按当前文件格式保存的项目会写明格式版本，并附带一份对整份内容计算的 SHA-256
    摘要，且这份摘要既覆盖项目自身的字段，也覆盖版本历史。保存后立刻校验应判为
    “未被改动”，而项目字段或历史被外部改写后都必须判为“已被改动”。依赖方是打开
    流程：用户打开项目文件时，应用正是靠这个判定决定是否提示“文件已被修改”。

    **2. 必要性（出错时的后果）**
    哈希覆盖范围少一块就会出现检测盲区。若只覆盖项目字段，一份被手工回退或篡改过
    的历史会被当成可信历史，用户回到旧节点时应用会在与当前内容不匹配的数据上重放
    变更，得到错误的数量与产品结果；若只覆盖历史，项目字段被外部改动则完全无声，
    用户按“已验证”继续出图。反过来，任何把校验做成必定失败或覆盖范围错误的改动，
    都会让正常文件一打开就提示“文件已被修改、历史已丢弃”，直接丢掉用户本来完好的
    版本历史。

    **3. 回归背景**
    与源文件同批引入：``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）新建了 file_integrity.py、把项目存档格式升到第 2 版，并同时加入
    本用例。它锁定的是该修复新增的完整性校验契约本身，而不是更早版本里一条被报出
    的哈希缺陷，因此文件未给本用例加 regression 标记。

    **4. 与其他测试的关系**
    同文件内 ``test_integrity_ignores_json_key_order_and_formatting`` 从“格式变化
    不得误报”一侧、``test_v2_without_hash_is_modified`` 与
    ``test_unsigned_legacy_history_is_read_only_across_resave`` 从缺失哈希的两种状态
    一侧补全同一机制。``tests/test_main_window_controllers.py`` 的
    ``test_project_file_controller_writes_unsaved_recovery`` 只验证刚写出的载荷能通过
    校验；``tests/test_application_workflows.py`` 的会话往返用例只验证历史存在。
    覆盖“项目字段与历史都被纳入哈希”的只有本用例。

    **5. 何时更新或删除**
    - 更新：存档格式版本、哈希算法或覆盖范围变化时，同步调整“改哪里会被判为已改动”
      的观察点；若新增对用户可见的存档字段，应确认它是否纳入覆盖并在本用例补一条。
    - 删除：仅当完整性校验机制被整体移除。若改为其他防篡改方案（签名、只读容器等），
      应把“外部改动必须可被发现”这条约定迁移到新方案的用例上。
    """

    session = ProjectSession(tr_fallback)
    session.add_inv("INV1")
    path = tmp_path / "project.json"
    session.save_project_as(str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 3
    assert verify_file_integrity(payload) is IntegrityStatus.VERIFIED

    project_tamper = json.loads(json.dumps(payload))
    project_tamper["name"] = "external change"
    assert verify_file_integrity(project_tamper) is IntegrityStatus.MODIFIED

    history_tamper = json.loads(json.dumps(payload))
    history_tamper["version_tree"]["current_id"] = "external change"
    assert verify_file_integrity(history_tamper) is IntegrityStatus.MODIFIED


def test_integrity_ignores_json_key_order_and_formatting() -> None:
    """完整性校验不得因 JSON 键顺序或缩进换行变化而误报“已被改动”。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/file_integrity.py`` 中哈希计算的一个用户可见约定：
    摘要是对内容的规范化形式计算的，与键的书写顺序、缩进宽度和换行方式无关。因此，
    一份先附加哈希、再被打乱键顺序、用另一种缩进重新序列化并被重新解析的文件，仍应
    判为“未被改动”。依赖方是所有经过再次序列化的项目文件：应用自己另存、编辑器或
    脚本对 JSON 做格式化、以及跨平台换行差异，都不应被当成外部篡改。

    **2. 必要性（出错时的后果）**
    如果摘要绑定了原始字节或键顺序，那么一次纯粹“排版性质”的重新保存就会让应用判定
    文件被改过。用户会看到“文件已被修改、此前的历史已被丢弃”的提示，本来完好可用的
    版本历史被清空——这是不可逆的数据损失，而且用户无从判断自己到底改了什么。误报比
    漏报更常见、也更难解释，因此这条不变量是整套校验能否日常使用的前提。

    **3. 回归背景**
    非回归用例：本用例与 ``src/count_and_design/file_integrity.py`` 同批引入于
    ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``（2026-08-24），该提交
    新建了规范化哈希机制并同时写入本用例；此前不存在“哈希受格式影响”的缺陷报告，
    文件也未加 regression 标记。

    **4. 与其他测试的关系**
    ``test_saved_payload_hash_covers_project_and_history`` 验证的是“改动必须被发现”
    （覆盖范围与灵敏度），本用例验证的是相反方向的“无实质改动不得误报”（稳定性），
    两者缺一不可。``tests/test_main_window_controllers.py`` 的
    ``test_project_file_controller_writes_unsaved_recovery`` 只断言刚写出的恢复文件
    能通过校验，不涉及键顺序或缩进变化；tests/ 内没有第二个用例从“重新格式化后仍
    可信”这一侧保护哈希。

    **5. 何时更新或删除**
    - 更新：规范化策略改变时（例如改为二进制存档、改用其他序列化器），保留“格式变化
      不误报”的观察方式即可，不要退化成比较原始字节；若将来引入签名，同样要验证
      签名对序列化形式不敏感。
    - 删除：仅当完整性校验机制被整体移除、且不再有“文件被再次序列化”的场景。删除前
      应把“纯排版改动不算篡改”这条约定迁移到新的校验方案用例中。
    """

    payload = attach_file_integrity(Project(name="P").to_dict())
    reordered = dict(reversed(list(payload.items())))
    reparsed = json.loads(json.dumps(reordered, indent=8, ensure_ascii=False))
    assert verify_file_integrity(reparsed) is IntegrityStatus.VERIFIED


def test_v2_without_hash_is_modified() -> None:
    """当前格式的存档缺少完整性哈希时，必须判为“已被改动”而非可放行的旧文件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/file_integrity.py`` 对两种“没有哈希”情形的区分：
    只有旧格式（第 1 版存档）缺少哈希才算可加载但历史只读的“旧文件”；当前格式
    （第 2 版存档）缺少哈希则视为内容不可信，直接判为“已被改动”。依赖方是打开流程：
    两种状态在界面上对应完全不同的提示与处置——旧文件保留只读历史，当前格式文件
    丢弃历史。

    **2. 必要性（出错时的后果）**
    这条边界是防篡改的底线。若把当前格式里被剥掉哈希的文件也当作无害的旧文件，那么
    任何手工删掉哈希字段的人都能绕开校验，还能继续查看并使用一段无法验证的历史，
    整套哈希保护形同虚设；反过来，若放宽到“只要没有哈希就拒绝打开”，旧版用户升级后
    的历史文件将无法打开，属于可用性倒退。因此必须按存档格式版本精确分流。

    **3. 回归背景**
    非回归用例：与 ``src/count_and_design/file_integrity.py`` 同批引入于
    ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``（2026-08-24）。该提交
    同时定义了“第 1 版无哈希＝旧文件、第 2 版无哈希＝被改动”的分流规则和本用例，
    没有更早的独立缺陷报告，文件也未加 regression 标记。

    **4. 与其他测试的关系**
    ``test_unsigned_legacy_history_is_read_only_across_resave`` 保护旧格式那一支
    （可打开、历史只读），``test_saved_payload_hash_covers_project_and_history`` 与
    ``test_modified_file_opens_current_project_and_discards_history`` 保护“有哈希但
    不匹配”这一支。唯独本用例钉住“按存档格式版本决定缺哈希时的归属”这条分界，
    tests/ 内没有同类用例。

    **5. 何时更新或删除**
    - 更新：再次提升存档格式版本时，需要同步更新本用例所依据的“当前格式”取值，并
      确认旧格式仍走只读分支；若未来取消旧格式兼容，应把两个分支合并成一条新约定。
    - 删除：仅当完整性校验与旧格式兼容支持都被移除时。删除前需把“缺哈希的当前格式
      文件不可信”这条约定迁移到新的加载校验用例中。
    """

    assert verify_file_integrity(Project(name="P").to_dict()) is IntegrityStatus.MODIFIED


def test_modified_file_opens_current_project_and_discards_history(tmp_path) -> None:
    """外部改动过的项目文件仍可打开其内容，但不可信的历史必须被丢弃。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/project_session.py`` 打开流程对“已被
    改动”状态的处理约定：只要校验判定文件被外部改过，应用照常载入文件里当前的项目
    内容（名称等可见数据保持用户改后的样子），但不会沿用文件里那段历史——历史从头
    开始，初始状态之外没有任何旧节点。依赖方是界面打开流程：
    ``src/count_and_design/gui/controllers/project_file.py`` 据此向用户提示“文件
    内容与保存时的哈希不一致，项目已打开，但此前的历史已被丢弃”。

    **2. 必要性（出错时的后果）**
    两个极端都会伤到用户。若因为哈希不匹配就拒绝打开，用户手工修过一个字符的项目将
    彻底打不开，等于丢失现场；若仍保留并允许回退那段历史，应用会在与当前内容不匹配
    的数据上重放旧变更，得到错误的节点数量、线长与产品清单——错误还很隐蔽，因为界面
    看上去一切正常。因此“数据照常打开、历史丢弃”是唯一兼顾可恢复性与正确性的处置，
    也正是用户提示文案所承诺的语义。

    **3. 回归背景**
    与修复同批引入：``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）在引入哈希校验的同时给出这条处置规则，并写入本用例。它锁定的正是
    该修复针对“历史回退在不一致数据上重放”的处置结果，而不是更早版本中另一条独立的
    缺陷；文件未给本用例加 regression 标记。

    **4. 与其他测试的关系**
    ``tests/test_main_window_controllers.py`` 的
    ``test_project_file_controller_warns_when_modified_history_is_reset`` 在下游用
    替身验证“已被改动”分支的提示文案与“旧文件”分支不同，但不触碰真实加载；
    ``test_saved_payload_hash_covers_project_and_history`` 只验证判定结果本身。
    “真实打开一份被改过的文件后，内容在、历史空”这一完整链路只有本用例覆盖。

    **5. 何时更新或删除**
    - 更新：打开流程对不可信文件的处置若改变（例如改为提示后按用户选择重算哈希，或
      保留历史但标记为只读），必须同步改写本用例，并同步下游提示文案的用例；若把
      “历史丢弃”改成“历史只读”，要明确两者对用户可逆性的差异。
    - 删除：仅当不再区分文件可信状态、或不再加载历史时。删除前应把“不可信历史不得
      被回退使用”这条约定迁移到新的加载流程用例。
    """

    session = ProjectSession(tr_fallback)
    session.add_inv("INV1")
    path = tmp_path / "project.json"
    session.save_project_as(str(path))

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["name"] = "Externally edited"
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = ProjectSession(tr_fallback)
    status = restored.open_project(str(path))
    assert status is IntegrityStatus.MODIFIED
    assert restored.project.name == "Externally edited"
    assert restored.version_manager.current_id == "_root"
    assert len(restored.version_manager.get_tree()[0]["children"]) == 0


def test_negative_special_rows_require_confirmation_and_load_as_zero(
    tmp_path,
) -> None:
    """含负数 Special Row 的存档必须先请求确认，确认后才以 0 载入。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/project_session.py`` 与
    ``src/count_and_design/application/core/persistence.py`` 共同约定的加载规则：
    打开文件时先统计有几个节点的 Special Row 为负数，只要存在负数且调用方未明确
    选择“修复后加载”，就中止并报告待修复的节点数量；此时会话必须保持原样（仍持有
    原先的项目、尚未绑定文件），取消确认不会得到半加载状态。只有显式要求修复后才
    继续：文件仍判为未被改动，且这些负数一律按 0 读入。界面打开流程据此弹出确认框
    并复述数量，编辑器侧的取值遵循同一不变量（``src/count_and_design/models/node.py``）。

    **2. 必要性（出错时的后果）**
    Special Row 表示汇流箱在方阵中的位置，是一个非负的布局偏移，不能表达额外的
    线缆长度。负值一旦被默默接受，会参与槽位与线缆长度的推算，使该节点的统计与
    产品清单出错，而界面不会给出任何异常。若在用户确认之前就改写了会话状态，用户
    点“取消”后项目却已被替换，可能覆盖正在编辑的内容；修复后的加载若被判为“文件
    已被改动”，用户选择修复后反而会看到“历史被丢弃”的错误提示。

    **3. 回归背景**
    回归用例（文件未带 ``@pytest.mark.regression``，但明显锁定已修复缺陷）：
    ``210e85c fix: 添加Special Row负值校验``（2026-09-01，CHANGELOG 1.7.7）之前，
    编辑器允许直接写入负数，旧存档中的负数在打开时也被原样接受；该提交加入加载时
    计数与确认、强制归零的模型约束，并在本文件补入本用例。该用例本应叠加
    regression 标记，当前仅随文件带 integration 标记。

    **4. 与其他测试的关系**
    同一修复还补了下游两层：``tests/test_main_window_controllers.py`` 的
    ``test_project_file_controller_can_cancel_negative_special_row_load`` 与
    ``test_project_file_controller_confirms_and_normalizes_negative_special_rows``
    用替身验证确认框与“按确认结果再次打开”的行为；``tests/test_viewmodels.py`` 的
    编辑器用例覆盖手工输入负数这条通道，两者都不经过真实文件解析。本用例是唯一从
    真实存档出发、同时覆盖“拒绝时状态不变”与“确认后归零并仍判为可信”的用例。

    **5. 何时更新或删除**
    - 更新：加载时的修复策略、异常携带的信息或确认后的状态改变时同步改写；若改为把
      负数写回文件（而非只在内存归零），要补充“重写后哈希与提示如何变化”的断言，并
      同步更新编辑器输入通道的用例。
    - 删除：仅当 Special Row 不再是位置语义、或模型允许负值时。删除前应把“负数
      必须显式确认才可修复加载、拒绝时不得改动会话”迁移到新的模型校验用例。
    """

    project = Project(
        name="Needs repair",
        invs=[Inv("INV1", nodes=[Node("N1"), Node("N2")])],
    )
    payload = project.to_dict()
    payload["invs"][0]["nodes"][0]["special_row"] = -1
    payload["invs"][0]["nodes"][1]["special_row"] = -2.5
    path = tmp_path / "negative-box-position.json"
    path.write_text(
        json.dumps(attach_file_integrity(payload)),
        encoding="utf-8",
    )

    session = ProjectSession(tr_fallback)
    previous_project = session.project
    with pytest.raises(NegativeBoxPositionError) as raised:
        session.open_project(str(path))

    assert raised.value.count == 2
    assert session.project is previous_project
    assert session.current_file is None

    status = session.open_project(
        str(path),
        normalize_negative_special_rows=True,
    )
    assert status is IntegrityStatus.VERIFIED
    assert [
        node.special_row for node in session.project.invs[0].nodes
    ] == [0.0, 0.0]


def test_unsigned_legacy_history_is_read_only_across_resave(tmp_path) -> None:
    """旧格式（无哈希）文件的历史只读，且这条只读状态在重存后依然保持。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/project_session.py`` 加载旧文件的约定，
    以及 ``src/count_and_design/application/version_manager.py`` 中历史节点只读与
    导航边界的语义：一份第 1 版存档（没有完整性哈希）可以打开，判为“旧文件”，其中
    打开时刻的状态是唯一可继续操作的边界，更早的历史节点一律只读、不可回退；用户可在
    边界上继续产生新版本并保存。保存后文件变为带哈希的可信文件，但此前那些不可信的旧
    节点仍保持只读，新产生的边界则可以正常回退。依赖方是界面打开流程对旧文件的提示：
    “该旧版文件没有完整性哈希，原有历史仅供查看，新历史将从当前打开状态开始”。

    **2. 必要性（出错时的后果）**
    无哈希的历史无法与文件内容互相印证，若允许回退，应用会在可能已不匹配的数据上重放
    补丁，导致项目内容、节点数量与产品结果出错——这正是历史回退兼容性问题最危险的
    形态。但如果连打开时刻的边界也一起锁死，旧版用户升级后既不能撤销也不能再建版本，
    可用性同样受损。重存之后若因为文件“现在有哈希了”就把旧节点解锁，用户会误以为
    那些历史已被验证，重新获得回退不可信数据的能力，保护在第二次保存后失效。

    **3. 回归背景**
    与修复同批引入：``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）引入旧文件只读策略、历史格式第 2 版与规范化哈希，并同时写入本用例，
    ``DATA_TYPES.md`` 记录了同一约定。本用例锁定该策略在“打开—新版本—保存—重开”
    全过程中的持续性，文件未加 regression 标记。

    **4. 与其他测试的关系**
    同文件内 ``test_v2_without_hash_is_modified`` 覆盖“当前格式缺哈希”这一支、
    ``test_modified_file_opens_current_project_and_discards_history`` 覆盖“哈希不
    匹配、历史丢弃”这一支，三者合起来才是完整的加载分流。``tests/test_undo_redo.py``
    覆盖版本树的常规提交、回退与新建项目后的清空，但从不从旧文件加载历史；
    ``tests/test_application_workflows.py`` 的
    ``test_project_session_owns_file_and_version_state`` 只对带哈希文件做一次往返。
    “旧节点在重存后仍只读”只有本用例保护。

    **5. 何时更新或删除**
    - 更新：若旧格式支持策略变化（例如提供一次性迁移把旧历史转为可信），需同步改写本
      用例并新增迁移用例；历史节点只读或边界的语义变化也要同步下游提示文案用例。
    - 删除：仅当不再支持打开第 1 版存档时。删除前应把“不可验证的历史不得回退、且该
      限制不因再次保存而解除”这条约定迁移到新的兼容性或迁移测试中。
    """

    project = Project(name="Legacy")
    manager = VersionManager()
    pre = project.to_dict()
    project.invs.append(Inv("INV1"))
    manager.commit(pre, project, "add")
    boundary_id = manager.current_id

    payload = project.to_dict()
    payload["schema_version"] = 1
    payload["version_tree"] = manager.to_dict()
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    session = ProjectSession(tr_fallback)
    assert session.open_project(str(path)) is IntegrityStatus.LEGACY_UNSIGNED
    assert not session.version_manager.can_navigate_to("_root")
    assert not session.version_manager.get_node(boundary_id).locked

    session.add_inv("INV2")
    new_id = session.version_manager.current_id
    assert session.checkout_node(boundary_id)
    assert session.checkout_node(new_id)
    session.save_project()

    reopened = ProjectSession(tr_fallback)
    assert reopened.open_project(str(path)) is IntegrityStatus.VERIFIED
    assert reopened.version_manager.get_node("_root").locked
    assert reopened.version_manager.can_navigate_to(boundary_id)
