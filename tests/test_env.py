"""Tests for source and frozen executable environment-file discovery."""

from pathlib import Path
import os
import sys

import pytest

from count_and_design.application.env import (
    env_load_report,
    load_env_file,
    resolve_env_path,
    write_embedded_env,
)


pytestmark = pytest.mark.unit


def test_build_excludes_runner_overrides_and_preserves_credentials(tmp_path):
    source = tmp_path / ".env"
    destination = tmp_path / "embedded.env"
    source.write_text(
        '# private comment\nOPENROUTER_API_KEY="key=example"\nOPENROUTER_API_KEY=\n'
        'MINERU_BASE_URL=https://mineru.invalid\nUPDATER_GITLAB_PROJECT_PATH=demo/test\n'
        'AGENT3_CAB_CONFIDENCE=0.001\nAGENT3_CAB_MAX_DET=300\n'
        'AGENT3_CLUSTER_CROP_DPI=600\nBEDROCK_TRANSPORT_MAX_ATTEMPTS=2\n'
        'OPENROUTER_TRANSPORT_MAX_ATTEMPTS=2\nLYNX_CLUSTER_FALLBACK_MODEL=old\n'
        'SYSTEMONE_BASE_URL=https://openrouter.ai/api\nLLM_API_KEY=EMPTY\n'
        'ENV_FILE=redirect.env\nUNKNOWN_SETTING=old\n', encoding="utf-8-sig",
    )
    write_embedded_env(source, destination)
    assert destination.read_text(encoding="utf-8").splitlines() == [
        'OPENROUTER_API_KEY="key=example"',
    ]


def test_resolve_env_path_finds_pyinstaller_bundled_env(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """打包后的 EXE 必须能在内置数据目录里发现随包发布的 .env 配置文件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/env.py`` 中 ``resolve_env_path`` 的
    对外行为：程序以 PyInstaller 冻结形态运行时，如果用户没有用 ``ENV_FILE``
    指定配置文件，函数应把解包目录（内置数据目录）中随包发布的 ``.env`` 视为有效
    配置来源并返回它。"打包产物自带默认配置"就是这里保护的约定——``main.py``
    启动即调用 ``load_env_file()``，由它经由此函数决定去哪里读配置；现场拿到 EXE
    的用户不额外放置任何文件，也应当能读到打包时随附的默认配置并正常使用需要模型
    服务的功能。

    **2. 必要性（出错时的后果）**
    一旦内置目录中的配置文件不再被发现，打包版启动后就读不到随包配置。而配置缺失
    通常不会在启动时立刻暴露，而是等到用户第一次调用依赖服务、必需配置校验失败时
    才报错：用户看到"缺少配置项"的提示，图纸识别、节点命名等 AI 功能全部不可用，
    却无法自行判断是打包漏掉了文件还是查找逻辑失效。这种"源码运行正常、发出去的
    EXE 一用 AI 就报错"的问题排查成本极高，必须在发布前由本用例挡住。

    **3. 回归背景**
    非回归用例。冻结环境查找分支与本用例由 ``74fe712 chore: 本地打包``
    （2026-08-31）一并引入，随后 ``413c745 fix: load bundled .env reliably in
    Windows EXE builds``（2026-09-09）重写了候选顺序与优先级；但"只有内置文件
    存在时返回内置文件"这一结论在修复前后均成立，并非被修复的缺陷，因此未叠加
    ``regression`` 标记（当前仅有模块级 ``unit`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py`` 等用例通过把 ``ENV_FILE`` 指向临时或
    不存在的文件来隔离环境，消费的是下游"按指定路径加载配置"，并不检查自动查找
    顺序；本文件另外两条用例分别覆盖"可执行文件旁的文件优先"与"加载全部候选来源
    且文件值优先于进程环境"。本用例是"内置数据目录中的配置文件会被发现"的唯一保护。

    **5. 何时更新或删除**
    - 更新：打包数据目录的约定改变时（内置文件名、解包目录的获取方式变化），同步
      调整本用例构造的运行形态；查找顺序或优先级变化时，先改本文件的期望再改实现。
    - 删除：仅当 EXE 不再随包发布默认配置、或自动查找机制被另一种实现整体取代时。
      删除前应把"打包版必须自带可用默认配置"这条约定迁移到新实现的用例中。
    """

    exe_dir = tmp_path / "exe"
    bundle_dir = tmp_path / "bundle"
    working_dir = tmp_path / "cwd"
    exe_dir.mkdir()
    bundle_dir.mkdir()
    working_dir.mkdir()
    bundled_env = bundle_dir / ".env"
    bundled_env.write_text("TEST_VALUE=embedded\n", encoding="utf-8")

    monkeypatch.delenv("ENV_FILE", raising=False)
    monkeypatch.chdir(working_dir)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "app.exe"))

    assert resolve_env_path(None) == bundled_env


def test_external_env_beside_exe_overrides_bundled_env(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """放在可执行文件旁边的 .env 必须优先于打包内置的 .env 生效。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/env.py`` 中配置来源的优先级约定：
    当冻结程序的内置数据目录与可执行文件所在目录同时存在 ``.env`` 时，
    ``resolve_env_path`` 应返回可执行文件旁的那一份，即"外部文件覆盖内置默认值"。
    这条约定面向现场部署：交付的 EXE 自带打包时的默认配置，测试或运维人员只要把
    一份新的 ``.env`` 放到 EXE 旁边，就能把后端地址、密钥等切换到另一套环境，
    无需重新打包。``resolve_env_path`` 返回谁，``load_env_file`` 就以谁为准。

    **2. 必要性（出错时的后果）**
    如果优先级颠倒或外部文件被忽略，现场修改的配置就不会生效：用户明明把 ``.env``
    放在 EXE 旁并填好了正确的服务地址，程序仍然连到打包时写死的地址，表现为鉴权
    失败、连不上服务或数据写进错误环境。这类故障不会提示"配置未生效"，而是以网络
    错误、认证失败等形式出现，排查时容易误判为服务端问题，甚至把生产流量指向测试
    环境。反过来若外部文件被无条件采用而无内置兜底，缺少外部文件时又会配置缺失。

    **3. 回归背景**
    非回归用例，但优先级顺序是修复后定型的。本用例随冻结环境查找功能由
    ``74fe712 chore: 本地打包``（2026-08-31）引入，当时外部文件已优先；
    ``413c745 fix: load bundled .env reliably in Windows EXE builds``
    （2026-09-09）把候选来源改为按加载顺序排列、以最后一个存在的文件为准，并给
    本用例补上了工作目录隔离，避免仓库根目录的 ``.env`` 干扰期望。该修复针对的是
    "打包版没有可靠加载内置 .env"，本用例锁定的"外部优先"结论在其中被重新确立，
    但当前未加 ``regression`` 标记。

    **4. 与其他测试的关系**
    本文件第一条用例只验证"仅有内置文件时能被发现"，第三条验证"多来源叠加与文件
    值优先于进程环境"，都不覆盖这条"同时存在时外部胜出"的排序；
    ``tests/test_llm_client.py``、``tests/test_embedding_client.py``、
    ``tests/test_ocr_providers.py`` 等把 ``ENV_FILE`` 指向临时或不存在的文件，
    仅用于隔离环境、消费加载结果，不验证优先级。本用例是"可执行文件旁的配置文件
    优先于内置"的唯一保护。

    **5. 何时更新或删除**
    - 更新：部署约定变化时，例如改为只认外部文件、或新增更高优先级的来源目录，
      应同步调整本用例的期望与构造方式；内置文件名的变化也要在此体现。
    - 删除：仅当"外部文件覆盖内置默认值"这一能力被取消时。删除前应把该部署约定
      以及替代它的配置下发方式写入部署文档，并迁移到对应的新用例。
    """

    exe_dir = tmp_path / "exe"
    bundle_dir = tmp_path / "bundle"
    exe_dir.mkdir()
    bundle_dir.mkdir()
    external_env = exe_dir / ".env"
    external_env.write_text("TEST_VALUE=external\n", encoding="utf-8")
    (bundle_dir / ".env").write_text("TEST_VALUE=embedded\n", encoding="utf-8")

    monkeypatch.delenv("ENV_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "app.exe"))

    assert resolve_env_path(None) == external_env


def test_env_files_override_process_environment_in_load_order(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """配置文件优先于进程环境，多个候选文件按加载顺序后者覆盖前者。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/env.py`` 中 ``load_env_file`` 的装配
    约定：冻结运行时依次加载内置数据目录、可执行文件旁、工作目录下的 ``.env``，
    越靠后的文件优先级越高；这些文件中的非空值优先于进程环境变量，进程环境只在
    某个键未被任何文件定义（或定义为空）时作为回退。谁依赖它：``main.py`` 启动即
    调用它装配配置，``config.py``、更新器以及 LLM/OCR 供应商工厂都以同一结果为
    输入；现场通过 ``.env`` 下发密钥或地址时，不应该被机器上残留的同名环境变量
    覆盖。

    **2. 必要性（出错时的后果）**
    若进程环境仍压过 ``.env``，现场改了项目配置却不生效，表现为"密钥/地址换了
    但程序仍用旧值"；系统或 CI 里残留的旧密钥还会悄悄覆盖项目文件，导致鉴权失败
    或把请求发到错误环境。若只加载第一个命中的文件，内置配置会被整体忽略，工作
    目录里为某台机器定制的配置也读不到。两个方向都会产生静默的错误配置，而不是
    清晰报错，排查时很难定位到配置来源。

    **3. 回归背景**
    本用例原先锁定 ``413c745 fix: load bundled .env reliably in Windows EXE
    builds``（2026-09-09）确立的"进程环境最高优先"；按使用方 2026-11-12 的
    要求，优先级已反转为"``.env`` 优先、进程环境回退"，断言随之改写成文件值
    胜出，并保留"全部候选来源都会加载、后者覆盖前者"的部分。当前未加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py``、``tests/test_embedding_client.py``、
    ``tests/test_ocr_providers.py``、``tests/test_agent3_node_label_providers.py``
    等把 ``ENV_FILE`` 指向不存在或临时文件以避免环境串扰，是同一下游函数的消费
    者；``tests/test_roboflow_client.py`` 的加载用例已同步改为期望文件值胜出；
    同文件的空值用例与报告用例分别保护"空值不算文件提供"和"回退项可见"这两个新
    约定。本用例是"多个文件按顺序覆盖且文件压过进程环境"的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：加载来源、叠加顺序或"文件优先/进程回退"的规则调整时，必须同步改写
      本用例的期望；如果新增来源（例如用户配置目录），应在此补充相应场景而不是
      另建重复用例。
    - 删除：仅当配置系统被换成不基于 ``.env`` 的实现时。删除前应把"多来源按
      优先级叠加、.env 非空值优先于进程环境"这两条约定迁移到新实现的用例中。
    """

    exe_dir = tmp_path / "exe"
    bundle_dir = tmp_path / "bundle"
    working_dir = tmp_path / "cwd"
    exe_dir.mkdir()
    bundle_dir.mkdir()
    working_dir.mkdir()
    (bundle_dir / ".env").write_text("TEST_VALUE=embedded\n", encoding="utf-8")
    (exe_dir / ".env").write_text("TEST_VALUE=external\n", encoding="utf-8")
    (working_dir / ".env").write_text(
        "TEST_VALUE=working\nTEST_LOADED_FROM_FILE=working\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("ENV_FILE", raising=False)
    monkeypatch.setenv("TEST_VALUE", "process")
    # 空值不算"文件提供"，且 teardown 会把它删掉，避免污染后续用例。
    monkeypatch.setenv("TEST_LOADED_FROM_FILE", "")
    monkeypatch.chdir(working_dir)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "app.exe"))

    load_env_file()

    assert os.environ["TEST_LOADED_FROM_FILE"] == "working"
    assert os.environ["TEST_VALUE"] == "working"
    report = env_load_report()
    assert report is not None
    assert report.paths == (
        bundle_dir / ".env",
        exe_dir / ".env",
        working_dir / ".env",
    )
    assert report.key_count == 2
    assert report.fallback_keys == ()


def test_empty_env_file_value_falls_back_to_process_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """空值视为未配置，进程环境仍可作为回退。

    **1. 目的 / 保护的约定**
    保护 ``env.py`` 对空值的判定：``.env`` 中写成 ``KEY=`` 或 ``KEY=""`` 时不算
    提供了配置，``load_env_file`` 不得用它覆盖进程环境里已有的非空值。现场常用
    空值表示"这一项走默认或外部回退"，而不是把已有配置清空。

    **2. 必要性（出错时的后果）**
    若空值直接写入进程环境，``env_required`` 会误报缺项，或 ``env_str`` 把进程
    环境里本来有效的地址/密钥丢掉，表现为"系统里明明配了却报没配"。这类问题不会
    在启动时明确指向空值行，排查成本高。

    **3. 回归背景**
    随 2026-11-12 的优先级调整引入：文件优先后，必须同时定义"空值不算文件提供"，
    否则模板里的空行会把系统回退通道堵死。此前的进程环境优先实现天然规避这一点。

    **4. 与其他测试的关系**
    同文件的文件优先用例覆盖非空值胜出；报告用例覆盖回退项会出现在启动提示里。
    本用例只钉住"空值不覆盖"这一边界。

    **5. 何时更新或删除**
    - 更新：空值语义变化（例如改为"空值即清空"）时同步改写期望。
    - 删除：仅当空值不再允许回退、或配置系统整体替换时；删除前迁移"空值等于
      未配置"的约定。
    """

    env_file = tmp_path / "values.env"
    env_file.write_text(
        'OPENROUTER_API_KEY=\nOPENROUTER_MODEL=""\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ENV_FILE", str(env_file))
    monkeypatch.setenv("OPENROUTER_API_KEY", "process-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "process/model")

    load_env_file()

    assert os.environ["OPENROUTER_API_KEY"] == "process-key"
    assert os.environ["OPENROUTER_MODEL"] == "process/model"


def test_report_lists_settings_that_fell_back_to_process_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回退到进程环境的配置项要出现在启动报告里。

    **1. 目的 / 保护的约定**
    保护 ``load_env_file`` 的 ``EnvLoadReport``：某个应用配置键在 ``.env`` 中
    缺失（或为空）而进程环境提供了非空值时，该键要进入 ``fallback_keys``，
    ``main.py`` 据此在状态栏提示用户。报告只按照 ``.env.example`` 的键清单检查，
    避免把 ``PATH`` 这类系统变量或应用不认识的变量误报为回退项。

    **2. 必要性（出错时的后果）**
    如果回退项不可见，用户会以为程序仍在用 ``.env``，实际却用了机器上残留的
    系统变量；权限、地址或密钥来源不一致时，症状是"配置文件明明改了却没生效"。
    启动提示与日志必须能点名具体配置项。

    **3. 回归背景**
    随 2026-11-12 的"文件优先、系统变量回退"调整新增。此前进程环境最高优先，
    不存在"回退"概念，也没有报告。

    **4. 与其他测试的关系**
    同文件的文件优先用例验证非空文件值胜出；空值用例验证空值不覆盖；
    ``tests/test_env.py`` 之外的配置用例只断言各配置项取值，不检查回退报告。
    本用例是回退键清单与"只报告应用配置键"的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：键清单来源或报告字段变化时同步调整；新增报告字段应在此补充断言。
    - 删除：仅当启动提示机制被移除或改为不依赖报告时；删除前迁移"回退项必须
      对用户可见"的约定。
    """

    env_file = tmp_path / "values.env"
    env_file.write_text("ROBOFLOW_API_KEY=file-key\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text(
        "OPENROUTER_API_KEY=\nROBOFLOW_API_KEY=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENV_FILE", str(env_file))
    monkeypatch.setenv("OPENROUTER_API_KEY", "process-key")
    monkeypatch.setenv("ROBOFLOW_API_KEY", "process-key")

    load_env_file()

    assert os.environ["ROBOFLOW_API_KEY"] == "file-key"
    assert os.environ["OPENROUTER_API_KEY"] == "process-key"
    report = env_load_report()
    assert report is not None
    assert report.paths == (env_file,)
    assert report.key_count == 1
    assert report.fallback_keys == ("OPENROUTER_API_KEY",)


def test_env_file_cannot_redirect_env_file_discovery(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """配置文件不得改写 ``ENV_FILE``，否则后续加载会被静默重定向。

    **1. 目的 / 保护的约定**
    保护 ``load_env_file`` 的保护键集合：``ENV_FILE`` 只用来选择配置文件，任何
    ``.env`` 里的同名行都不得写回进程环境，否则下一次加载会改读另一个文件。

    **2. 必要性（出错时的后果）**
    若配置文件能覆盖 ``ENV_FILE``，一次误写就会让程序在后续调用中悄悄切换配置
    来源，表现为"启动时读对了、运行中配置变了"，极难定位。

    **3. 回归背景**
    随 2026-11-12 的文件优先调整新增：文件值开始覆盖进程环境后，必须显式保护
    这个引导键，否则旧实现中"进程环境已在、文件跳过"的隐含保护会失效。

    **4. 与其他测试的关系**
    文件优先用例覆盖普通键的覆盖顺序；本用例只保护 ``ENV_FILE`` 这个引导键。
    ``tests/test_env.py`` 之外没有用例检查该键。

    **5. 何时更新或删除**
    - 更新：配置发现机制改为显式参数、不再依赖 ``ENV_FILE`` 时同步调整。
    - 删除：仅当 ``ENV_FILE`` 不再是配置来源开关时；删除前迁移"配置文件不得
      改变配置来源"的约定。
    """

    env_file = tmp_path / "values.env"
    other = tmp_path / "other.env"
    env_file.write_text(
        f"ENV_FILE={other}\nTEST_VALUE=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENV_FILE", str(env_file))

    load_env_file()

    assert os.environ["ENV_FILE"] == str(env_file)
    assert os.environ["TEST_VALUE"] == "from-file"
