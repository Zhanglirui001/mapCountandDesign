"""Build guards that keep source runs and packaged builds on one interpreter."""

from __future__ import annotations

import importlib.util
import ast
from pathlib import Path
import platform
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
_MODULE_PATH = REPO / "scripts" / "build_support.py"
_MODULE_SPEC = importlib.util.spec_from_file_location(
    "count_design_build_support", _MODULE_PATH
)
assert _MODULE_SPEC is not None and _MODULE_SPEC.loader is not None
build_support = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(build_support)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("onedir", [False, True])
@pytest.mark.parametrize("target_platform", ["win32", "darwin"])
def test_spec_keeps_directory_dependencies_outside_executable(onedir, target_platform):
    """Run the spec's output construction without collecting real libraries.

    Directory bundles must keep every binary and resource in COLLECT, otherwise
    the supposedly fast MCP launcher still extracts them on every startup.
    Default release builds retain their self-contained executable, including
    the macOS bundle wrapper.
    """
    tree = ast.parse((REPO / "count_and_design.spec").read_text(encoding="utf-8"))
    start = next(index for index, node in enumerate(tree.body)
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "pyz" for target in node.targets))
    calls = {}

    def constructor(name):
        def record(*args, **kwargs):
            result = SimpleNamespace(args=args, kwargs=kwargs)
            calls[name] = result
            return result
        return record

    analysis = SimpleNamespace(pure=["modules"], zipped_data=["zipped"],
                               scripts=["entry"], binaries=["native libraries"],
                               zipfiles=["archives"], datas=["models and configuration"])
    namespace = {name: constructor(name) for name in ("PYZ", "EXE", "COLLECT", "BUNDLE")}
    namespace.update(a=analysis, sys=SimpleNamespace(platform=target_platform),
                     _build_options=SimpleNamespace(onedir=onedir), _version="test")
    exec(compile(ast.Module(body=tree.body[start:], type_ignores=[]), "<spec outputs>", "exec"), namespace)

    executable = calls["EXE"]
    assert executable.kwargs["exclude_binaries"] is onedir
    dependencies = (analysis.binaries, analysis.zipfiles, analysis.datas)
    if onedir:
        assert executable.args[2:5] == ([], [], [])
        assert calls["COLLECT"].args == (executable, *dependencies)
    else:
        assert executable.args[2:5] == dependencies
        assert "COLLECT" not in calls
    if target_platform == "darwin":
        assert calls["BUNDLE"].args == (calls["COLLECT"] if onedir else executable,)
    else:
        assert "BUNDLE" not in calls


def _write_pin(directory: Path, value: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    pin = directory / ".python-version"
    pin.write_text(value, encoding="utf-8")
    return pin


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MZ")
    return path


def _dlls(directory: Path, *names: str, folder: str = "DLLs") -> dict[str, Path]:
    return {name: _touch(directory / folder / name) for name in names}


def test_missing_or_empty_pin_fails_the_build(tmp_path) -> None:
    """没有 pin 或只有注释时构建必须失败，不能默默用当前解释器。

    **1. 目的 / 保护的约定**
    保护"构建必须声明解释器"：缺失或空的 `.python-version` 抛 RuntimeError。

    **2. 必要性（出错时的后果）**
    缺失时静默继续，会让任意解释器都能打出安装包，"源码与打包一致"就失去保证。

    **3. 回归背景**
    非回归用例：与 pin 一起引入。

    **4. 何时更新或删除**
    - 更新：若允许从 CI 变量提供版本，补充对应分支。
    - 删除：仅当构建不再要求版本声明。
    """

    with pytest.raises(RuntimeError, match="missing"):
        build_support.pinned_python_version(tmp_path)

    _write_pin(tmp_path, "\n# 只有一个注释\n")
    with pytest.raises(RuntimeError, match="does not name"):
        build_support.pinned_python_version(tmp_path)


def test_build_rejects_a_drifted_interpreter(tmp_path, monkeypatch) -> None:
    """构建解释器与 pin 不一致时必须报错并给出可执行的处理方法。

    **1. 目的 / 保护的约定**
    保护"打包解释器 = 源码解释器"：版本不一致时 `require_pinned_python` 抛错，
    消息同时包含实际版本、pin 版本和 `uv sync` / `uv run` 的修复方式。

    **2. 必要性（出错时的后果）**
    版本漂移正是 v1.0.1 现场问题的来源：CI 的 3.13.5（OpenSSL 3.0.16）与开发机的
    3.12.13（OpenSSL 3.5.6）行为不同，同一个 TLS 故障只在打包版上频繁出现。静默
    放行会让这类差异重新出现，而且没有任何构建日志线索。

    **3. 回归背景**
    回归用例：随解释器固定引入。

    **4. 与其他测试的关系**
    本用例只固定漂移分支；一致分支由 `test_repository_pin_matches_the_running_interpreter`
    覆盖。

    **5. 何时更新或删除**
    - 更新：若改为在 CI 侧校验，迁移断言。
    - 删除：仅当构建不再校验解释器。
    """

    _write_pin(tmp_path, "3.12.13\n")
    monkeypatch.setattr(build_support.platform, "python_version", lambda: "3.13.5")

    with pytest.raises(RuntimeError, match="3.13.5") as caught:
        build_support.require_pinned_python(tmp_path)
    assert "3.12.13" in str(caught.value)
    assert "uv sync" in str(caught.value)

    monkeypatch.setattr(build_support.platform, "python_version", lambda: "3.12.13")
    assert build_support.require_pinned_python(tmp_path) == "3.12.13"


def test_openssl_dlls_are_found_in_every_interpreter_layout(tmp_path) -> None:
    """OpenSSL DLL 的搜索必须覆盖 DLLs、解释器根目录与 conda 的 Library/bin。

    **1. 目的 / 保护的约定**
    保护 `python_openssl_dlls`：不同发行版把 `libssl-3-x64.dll`、`libssl-3.dll`
    放在不同目录，三条路径都要能找到。

    **2. 必要性（出错时的后果）**
    只查 `DLLs` 时，把 DLL 放在解释器根目录的发行版会被判成"找不到 OpenSSL"，
    打包直接失败；反之若只查 PATH，就会打包到别的 Python 发行版的 OpenSSL。

    **3. 回归背景**
    回归用例：旧 spec 只 glob `Path(sys.base_prefix)/"DLLs"`，找不到时静默保留
    PyInstaller 从 PATH 收集的同名库。

    **4. 与其他测试的关系**
    `test_dlls_directory_wins_over_the_interpreter_root` 覆盖优先级，
    `test_missing_interpreter_dll_fails_instead_of_keeping_path_copy` 覆盖缺失。

    **5. 何时更新或删除**
    - 更新：若 CPython 发行版布局再次变化，补充候选目录。
    - 删除：仅当打包不再自带 OpenSSL。
    """

    preferred = _touch(tmp_path / "DLLs" / "libssl-3-x64.dll")
    root_copy = _touch(tmp_path / "libcrypto-3-x64.dll")
    conda_copy = _touch(tmp_path / "Library" / "bin" / "libssl-1_1-x64.dll")

    found = build_support.python_openssl_dlls(tmp_path)

    assert found["libssl-3-x64.dll"] == preferred
    assert found["libcrypto-3-x64.dll"] == root_copy
    assert found["libssl-1_1-x64.dll"] == conda_copy


def test_dlls_directory_wins_over_the_interpreter_root(tmp_path) -> None:
    """同一文件名出现在多个目录时，必须优先使用解释器自带的 DLLs 目录。

    **1. 目的 / 保护的约定**
    保护优先级：先 `DLLs`、后解释器根目录、最后 `Library/bin`。

    **2. 必要性（出错时的后果）**
    一个开发机同时装了 conda 与 uv 解释器时，同名 DLL 可能来自另一套 OpenSSL；
    优先级颠倒会让打包结果随机器变化。

    **3. 回归背景**
    非回归用例：与搜索路径一起引入。

    **4. 与其他测试的关系**
    `test_openssl_dlls_are_found_in_every_interpreter_layout` 覆盖覆盖范围。

    **5. 何时更新或删除**
    - 更新：若候选目录顺序调整，同步修改断言。
    - 删除：仅当只剩一种发行版布局。
    """

    preferred = _touch(tmp_path / "DLLs" / "libssl-3-x64.dll")
    _touch(tmp_path / "libssl-3-x64.dll")

    assert (
        build_support.python_openssl_dlls(tmp_path)["libssl-3-x64.dll"]
        == preferred
    )


def test_bundled_openssl_dlls_are_replaced_from_the_interpreter(tmp_path) -> None:
    """PyInstaller 收集的 OpenSSL DLL 必须换成当前解释器自带的那份。

    **1. 目的 / 保护的约定**
    保护替换映射：`_ssl.pyd` 等非 OpenSSL 条目保持不变，`libssl`/`libcrypto`
    的 source 指向解释器目录。

    **2. 必要性（出错时的后果）**
    不替换时，EXE 里可能是 PATH 上另一套 OpenSSL；服务端/代理行为随机器变化，
    而源码运行使用的却是解释器自带的那份。

    **3. 回归背景**
    回归用例：旧 spec 的替换只按 `DLLs` 目录匹配，未命中时静默保留原 source。

    **4. 与其他测试的关系**
    `test_missing_interpreter_dll_fails_instead_of_keeping_path_copy` 覆盖未命中。

    **5. 何时更新或删除**
    - 更新：若改用审计钩子在运行时定位 OpenSSL，同步改写。
    - 删除：仅当不再由 spec 替换 DLL。
    """

    dlls = _dlls(tmp_path, "libssl-3-x64.dll", "libcrypto-3-x64.dll")
    replacements = build_support.python_openssl_replacements(
        ["_ssl.pyd", "libssl-3-x64.dll", "libcrypto-3-x64.dll"],
        dlls,
        platform_name="win32",
    )

    assert replacements == {
        "libssl-3-x64.dll": str(dlls["libssl-3-x64.dll"]),
        "libcrypto-3-x64.dll": str(dlls["libcrypto-3-x64.dll"]),
    }


def test_missing_interpreter_dll_fails_instead_of_keeping_path_copy(
    tmp_path,
) -> None:
    """解释器缺 DLL 时必须让构建失败，不能悄悄打包 PATH 上的同名库。

    **1. 目的 / 保护的约定**
    保护"未命中即失败"：PyInstaller 收集了 `libssl-3-x64.dll`，但解释器目录没有
    对应的文件时抛 RuntimeError，消息列出缺失名字与该解释器的搜索目录。

    **2. 必要性（出错时的后果）**
    这正是旧的静默路径：替换表为空时，TOC 保留 PyInstaller 从 PATH 找到的 source，
    构建成功但 EXE 与源码用的不是同一套 OpenSSL，现场只表现为偶发握手失败。

    **3. 回归背景**
    回归用例：随构建门禁引入。

    **4. 与其他测试的关系**
    `test_bundled_openssl_dlls_are_replaced_from_the_interpreter` 覆盖命中路径。

    **5. 何时更新或删除**
    - 更新：若改为打包后校验 EXE 内容，迁移断言。
    - 删除：仅当不再替换 DLL。
    """

    dlls = _dlls(tmp_path, "libcrypto-3-x64.dll")

    with pytest.raises(RuntimeError, match="libssl-3-x64.dll") as caught:
        build_support.python_openssl_replacements(
            ["libssl-3-x64.dll", "libcrypto-3-x64.dll"],
            dlls,
            platform_name="win32",
            base_prefix=tmp_path,
        )
    assert str(tmp_path / "DLLs") in str(caught.value)


def test_incomplete_openssl_pair_fails_the_build(tmp_path) -> None:
    """只收集到 libssl 或只收集到 libcrypto 时构建必须失败。

    **1. 目的 / 保护的约定**
    保护 OpenSSL 成对出现：任一成员缺失都拒绝构建。

    **2. 必要性（出错时的后果）**
    缺一半的 OpenSSL 无法完成任何 TLS 连接，打包产物一联网就失败。

    **3. 回归背景**
    非回归用例：与 DLL 门禁一起引入。

    **4. 与其他测试的关系**
    `test_build_without_openssl_fails` 覆盖两半都缺失。

    **5. 何时更新或删除**
    - 更新：若 OpenSSL 拆分成更多库，调整成员表。
    - 删除：仅当不再校验。
    """

    dlls = _dlls(tmp_path, "libssl-3-x64.dll")

    with pytest.raises(RuntimeError, match="incomplete"):
        build_support.python_openssl_replacements(
            ["libssl-3-x64.dll"], dlls, platform_name="win32"
        )


def test_mixed_openssl_directories_fail_the_build(tmp_path) -> None:
    """libssl 与 libcrypto 来自不同目录时必须失败，不能拼两套 OpenSSL。

    **1. 目的 / 保护的约定**
    保护同源约束：两个 DLL 必须来自同一个目录。

    **2. 必要性（出错时的后果）**
    混合两套 OpenSSL（例如 conda 的 libcrypto 配 uv 的 libssl）在加载或握手时
    崩溃，且症状与网络故障相似，极难定位。

    **3. 回归背景**
    非回归用例：与 DLL 门禁一起引入。

    **4. 与其他测试的关系**
    同一用例组覆盖搜索、替换与拒绝。

    **5. 何时更新或删除**
    - 更新：若改为按 OpenSSL 版本配对，改写断言。
    - 删除：仅当不再替换 DLL。
    """

    dlls = {
        "libssl-3-x64.dll": _touch(tmp_path / "DLLs" / "libssl-3-x64.dll"),
        "libcrypto-3-x64.dll": _touch(
            tmp_path / "Library" / "bin" / "libcrypto-3-x64.dll"
        ),
    }

    with pytest.raises(RuntimeError, match="different directories"):
        build_support.python_openssl_replacements(
            ["libssl-3-x64.dll", "libcrypto-3-x64.dll"],
            dlls,
            platform_name="win32",
        )


def test_build_without_openssl_fails(tmp_path) -> None:
    """PyInstaller 完全没有收集 OpenSSL 时构建必须失败。

    **1. 目的 / 保护的约定**
    保护 HTTPS 可用性：Windows 构建至少要有 `libssl` 与 `libcrypto`。

    **2. 必要性（出错时的后果）**
    没有 OpenSSL 的 EXE 无法访问 System One、OpenRouter 等所有 HTTPS 服务，
    但构建过程本身不会报错。

    **3. 回归背景**
    非回归用例：与 DLL 门禁一起引入。

    **4. 与其他测试的关系**
    `test_incomplete_openssl_pair_fails_the_build` 覆盖只缺一半。

    **5. 何时更新或删除**
    - 更新：若客户端改用其他 TLS 库，调整断言。
    - 删除：仅当不再校验 DLL。
    """

    with pytest.raises(RuntimeError, match="no OpenSSL"):
        build_support.python_openssl_replacements(
            ["_ssl.pyd"], {}, platform_name="win32"
        )


def test_non_windows_builds_skip_the_dll_pin() -> None:
    """非 Windows 构建不参与 DLL 替换，也不因此失败。

    **1. 目的 / 保护的约定**
    保护跨平台 spec：Linux/macOS 使用系统或 wheel 提供的 OpenSSL，不按 Windows
    目录布局判断。

    **2. 必要性（出错时的后果）**
    把 Windows 规则套到 macOS/Linux 会让本地与 CI 的跨平台构建全部失败。

    **3. 回归背景**
    非回归用例：spec 同时用于 macOS bundle。

    **4. 与其他测试的关系**
    其余 DLL 用例固定 `platform_name="win32"`。

    **5. 何时更新或删除**
    - 更新：若 macOS 也开始固定 OpenSSL 来源，补充用例。
    - 删除：仅当项目不再跨平台打包。
    """

    assert (
        build_support.python_openssl_replacements(
            ["libssl.so.3", "libcrypto.so.3"], {}, platform_name="linux"
        )
        == {}
    )


def test_spec_applies_both_build_guards() -> None:
    """spec 必须实际调用两个门禁，不能只把函数放在 scripts/ 里。

    **1. 目的 / 保护的约定**
    保护 spec 与 `scripts/build_support.py` 的接线：解释器校验与 DLL 替换都要被
    调用。

    **2. 必要性（出错时的后果）**
    门禁写了但没接上，构建仍然使用漂移的解释器与 PATH 的 OpenSSL，而且没有任何
    失败信号——这正是本次要消除的静默行为。

    **3. 回归背景**
    回归用例：随两个门禁引入。

    **4. 与其他测试的关系**
    其余用例覆盖门禁本身的逻辑；本用例只固定 spec 的调用点。

    **5. 何时更新或删除**
    - 更新：若 spec 改为导入其他辅助模块，同步修改断言。
    - 删除：仅在构建不再经过 spec 时。
    """

    spec = (REPO / "count_and_design.spec").read_text(encoding="utf-8")

    assert "require_pinned_python(_spec_dir)" in spec
    assert "python_openssl_dlls(Path(sys.base_prefix))" in spec
    assert "python_openssl_replacements(" in spec


def test_repository_pin_matches_the_running_interpreter() -> None:
    """跑测试的解释器必须就是仓库固定的那个版本。

    **1. 目的 / 保护的约定**
    保护开发/测试环境：`uv sync` 之后运行套件的解释器与 spec 校验的版本一致。

    **2. 必要性（出错时的后果）**
    用一个未固定的解释器跑测试，通过的用例并不能代表打包版行为；这正是
    "源码与打包不一致"的入口。

    **3. 回归背景**
    回归用例：随解释器固定引入。

    **4. 与其他测试的关系**
    `test_build_rejects_a_drifted_interpreter` 覆盖失败分支，本用例覆盖当前环境。

    **5. 何时更新或删除**
    - 更新：若测试环境允许矩阵版本，改为参数化。
    - 删除：仅当不再固定解释器。
    """

    assert build_support.require_pinned_python(REPO) == platform.python_version()
