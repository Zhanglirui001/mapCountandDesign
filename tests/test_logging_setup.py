"""Log files for the main process and the Agent3 worker process."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os

import pytest

from count_and_design.application.config import (
    pipeline_log_directory,
)
from count_and_design.application.logging_setup import (
    LOG_FILE_PREFIX,
    configure_file_logging,
    configure_worker_logging,
    worker_log_directory,
)

pytestmark = pytest.mark.unit


@pytest.fixture()
def clean_root_handlers():
    """Restore the root logger so one test cannot leave a handler behind."""

    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level
    yield root
    for handler in list(root.handlers):
        if handler not in before:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def _file_handlers(root) -> list[RotatingFileHandler]:
    return [
        handler
        for handler in root.handlers
        if isinstance(handler, RotatingFileHandler)
    ]


def test_file_logging_writes_to_the_given_directory(
    tmp_path, clean_root_handlers
) -> None:
    """日志文件要落在给定目录，重复调用复用同一个 handler。

    **1. 目的 / 保护的约定**
    保护 `configure_file_logging` 的落盘约定：在给定目录建一个以 pid 命名的
    `count-and-design-*.log`，写入的日志真的落进文件；重复调用返回同一路径，
    不重复挂 handler。

    **2. 必要性（出错时的后果）**
    Agent3 子进程没有继承 GUI 的 handler，打包版又没有控制台：不装 handler 时，
    识别器里的每次传输重试与失败（System One 的 SSL EOF、预算耗尽）全部丢失。
    重复挂 handler 则会让每条记录写两遍、并让滚动备份互相打断。

    **3. 回归背景**
    回归用例：随"Agent3 子进程日志落盘"引入。此前 main._configure_logging 只配置
    GUI 进程本身。

    **4. 与其他测试的关系**
    本文件其余用例覆盖可选性与目录归属；客户端重试本身由
    test_agent3_systemone_node_names 覆盖。

    **5. 何时更新或删除**
    - 更新：若日志改由队列/多进程 handler 统一收集，改写断言。
    - 删除：仅当进程不再独立写日志文件。
    """

    log_dir = tmp_path / "logs"
    before = _file_handlers(clean_root_handlers)

    path = configure_file_logging(log_dir, max_bytes=1024, backup_count=2)

    assert path.parent == log_dir
    assert path.name == f"{LOG_FILE_PREFIX}-{os.getpid()}.log"

    handlers = _file_handlers(clean_root_handlers)
    assert len(handlers) == len(before) + 1
    assert handlers[0].maxBytes == 1024
    assert handlers[0].backupCount == 2

    logging.getLogger("count_and_design.application.ai.systemone").info(
        "systemone: attempt 1/3 failed; retrying"
    )
    handlers[0].flush()
    assert "retrying" in path.read_text(encoding="utf-8")

    # A second call (startup is retried after a restart) reuses it.
    assert configure_file_logging(log_dir, max_bytes=1024, backup_count=2) == path
    assert _file_handlers(clean_root_handlers) == handlers


def test_worker_logging_is_optional_and_never_breaks_the_job(
    tmp_path, clean_root_handlers
) -> None:
    """没有目录或目录不可写时不要报错，也不要猜一个位置。

    **1. 目的 / 保护的约定**
    保护"诊断是尽力而为"：目录缺失（脚本、测试、独立调用）返回 None；目录不可写
    同样返回 None，不抛异常，也不在别处建文件。

    **2. 必要性（出错时的后果）**
    子进程在识别开始前调用该函数；若它因权限或路径缺失抛错，整页识别会直接失败，
    用户看到的是与网络无关的崩溃。反过来，若它偷偷把日志写到临时目录，现场又找不到。

    **3. 回归背景**
    非回归用例：与目录写入用例同时引入。

    **4. 与其他测试的关系**
    `test_file_logging_writes_to_the_given_directory` 覆盖正常路径。

    **5. 何时更新或删除**
    - 更新：若缺失目录时改为回落到固定位置，改写断言。
    - 删除：仅当该函数不再由子进程调用。
    """

    before = list(clean_root_handlers.handlers)

    assert configure_worker_logging(None) is None
    assert configure_worker_logging("  ") is None

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    assert configure_worker_logging(blocker / "logs") is None

    assert clean_root_handlers.handlers == before


def test_worker_log_directory_follows_the_gui_log_file(
    monkeypatch, tmp_path, clean_root_handlers
) -> None:
    """子进程日志目录取 GUI 日志文件所在目录，找不到时退回流水线目录。

    **1. 目的 / 保护的约定**
    保护两段进程之间的约定：runner 把 GUI 正在写的日志目录显式传给子进程，
    两个文件落在一起；GUI 尚未配置文件日志时退回 `COUNT_DESIGN_PIPELINE_LOG_DIR`
    解析出的目录，而不是随便猜一个位置。

    **2. 必要性（出错时的后果）**
    变量或目录不匹配时子进程会静默地写进另一个目录，表面上"已经加好日志了"，
    现场依然找不到证据；这类失效没有任何报错，只能等下次故障才发现。

    **3. 回归背景**
    非回归用例：与子进程日志同时引入。

    **4. 与其他测试的关系**
    前两个用例直接调用日志函数；本用例只固定目录来源。

    **5. 何时更新或删除**
    - 更新：若改用固定日志目录或集中式日志，同步改写。
    - 删除：仅当子进程不再依赖 GUI 日志目录。
    """

    handler = RotatingFileHandler(
        tmp_path / f"{LOG_FILE_PREFIX}-424242.log", encoding="utf-8"
    )
    clean_root_handlers.addHandler(handler)

    assert worker_log_directory() == tmp_path

    clean_root_handlers.removeHandler(handler)
    handler.close()

    assert worker_log_directory() == pipeline_log_directory(None)
