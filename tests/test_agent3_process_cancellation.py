from __future__ import annotations

import threading
import time
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import pytest

from count_and_design.application.recognition_queue import RecognitionTicket

import pytest

from count_and_design.application.ai_statistics import (
    Agent3Cancelled,
    Agent3ProgressUpdate,
    ElementRecognitionRequest,
)
from count_and_design.application.ai_statistics.element_recognition.process_runner import (
    Agent3ProcessRunner,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import Agent3Error


pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _blocking_agent3_child(_request, _pdf_path, _cached_images, connection) -> None:
    connection.send(
        ("step", Agent3ProgressUpdate("tracker_detection", "running", 1))
    )
    time.sleep(30)


def _failing_agent3_child(_request, _pdf_path, _cached_images, connection) -> None:
    connection.send(("error", "ValueError", "bad detector output", "Traceback: failing_detector.py:42"))
    connection.close()


def test_agent3_process_error_preserves_type_and_traceback():
    runner = Agent3ProcessRunner(process_target=_failing_agent3_child)
    runner.reset()
    with pytest.raises(Agent3Error, match="ValueError: bad detector output") as caught:
        runner.run(ElementRecognitionRequest(pages=(), tracker_definitions=()), "unused.pdf", {})
    assert "failing_detector.py:42" in str(caught.value)


def test_agent3_process_cancel_terminates_without_waiting_for_model_result() -> None:
    """生产环境的 Agent3 识别一旦被取消，必须立刻结束，绝不等待模型或网络返回结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/process_runner.py``
    中 ``Agent3ProcessRunner`` 的取消约定：生产模式下的整条 Agent3 识别跑在一个独立子进程里，
    调用方请求取消时，运行方必须在很短时间内终止该子进程，并向上抛出统一对外导出的取消异常
    ``Agent3Cancelled``。用例让子进程发出一条进度消息后长时间阻塞，模拟 ONNX 推理或外部请求
    卡住，然后从另一个线程请求取消，断言运行调用很快结束且以取消异常收场——即取消不依赖
    子进程自己返回结果。

    **2. 必要性（出错时的后果）**
    依赖方是界面层：``src/count_and_design/gui/viewmodels/ai_statistics.py`` 在用户点击取消时
    调用 ``cancel_element_execution()``，并据此把界面切回可操作状态。图纸识别会进行数分钟的
    模型推理与外部服务调用，这些调用一旦发出就无法在进程内安全打断。若取消只能在阻塞调用
    返回后生效，用户点了取消仍要等很久，界面看似卡死，只能强退程序并丢掉已完成的分类与复核
    工作；若取消时不抛异常，后台线程会继续运行，用户重新发起识别就会与上一轮抢占模型与
    网络资源。

    **3. 回归背景**
    锁定 ``3694be8 fix: 取消键立刻中断``（2026-09-08）修复的缺陷：此前生产 Agent3 与界面同
    进程运行，取消只能靠识别流程内部的协作式检查点，正在执行的模型推理与外部请求无法打断，
    取消键按下后长时间没有反应。该提交把整条流程移入可强制终止的独立子进程，并随实现一起
    引入本用例。用例当前只带模块级 ``integration`` 标记，没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py::test_agent3_cancels_at_cooperative_checkpoint`` 覆盖识别
    流程内部的协作式取消检查点；``tests/test_ai_statistics_agent3_speed.py::test_agent3_cancel_waits_for_started_provider_tasks``
    覆盖取消时先等已发出的上游请求收尾再抛出；``tests/test_agent3_workflow_ui.py`` 用替身
    识别器验证工作流层面的取消分支。这些都在同一进程内，由被测代码主动检查取消标志才生效。
    本用例是唯一覆盖"子进程被强制终止、取消不必等待模型结果"这一进程级通道的用例。

    **5. 何时更新或删除**
    - 更新：取消机制改变时（例如改用可中断的推理、引入任务组或超时上限），把观测方式改为
      对应的终止或超时信号，但必须保留"取消后短时间内结束并抛出统一取消异常"的断言强度；
      若取消延迟预算调整，同步修改时限。
    - 删除：仅当生产 Agent3 不再以独立进程运行、也不再提供强制终止能力时。删除前应把"用户
      取消必须立刻结束识别且不留后台工作"这条约定迁移到承接它的新实现用例，或确认产品接受
      取消需要等待。
    """

    runner = Agent3ProcessRunner(process_target=_blocking_agent3_child)
    runner.reset()
    started = threading.Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            runner.run(
                ElementRecognitionRequest(pages=(), tracker_definitions=()),
                "unused.pdf",
                {},
                on_step=lambda _update: started.set(),
            )
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(10), errors

    cancelled_at = time.monotonic()
    runner.cancel()
    worker.join(2)

    assert not worker.is_alive()
    # Guard is "cancel does not wait for the 30 s model", not a latency budget.
    # Keeping the bound generous stops a loaded machine from failing this.
    assert time.monotonic() - cancelled_at < 10
    assert errors and isinstance(errors[0], Agent3Cancelled)


def _heartbeat_child(_request, pdf_path, _images, connection):
    directory = Path(pdf_path)
    (directory / "worker.json").write_text(json.dumps({"pid": os.getpid()}))
    connection.send(("step", Agent3ProgressUpdate("tracker_detection", "running", 1)))
    for tick in range(600):
        (directory / "heartbeat").write_text(str(tick))
        time.sleep(.1)


def _recognition_owner(directory, connection):
    ticket = RecognitionTicket(Path(directory) / "queue")
    assert ticket.poll()[0]
    Agent3ProcessRunner(process_target=_heartbeat_child).run(
        ElementRecognitionRequest(pages=(), tracker_definitions=()), directory, {},
        admission=ticket.worker_admission,
        on_step=lambda update: connection.send("ready"))


def _pid_running(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        synchronize = 0x0010_0000
        query_limited = 0x1000
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(synchronize | query_limited, False, pid)
        if not handle:
            return False
        still_active = 259
        try:
            code = wintypes.DWORD()
            if kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return int(code.value) == still_active
            return False
        finally:
            kernel.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().split(")", 1)[1].split()[0] == "Z":
            return False
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_owner_crash_stops_model_and_never_admits_overlapping_worker(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    read, write = ctx.Pipe(duplex=False)
    owner = ctx.Process(target=_recognition_owner, args=(str(tmp_path), write))
    follower = None
    pid = None
    try:
        owner.start()
        write.close()
        assert read.poll(15), "Agent3 worker did not start"
        assert read.recv() == "ready"
        pid = json.loads((tmp_path / "worker.json").read_text())["pid"]
        follower = RecognitionTicket(tmp_path / "queue")
        assert follower.poll() == (False, 1)
        owner.terminate()
        owner.join(5)
        assert not owner.is_alive()
        deadline = time.monotonic() + 15
        while True:
            admitted, _ = follower.poll()
            if admitted:
                reap_deadline = time.monotonic() + 10
                while _pid_running(pid) and time.monotonic() < reap_deadline:
                    time.sleep(0.05)
                assert not _pid_running(pid), (
                    "Queue admitted work while orphaned model was alive"
                )
                break
            assert time.monotonic() < deadline, "Orphaned worker retained admission indefinitely"
            time.sleep(.02)
    finally:
        if owner.is_alive():
            owner.terminate()
            owner.join(5)
        if pid is not None and _pid_running(pid):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                import signal
                os.kill(pid, signal.SIGKILL)
        if follower is not None:
            follower.close()
        read.close()
        owner.close()


def test_revoked_ticket_prevents_late_spawn_from_starting_model(tmp_path):
    ticket = RecognitionTicket(tmp_path / "queue")
    admission = ticket.worker_admission
    ticket.close()
    follower = RecognitionTicket(tmp_path / "queue")
    try:
        assert follower.poll()[0]
        runner = Agent3ProcessRunner(process_target=_heartbeat_child)
        with pytest.raises(Agent3Error, match="admission was revoked"):
            runner.run(ElementRecognitionRequest(pages=(), tracker_definitions=()),
                       str(tmp_path), {}, admission=admission)
        assert not (tmp_path / "worker.json").exists()
    finally:
        follower.close()


def test_worker_lease_survives_release_of_gui_ticket(tmp_path):
    owner = RecognitionTicket(tmp_path / "queue")
    runner = Agent3ProcessRunner(process_target=_heartbeat_child)
    started = threading.Event()
    errors = []
    follower = None
    def execute():
        try:
            runner.run(ElementRecognitionRequest(pages=(), tracker_definitions=()),
                       str(tmp_path), {}, admission=owner.worker_admission,
                       on_step=lambda update: started.set())
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=execute)
    try:
        thread.start()
        assert started.wait(15), errors
        owner.close()
        follower = RecognitionTicket(tmp_path / "queue")
        assert follower.poll() == (False, 1)
        runner.cancel()
        thread.join(3)
        assert not thread.is_alive()
        assert errors and isinstance(errors[0], Agent3Cancelled)
        assert follower.poll() == (True, 0)
    finally:
        runner.cancel()
        thread.join(5)
        owner.close()
        if follower is not None:
            follower.close()


def _log_probe_child(_request, _pdf_path, _cached_images, connection) -> None:
    """Child that reports the file handlers it inherited from the worker setup."""

    import logging
    from logging.handlers import RotatingFileHandler

    files = [
        handler.baseFilename
        for handler in logging.getLogger().handlers
        if isinstance(handler, RotatingFileHandler)
    ]
    connection.send(("error", "LogProbe", "|".join(files), ""))
    connection.close()


def test_agent3_worker_logs_next_to_the_gui_log_file(tmp_path, monkeypatch) -> None:
    """生产子进程必须把日志写进 GUI 日志目录，而不是静默丢弃。

    **1. 目的 / 保护的约定**
    保护 runner 与子进程之间的日志约定：生产入口启动时，runner 把 GUI 日志文件所在
    目录作为参数传给子进程，子进程在该目录建自己的 count-and-design-<pid>.log。

    **2. 必要性（出错时的后果）**
    Agent3 是 spawn 出来的进程，不继承 GUI 的 handler，打包版又没有控制台。参数没接
    上的话，识别器里的传输重试与失败记录全部消失——现场只剩界面上一行错误，无法判断
    重试是否发生，这正是 v1.0.1 排障时最缺的证据。

    **3. 回归背景**
    回归用例：随"Agent3 子进程日志落盘"引入。

    **4. 与其他测试的关系**
    tests/test_logging_setup.py 覆盖日志函数本身；本用例覆盖 runner 向子进程传参这段
    唯一无法在单进程内观察到的接线。

    **5. 何时更新或删除**
    - 更新：若改为通过环境变量或日志队列下发目录，同步改写断言。
    - 删除：仅当子进程不再独立写日志文件。
    """

    import logging
    from logging.handlers import RotatingFileHandler

    from count_and_design.application.ai_statistics.element_recognition import (
        process_runner,
    )

    gui_file = tmp_path / "gui-logs" / "count-and-design-1000.log"
    gui_file.parent.mkdir()
    handler = RotatingFileHandler(gui_file, encoding="utf-8")
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        # The runner treats this module-level name as the production entry,
        # so the log directory is passed exactly as it is in production.
        monkeypatch.setattr(process_runner, "_agent3_process_main", _log_probe_child)
        runner = Agent3ProcessRunner()
        runner.reset()
        with pytest.raises(Agent3Error, match="LogProbe") as caught:
            runner.run(
                ElementRecognitionRequest(pages=(), tracker_definitions=()),
                "unused.pdf",
                {},
            )
    finally:
        root.removeHandler(handler)
        handler.close()

    probed = str(caught.value)
    assert str(gui_file.parent) in probed
    worker_logs = list(gui_file.parent.glob("count-and-design-*.log"))
    assert gui_file in worker_logs
    assert len(worker_logs) == 2
