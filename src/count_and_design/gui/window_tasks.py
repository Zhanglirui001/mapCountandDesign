"""Run I/O outside Qt and apply owner-thread callbacks through queued signals."""

from concurrent.futures import Future
from typing import Callable, TypeVar

from PySide6.QtCore import QEventLoop, QObject, QThread, Qt, Signal, Slot

T = TypeVar("T")


class OwnerThread(QObject):
    """Run short commits on Qt even when the caller is a bridge worker."""

    requested = Signal(object, object)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.requested.connect(self._invoke, Qt.ConnectionType.QueuedConnection)

    def call(self, action: Callable[[], T]) -> T:
        if QThread.currentThread() == self.thread():
            return action()
        future: Future[T] = Future()
        self.requested.emit(action, future)
        return future.result()

    @Slot(object, object)
    def _invoke(self, action: Callable[[], T], future: Future[T]) -> None:
        try:
            future.set_result(action())
        except BaseException as exc:
            future.set_exception(exc)


class _FileWorker(QThread):
    """A worker with a Qt-owned lifetime and a typed result."""

    def __init__(self, action: Callable[[], T]) -> None:
        super().__init__()
        self._action = action
        self.result: Future[T] = Future()

    def run(self) -> None:
        try:
            self.result.set_result(self._action())
        except BaseException as exc:
            self.result.set_exception(exc)


class WindowTasks(QObject):
    """Complete a user action while still dispatching paint and input events."""

    idle = Signal()

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.running = False

    def run(self, action: Callable[[], T]) -> T:
        if self.running:
            raise RuntimeError("Another project operation is running")
        self.running = True
        loop = QEventLoop()
        worker = _FileWorker(action)
        worker.finished.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
        try:
            worker.start()
            loop.exec()
            return worker.result.result()
        finally:
            worker.wait()
            worker.finished.disconnect(loop.quit)
            self.running = False
            self.idle.emit()
