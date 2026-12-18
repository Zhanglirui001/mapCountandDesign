"""Application entry point."""

from count_and_design.application.config import (
    ExecutionConfig,
    PathConfig,
    env_load_report,
    ensure_codex_review_skill,
    load_configuration,
)


from collections.abc import Callable
import logging
from pathlib import Path
import sys
import traceback

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from . import __version__
from .application.logging_setup import configure_file_logging
from .i18n import tr
from .gui import MainWindow

logger = logging.getLogger(__name__)


def main() -> int:
    """Run the application."""
    load_configuration()
    app = QApplication(sys.argv)
    app.setApplicationName(f"{tr('app.title', 'Count and Design')} v{__version__}")
    app.setOrganizationName("CountAndDesign")
    _configure_logging()
    ensure_codex_review_skill()

    # Install a global exception hook so that unhandled exceptions
    # are shown in the GUI rather than lost to the console.
    _install_excepthook()

    discovery = None
    if "--codex-bridge" in sys.argv:
        index = sys.argv.index("--codex-bridge")
        if index + 1 >= len(sys.argv):
            raise ValueError("--codex-bridge requires a discovery JSON path")
        discovery = Path(sys.argv[index + 1]).resolve()
    else:
        from .integration.runtime import bridge_file, new_bridge_file
        discovery = bridge_file() if PathConfig.from_env().count_design_bridge_file else new_bridge_file()

    # Only an explicitly shared bridge is single-instance; each ordinary launch
    # gets an independent bridge, project store and Qt process.
    instance_lock = None
    if discovery is not None:
        discovery.parent.mkdir(parents=True, exist_ok=True)
        instance_lock = QLockFile(str(discovery.with_suffix(".lock")))
        instance_lock.setStaleLockTime(0)
        if not instance_lock.tryLock(0):
            from .integration.mcp_server import BridgeClient
            try:
                BridgeClient(discovery).call("start_session")
            except Exception:
                logger.info("Another application instance is starting")
            return 0

    # Runtime artefacts (bridge discovery, window state) belong next to the
    # discovery file that started this process; without one they use the
    # default bridge directory, so every window has its own runtime home.
    window = MainWindow(runtime_dir=_runtime_dir(discovery))
    window.show()
    _report_env_source(window)
    if discovery is not None:
        from .integration.bridge import BridgeServer

        # The bridge transports requests to the workspace gateway; start_session
        # only raises this window, which must happen on Qt's thread.
        window._codex_bridge = BridgeServer(
            window.gateway,
            window.workspace.workspace_id,
            discovery,
            focus=_focus_main_window(window),
        )
        app.aboutToQuit.connect(window._codex_bridge.close)

    # ── Automatic update check (runs after the event loop starts) ─────
    QTimer.singleShot(1500, window.check_for_updates_silent)

    try:
        return app.exec()
    finally:
        if instance_lock is not None:
            instance_lock.unlock()


def _runtime_dir(discovery: Path | None) -> Path:
    """Directory that holds this process's runtime artefacts.

    A window started from a discovery file keeps its runtime state next to that
    file.  An ordinary launch uses the default bridge directory so an MCP start
    and the window it launches agree on where runtime state lives.
    """

    if discovery is not None:
        return discovery.parent
    from .integration.runtime import bridge_file

    return bridge_file().parent


class _WindowFocus(QObject):
    """Raise a window from any thread.

    The bridge invokes focus from an HTTP worker thread.  Emitting a queued
    signal is the supported way to reach QWidget from there: the slot runs on
    the window's own thread.
    """

    requested = Signal()

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self._window = window
        self.requested.connect(self._focus, Qt.ConnectionType.QueuedConnection)

    def __call__(self) -> None:
        self.requested.emit()

    def _focus(self) -> None:
        self._window.showNormal()
        self._window.raise_()
        self._window.activateWindow()


def _focus_main_window(window: MainWindow) -> Callable[[], None]:
    """Return the bridge focus callback for one window."""

    return _WindowFocus(window)


def _report_env_source(window: MainWindow) -> None:
    """Warn when application settings had to fall back to the environment.

    ``.env`` values take precedence now, so a setting present only in the
    process environment means the project file is missing it.  The status bar
    gives the user an immediate, non-blocking hint while the log keeps the
    full list for troubleshooting.
    """

    report = env_load_report()
    if report is None:
        return

    if report.fallback_keys:
        names = ", ".join(report.fallback_keys[:4])
        if len(report.fallback_keys) > 4:
            names = f"{names} (+{len(report.fallback_keys) - 4})"
        paths = ", ".join(str(path) for path in report.paths) or "<none>"
        logger.warning(
            "Environment: %d setting(s) came from the process environment "
            "because the .env files did not define them (loaded: %s): %s",
            len(report.fallback_keys),
            paths,
            ", ".join(report.fallback_keys),
        )
        window.show_status_notice(
            tr(
                "config.env.fallback",
                "Settings missing from .env; using system environment "
                "variables: {keys}",
            ).format(keys=names),
            15000,
        )
        return

    if report.paths:
        logger.info(
            "Environment: loaded %d setting(s) from %s; .env takes precedence "
            "over the process environment",
            report.key_count,
            ", ".join(str(path) for path in report.paths),
        )
        return

    logger.warning(
        "Environment: no .env file found; configuration comes from the "
        "process environment",
    )
    window.show_status_notice(
        tr(
            "config.env.missing",
            "No .env file found; using system environment variables.",
        ),
        15000,
    )


def _configure_logging() -> None:
    """Persist operational and Agent1 performance logs for packaged builds."""

    _execution_config = ExecutionConfig.from_env()
    location = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppLocalDataLocation
    )
    log_dir = Path(location or Path.cwd()) / "logs"
    configure_file_logging(
        log_dir,
        max_bytes=_execution_config.log_max_bytes,
        backup_count=_execution_config.log_backup_count,
    )


def _install_excepthook() -> None:
    """Replace sys.excepthook with one that shows ErrorDialog.

    Unhandled exceptions will appear in a modal dialog with the
    full traceback visible and a "Copy" button.
    """
    original_hook = sys.excepthook

    def gui_excepthook(exc_type, exc_value, exc_tb):
        # Format the traceback
        detail = "".join(
            traceback.format_exception(exc_type, exc_value, exc_tb)
        )
        # Avoid creating a dialog if there is no QApplication yet
        app = QApplication.instance()
        if app is None:
            original_hook(exc_type, exc_value, exc_tb)
            return
        # Import here to avoid circular imports at startup
        from .gui.views.error_dialog import ErrorDialog
        dlg = ErrorDialog(
            message=tr("error.unhandled", "An unexpected error occurred."),
            detail=detail,
        )
        dlg.exec()
        # Also call the original hook so errors still appear in console
        original_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = gui_excepthook


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
