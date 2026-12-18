"""Loopback server in front of one WorkspaceGateway.

The security, endpoint and lifecycle semantics established by the
pre-migration bridge are preserved because existing clients depend on them:

* bind 127.0.0.1:0 with a threading HTTP server, one handler thread per request;
* only POST /tools, and reject any request that carries an Origin header so a
  browser page cannot reach the bridge; require the bound loopback Host;
* enforce Content-Length against ExecutionConfig.bridge_max_request_bytes and
  the caller's X-Step-Timeout-Seconds budget;
* write the discovery file atomically and remove it on close only while it
  still describes this window.

There is no Qt and no business dispatch here.  Requests are parsed into a
workspace envelope and executed by the gateway; start_session is the single
transport operation (focus the window, then read GetStatus).  The focus
callback runs on an HTTP worker thread, so the composition root is responsible
for marshalling it onto Qt's main thread.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import isfinite
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Any

from ...application.config import ExecutionConfig
from ...application.workspace.contracts import CommandContext, GetStatus, Principal, Result
from ...application.workspace.errors import WorkspaceErrorInfo
from ...application.workspace.store import write_json
from ..runtime import window_id as discovery_window_id
from .protocol import (
    CLI_ATTACH,
    CLI_CAPABILITY,
    START_SESSION,
    TOOLS_PATH,
    TRANSPORT_CAPABILITY,
    BridgeRequest,
    ProtocolError,
    cli_error,
    cli_response,
    discovery_payload,
    error_payload,
    parse_request,
    success_payload,
)

logger = logging.getLogger(__name__)

_TIMEOUT_MESSAGE = "Workspace request timed out; query state before retrying writes"


class BridgeServer:
    """One workspace, one local loopback endpoint."""

    def __init__(
        self,
        gateway: Any,
        workspace_id: str,
        discovery_file: str | Path,
        focus: Callable[[], Any] | None = None,
        window_id: str | None = None,
    ) -> None:
        self.gateway = gateway
        self.workspace_id = str(workspace_id)
        self.discovery_file = Path(discovery_file).resolve()
        self.focus = focus
        self.window_id = str(window_id) if window_id else discovery_window_id(self.discovery_file)
        self._execution = ExecutionConfig.from_env()
        self._closed = Event()
        self._command_ops: frozenset[str] = frozenset()
        self._capabilities: frozenset[str] = frozenset()
        self._cli_ops: frozenset[str] = frozenset()
        self._bind_registry()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_type())
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}{TOOLS_PATH}"
        self._thread = Thread(
            target=self.server.serve_forever, name="workspace-bridge", daemon=True
        )
        self._thread.start()
        try:
            write_json(self.discovery_file, self.discovery_payload())
        except Exception:
            self._stop_http()
            raise

    # -- public surface ---------------------------------------------------

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Capabilities advertised in the discovery file."""

        return tuple(sorted(self._capabilities | {TRANSPORT_CAPABILITY, CLI_CAPABILITY}))

    def discovery_payload(self) -> dict[str, Any]:
        return discovery_payload(
            workspace_id=self.workspace_id,
            window_id=self.window_id,
            pid=os.getpid(),
            url=self.url,
            capabilities=self.capabilities,
        )

    def handle(self, payload: Any, *, budget: float, source: str = "MCP") -> dict[str, Any]:
        """Execute one request body and return the wire response payload."""

        request = parse_request(
            payload, is_command=self._is_command, workspace_id=self.workspace_id
        )
        cli = source == "CLI" and isinstance(payload, dict) and payload.get("response_version") == 1
        if cli and request.op not in self._cli_ops | {CLI_ATTACH, START_SESSION}:
            raise ProtocolError("Unknown CLI operation", code="not_found")
        ctx = CommandContext(
            principal=Principal(kind="agent", id=source),
            deadline_s=budget,
            correlation_id=request.request_id,
        )
        try:
            result = self._execute(request, ctx, budget)
        except ProtocolError:
            raise
        except TimeoutError as exc:
            raise ProtocolError(_TIMEOUT_MESSAGE, code="timeout") from exc
        except Exception as exc:  # noqa: BLE001 - transport-level failure
            logger.exception("workspace.bridge request failed")
            raise ProtocolError(
                str(exc) or type(exc).__name__, code="internal_error"
            ) from exc
        if cli:
            return cli_response(result, request.op, workspace_id=self.workspace_id,
                                window_id=self.window_id, full=payload.get("detail") == "full")
        if not result.ok:
            return error_payload(
                result.error
                or WorkspaceErrorInfo(
                    code="internal_error", message="The workspace operation failed"
                )
            )
        return success_payload(result, window_id=self.window_id)

    def close(self) -> None:
        """Stop the server and remove this instance's discovery file."""

        if self._closed.is_set():
            return
        self._closed.set()
        self._stop_http()
        self._remove_discovery()

    # -- internals --------------------------------------------------------

    def _bind_registry(self) -> None:
        """Read operation kinds and capabilities from the gateway registry.

        Operation kinds control request IDs and capability names are advertised
        in discovery. A gateway test double may omit the registry.
        """

        command_ops: set[str] = set()
        capabilities: set[str] = set()
        try:
            registry = getattr(self.gateway, "registry", None) or {}
            self._cli_ops = frozenset(name for name, spec in registry.items() if getattr(spec, "cli", False))
            for name, spec in registry.items():
                if getattr(spec, "kind", "") == "command":
                    command_ops.add(str(name))
                capability = getattr(spec, "capability", "")
                if capability:
                    capabilities.add(str(capability))
        except (AttributeError, TypeError):
            logger.debug("workspace.bridge gateway has no usable registry")
            command_ops = set()
            capabilities = set()
        self._command_ops = frozenset(command_ops)
        self._capabilities = frozenset(capabilities)

    def _is_command(self, op: str) -> bool:
        return op in self._command_ops

    def _execute(self, request: BridgeRequest, ctx: CommandContext, budget: float) -> Result:
        if request.op == CLI_ATTACH and not request.legacy and ctx.principal.id == "CLI":
            self.gateway.workspace.notify_external_change("CLI", CLI_ATTACH)
            return Result.success({"workspace_id": self.workspace_id, "window_id": self.window_id})
        if request.is_start_session:
            return self._start_session(ctx)
        return self._call(
            lambda: self.gateway.execute_envelope(request.envelope, ctx), budget
        )

    def _start_session(self, ctx: CommandContext) -> Result:
        """Transport operation: surface the window, then report its status."""

        if self.focus is not None:
            try:
                self.focus()
            except Exception:  # noqa: BLE001 - focus must not break reconnects
                logger.exception("workspace.bridge focus callback failed")
        return self.gateway.query(GetStatus(), ctx)

    def _call(self, operation: Callable[[], Result], budget: float) -> Result:
        """Run one gateway call with the caller's budget instead of a socket cap.

        The gateway call may outlive the HTTP response by a few moments; that
        is the pre-migration behaviour, and request_id idempotency makes the
        client's retry safe.
        """

        future: Future = Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(operation())
            except BaseException as exc:  # forwarded to the request thread
                future.set_exception(exc)

        Thread(target=run, name="workspace-bridge-call", daemon=True).start()
        return future.result(timeout=max(0.0, budget))

    def _stop_http(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join()

    def _remove_discovery(self) -> None:
        if not self.discovery_file.exists():
            return
        try:
            data = json.loads(self.discovery_file.read_text(encoding="utf-8"))
            if data.get("workspace_id") == self.workspace_id:
                self.discovery_file.unlink()
        except (OSError, ValueError):
            pass

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                execution = bridge._execution
                payload = None
                source = "CLI" if self.headers.get("X-Count-Design-Client") == "CLI" else "MCP"
                # Accept requests to the bound loopback address from local tools.
                if (
                    self.path != TOOLS_PATH
                    or self.headers.get("Origin") is not None
                    or self.headers.get("Host") != f"127.0.0.1:{bridge.server.server_port}"
                    or self.headers.get_content_type() != "application/json"
                ):
                    self.send_error(403)
                    return
                try:
                    # The caller owns this operation's budget.
                    # No independent server/socket cap may shorten it.
                    budget = float(
                        self.headers.get(
                            "X-Step-Timeout-Seconds",
                            execution.bridge_call_timeout_seconds,
                        )
                    )
                    if not isfinite(budget) or budget <= 0:
                        raise ValueError("Invalid bridge step timeout")
                    deadline = monotonic() + budget
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= execution.bridge_max_request_bytes:
                        raise ValueError("Invalid request length")
                    self.connection.settimeout(budget)
                    payload = json.loads(self.rfile.read(length))
                    response = bridge.handle(
                        payload, budget=max(0.0, deadline - monotonic()),
                        source=source,
                    )
                except ProtocolError as exc:
                    response = exc.to_payload()
                except ValueError as exc:
                    response = {"error": str(exc), "code": "invalid_request", "details": {}}
                except Exception as exc:  # noqa: BLE001 - never leak a traceback
                    logger.exception("workspace.bridge transport failed")
                    response = {
                        "error": str(exc) or type(exc).__name__,
                        "code": "internal_error",
                        "details": {},
                    }
                cli = source == "CLI" and isinstance(payload, dict) and payload.get("response_version") == 1
                if cli and "ok" not in response and "error" in response:
                    code = response["code"]
                    response = cli_error(code, response["error"], response["details"], retryable=code == "timeout")
                try:
                    body = json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except (TypeError, ValueError):
                    logger.exception("Unable to serialize workspace bridge response")
                    error = {
                        "error": "Workspace response serialization failed; query state before retrying writes",
                        "code": "internal_error",
                        "details": {},
                    }
                    body = json.dumps(cli_error(error["code"], error["error"]) if cli else error).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        return Handler


__all__ = ["BridgeServer"]
