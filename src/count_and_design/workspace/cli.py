"""Non-interactive local CLI for Count and Design workspaces."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import file_digest
import json
import logging
import os
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4

import requests
from pydantic import ValidationError

from ..application.config import ConfigError, ExecutionConfig, PathConfig, load_configuration
from ..application.workspace.contracts import WaitForJob
from ..integration.bridge.protocol import API_VERSION, CLI_ATTACH, CLI_CAPABILITY, cli_error
from ..integration.mcp_server import BridgeClient
from ..integration.runtime import bridge_candidates
from .cli_schema import (
    EXIT_CODES, REVIEW_WRITES, argument_errors, job_start_mode, operation_metadata, operation_schema,
    registry, response_schema, validate_arguments,
)

logger = logging.getLogger(__name__)


class CliError(Exception):
    def __init__(self, code, message, category="arguments", *, details=None, retryable=False):
        super().__init__(message)
        self.payload = cli_error(code, message, details, retryable=retryable)
        self.exit_code = EXIT_CODES[category]


class HelpRequested(Exception):
    pass


class Parser(ArgumentParser):
    def error(self, message):
        raise CliError("invalid_arguments", message)

    def print_help(self, file=None):
        raise HelpRequested(self.format_help())


def _parser():
    parser = Parser(prog="cand", description="Count and Design workspace CLI")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--window")
    targets.add_argument("--workspace")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("focus")
    sessions = actions.add_parser("session").add_subparsers(dest="session_action", required=True)
    sessions.add_parser("list")
    sessions.add_parser("start")
    sessions.add_parser("attach").add_argument("--window", dest="attach_window", required=True)
    actions.add_parser("ops").add_argument("--group", choices=sorted({spec.capability.split(".")[1] for spec in registry().values()}))
    actions.add_parser("schema").add_argument("operation", nargs="?")
    call = actions.add_parser("call")
    call.add_argument("operation")
    call.add_argument("arguments", nargs="?")
    source = call.add_mutually_exclusive_group()
    source.add_argument("--json", dest="inline")
    source.add_argument("--input")
    call.add_argument("--detail", choices=("compact", "full"))
    call.add_argument("--out")
    call.add_argument("--overwrite", action="store_true")
    return parser


def _ok(value):
    return {"api_version": API_VERSION, "ok": True, "result": value}


def _spec(operation):
    if operation not in registry():
        raise CliError("unknown_operation", f"Unknown CLI operation: {operation}", details={"next_action": "ops"})
    return registry()[operation]


def _arguments(options):
    if options.arguments is not None and (options.inline is not None or options.input is not None):
        raise CliError("invalid_arguments", "Choose one argument source")
    if options.overwrite and not options.out:
        raise CliError("invalid_arguments", "--overwrite requires --out")
    if options.out and options.operation not in {"get_artifact", "get_job_status", "wait_for_job"}:
        raise CliError("invalid_arguments", "--out requires a file-backed operation")
    try:
        raw = options.arguments if options.arguments is not None else options.inline
        if options.input is not None:
            if options.input == "-":
                stream = getattr(sys.stdin, "buffer", None)
                raw = stream.read().decode("utf-8-sig") if stream is not None else sys.stdin.read()
            else:
                raw = Path(options.input).read_text(encoding="utf-8-sig")
        args = json.loads(raw if raw is not None else "{}")
        if not isinstance(args, dict):
            raise ValueError("Arguments must be a JSON object")
        if options.operation in REVIEW_WRITES:
            if "base_revision" in args:
                if "expected_review_revision" in args:
                    raise ValueError("Use either base_revision or expected_review_revision")
                args["expected_review_revision"] = args.pop("base_revision")
        args = validate_arguments(options.operation, args)
    except ValidationError as exc:
        issues = argument_errors(exc, args)
        raise CliError("invalid_arguments", "Arguments do not match the operation schema",
                       details={"issues": issues, "recovery": {"kind": "read_schema", "command": "schema",
                                                               "operation": options.operation}}) from exc
    except (OSError, ValueError) as exc:
        raise CliError("invalid_arguments", str(exc)) from exc
    for key in ("path", "image_path"):
        if args.get(key):
            args[key] = str(Path(args[key]).expanduser().resolve())
    return args


def _discover(client):
    for path in sorted(set(bridge_candidates()) | {client.discovery_file}):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(entry["workspace_id"], str) and isinstance(entry["window_id"], str):
                yield path, entry
        except (KeyError, TypeError, OSError, ValueError):
            continue


def _send(client, session, operation, args=None, *, timeout=None, request_id=None, detail=None):
    path, entry = session
    if CLI_CAPABILITY not in entry.get("capabilities", ()):
        raise CliError("incompatible_bridge", "The selected application instance does not support CLI v1", "connection")
    envelope = {"api_version": API_VERSION, "response_version": API_VERSION,
                "workspace_id": entry["workspace_id"], "op": operation, "args": args or {}}
    if detail:
        envelope["detail"] = detail
    if request_id:
        envelope["request_id"] = request_id
    try:
        response = client.post(path, envelope, timeout=timeout)
    except KeyboardInterrupt:
        error = cli_error("interrupted", "CLI call interrupted")
        return _with_request(error, request_id), EXIT_CODES["interrupted"]
    except requests.Timeout:
        response = cli_error("transport_timeout", "Timed out waiting for the workspace", retryable=True)
    except (requests.RequestException, OSError, ValueError, KeyError, RuntimeError):
        response = cli_error("connection_failed", "Could not reach the selected workspace", retryable=True)
    if not isinstance(response, dict) or response.get("api_version") != API_VERSION or type(response.get("ok")) is not bool:
        response = cli_error("invalid_response", "The workspace returned an unsupported response")
    response.setdefault("workspace_id", entry["workspace_id"])
    response.setdefault("window_id", entry["window_id"])
    _with_request(response, request_id)
    if response["ok"]:
        return response, EXIT_CODES["success"]
    code = response["error"]["code"]
    if code in {"transport_timeout", "connection_failed", "invalid_response", "workspace_mismatch"}:
        category = "connection"
    elif code == "internal_error":
        category = "internal"
    else:
        category = "business"
    return response, EXIT_CODES[category]


def _with_request(response, request_id):
    if request_id:
        response["request_id"] = request_id
        if not response["ok"] and response["error"]["code"] in {
            "transport_timeout", "connection_failed", "invalid_response", "timeout", "internal_error", "interrupted",
        }:
            response["error"]["details"].update(
                outcome_unknown=True, next_action="get_status",
                recovery={"kind": "check_write_outcome", "op": "get_status", "retry_with_same_request_id": True},
            )
    return response


def _sessions(client, execution):
    results = []
    for path, entry in _discover(client):
        identity = {key: entry[key] for key in ("workspace_id", "window_id")}
        supported = CLI_CAPABILITY in entry.get("capabilities", ())
        if not supported:
            results.append({**identity, "connection_status": "incompatible"})
            continue
        reply, _ = _send(client, (path, entry), "get_status", timeout=execution.bridge_probe_timeout_seconds)
        if not reply["ok"]:
            code = reply["error"]["code"]
            if code in {"busy", "timeout", "transport_timeout"}:
                results.append({**identity, "connection_status": "unresponsive"})
            continue
        fields = {key: reply["result"].get(key) for key in ("project_id", "pdf_path", "page_count", "running")}
        results.append({**identity, **fields, "connection_status": "connected"})
    return _ok({"sessions": results})


def _select(client, options, *, explicit=False):
    window = getattr(options, "attach_window", None) or options.window
    workspace = options.workspace
    entries = list(_discover(client))
    recovery = {"kind": "select_workspace", "discover_command": "session list", "flags": ["--workspace", "--window"]}
    if window:
        entries = [item for item in entries if item[1]["window_id"] == window]
    elif workspace:
        entries = [item for item in entries if item[1]["workspace_id"] == workspace]
    elif PathConfig.from_env().count_design_bridge_file:
        entries = [item for item in entries if item[0] == client.discovery_file]
    elif explicit:
        raise CliError("workspace_required", "Select a workspace for this operation",
                       details={"next_action": "session list", "recovery": recovery})
    if len(entries) != 1:
        code = "workspace_ambiguous" if entries else "workspace_not_found"
        raise CliError(code, "Select one running workspace", "connection",
                       details={"next_action": "session list", "recovery": recovery})
    return entries[0]


def _copy_artifact(response, output, *, overwrite):
    result = response["result"]
    artifact = result.get("artifact") or (result.get("job") or {}).get("artifact")
    if not artifact:
        raise CliError("data_unavailable", "The result has no file to copy", "business")
    target = Path(output).expanduser().absolute()
    if target.resolve() == Path(artifact["path"]).resolve():
        raise CliError("invalid_output", "Choose a destination outside the source file")
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as destination:
            temporary = Path(destination.name)
            with Path(artifact["path"]).open("rb") as source:
                copyfileobj(source, destination)
        with temporary.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                raise CliError("artifact_changed", "The source artifact changed during copying", "business")
        if overwrite:
            temporary.replace(target)
        elif os.name == "nt":
            temporary.rename(target)
        else:
            os.link(temporary, target)
    except FileExistsError as exc:
        raise CliError("output_exists", "The output already exists. Pass --overwrite to replace it.",
                       "business", details={"path": str(target)}) from exc
    except OSError as exc:
        raise CliError("output_failed", str(exc), "business", details={"path": str(target)}) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    artifact["path"] = str(target)


def _execute(options):
    if options.action == "ops":
        items = [{"op": name, "kind": spec.kind, "group": spec.capability.split(".")[1],
                  "starts_job": job_start_mode(name)}
                 for name, spec in sorted(registry().items())
                 if options.group is None or spec.capability.split(".")[1] == options.group]
        return _ok({"operations": items}), 0
    if options.action == "schema":
        if options.operation is None:
            return _ok({"response_schema": response_schema(), "exit_codes": EXIT_CODES}), 0
        spec = _spec(options.operation)
        return _ok({"op": spec.name, "kind": spec.kind, "arguments_schema": operation_schema(spec.name),
                    **operation_metadata(spec.name)}), 0
    if options.action == "call":
        spec = _spec(options.operation)
        args = _arguments(options)
        if spec.name == "get_project_context" and options.detail:
            args["detail"] = options.detail
    execution = ExecutionConfig.from_env()
    client = BridgeClient(source="CLI")
    if options.action == "list" or getattr(options, "session_action", None) == "list":
        return _sessions(client, execution), 0
    if getattr(options, "session_action", None) == "start":
        try:
            client.start(new_window=True)
        except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
            raise CliError("startup_failed", str(exc), "connection", details={
                "log_path": str(client.discovery_file.parent / "app.log"), "next_action": "session list",
            }) from exc
        entry = next((item for path, item in _discover(client) if path == client.discovery_file), None)
        if entry is None:
            raise CliError("workspace_not_found", "The new workspace discovery file is unavailable", "connection")
        return _ok({"workspace_id": entry["workspace_id"], "window_id": entry["window_id"],
                    "log_path": str(client.discovery_file.parent / "app.log")}), 0
    if options.action == "session":
        response, code = _send(client, _select(client, options), CLI_ATTACH)
        if response["ok"]:
            launcher = "uv run cand"
            if getattr(sys, "frozen", False):
                launcher = "& '" + sys.executable.replace("'", "''") + "' --cli"
            result = response["result"]
            result.update(selection_scope="current_invocation",
                          next_command=f"{launcher} --workspace {result['workspace_id']} call get_status")
        return response, code
    if options.action == "focus":
        return _send(client, _select(client, options), "start_session")
    session = _select(client, options, explicit=spec.kind == "command")
    request_id = None
    if spec.kind == "command":
        request_id = args.pop("request_id", "") or uuid4().hex
    timeout = None
    if spec.name == "wait_for_job":
        timeout = max(execution.bridge_call_timeout_seconds,
                      args.get("timeout_s", WaitForJob.timeout_s) + execution.bridge_probe_timeout_seconds)
    detail = options.detail or args.get("detail")
    response, code = _send(client, session, spec.name, args, timeout=timeout, request_id=request_id, detail=detail)
    if code == 0 and options.out:
        _copy_artifact(response, options.out, overwrite=options.overwrite)
    return response, code


def main(argv: list[str] | None = None) -> int:
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            options = _parser().parse_args(argv)
            if options.action not in {"ops", "schema"}:
                load_configuration()
            response, code = _execute(options)
        except HelpRequested as exc:
            response, code = _ok({"usage": str(exc)}), 0
        except CliError as exc:
            response, code = exc.payload, exc.exit_code
        except ConfigError as exc:
            response, code = cli_error("config_error", str(exc)), EXIT_CODES["arguments"]
        except KeyboardInterrupt:
            response, code = cli_error("interrupted", "CLI call interrupted"), EXIT_CODES["interrupted"]
        except Exception:
            logger.exception("CLI request failed")
            response, code = cli_error("internal_error", "CLI request failed"), EXIT_CODES["internal"]
    line = json.dumps(response, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    stream = getattr(stdout, "buffer", None)
    if stream is None:
        stdout.write(line)
    else:
        stream.write(line.encode("utf-8"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
