"""Configuration architecture checks: no legacy baseline or ignore directives."""

from __future__ import annotations

import ast
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path

import pytest

from count_and_design.application import config, env

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "count_and_design"
ENV = "application/env.py"
CONFIG = "application/config.py"
TUNING_ARGUMENTS = {
    "timeout", "connect_timeout", "read_timeout", "max_workers", "max_det",
    "dpi", "confidence", "max_tokens", "max_completion_tokens", "retry_attempts",
    "timeout_ms", "max_time_seconds", "white_threshold", "max_size",
    "max_band_pixels", "workers", "margin",
}
RAW_ENV_NAMES = {
    "os.environ", "os.environb", "os.getenv", "os.getenvb", "os.putenv", "os.unsetenv",
}


def violations(source: str, path: str) -> list[str]:
    tree = ast.parse(source)
    aliases = {}
    errors = []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def qualified(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return qualified(node.value) + "." + node.attr
        if isinstance(node, ast.Call):
            name = qualified(node.func)
            if name in {"__import__", "importlib.import_module"} and node.args and isinstance(node.args[0], ast.Constant):
                return str(node.args[0].value)
            if name == "getattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                return qualified(node.args[0]) + "." + str(node.args[1].value)
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                aliases[alias.asname or alias.name] = (node.module or "") + "." + alias.name
    # Resolve simple assignment aliases too (e.g. read = os.getenv).
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            name = qualified(node.value)
            if name:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = name

    def reject(node, reason):
        errors.append(f"{path}:{node.lineno}: {reason}")

    def config_owner(node):
        return any(part in {"config", "_config", "settings", "_settings", "cfg"}
                   for part in qualified(node).split("."))

    def configured_value(node):
        if isinstance(node, ast.Attribute):
            return config_owner(node.value) or node.attr in TUNING_ARGUMENTS
        if isinstance(node, ast.Call) and qualified(node.func) == "getattr" and len(node.args) >= 2:
            return config_owner(node.args[0]) or (
                isinstance(node.args[1], ast.Constant) and node.args[1].value in TUNING_ARGUMENTS
            )
        return False

    for node in ast.walk(tree):
        name = qualified(node.func) if isinstance(node, ast.Call) else qualified(node)
        if path != ENV and any(name == raw or name.startswith(raw + ".") for raw in RAW_ENV_NAMES):
            reject(node, "environment I/O belongs in application/env.py")
        if path != ENV and name.endswith(".QSettings"):
            reject(node, "preference I/O belongs in application/env.py")
        if path not in {ENV, CONFIG}:
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
                if any(configured_value(value) for value in node.values):
                    if any(isinstance(value, ast.Constant) and value.value is not None for value in node.values):
                        reject(node, "do not silently replace a configured value with a literal")
            if isinstance(node, ast.Call) and name == "getattr" and len(node.args) >= 3 and configured_value(node) and not (isinstance(node.args[2], ast.Constant) and node.args[2].value is None):
                reject(node, "config fields are required; getattr fallbacks bypass validation")
            if isinstance(node, ast.Call) and name.endswith(".load_configuration"):
                owner = parents.get(node)
                while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    owner = parents.get(owner)
                explicit_file = node.args or any(k.arg == "env_path" for k in node.keywords)
                entry_point = owner is not None and (owner.name == "main" or owner.name.endswith("_self_test"))
                if not entry_point and not explicit_file:
                    reject(node, "load discovery only at process entry; factories must select a file explicitly")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"join", "wait", "poll"} and node.args:
                    value = node.args[0]
                    if isinstance(value, ast.Constant) and type(value.value) in {int, float} and value.value > 0:
                        reject(value, "wait budgets and polling intervals must come from typed config")
                for keyword in node.keywords:
                    if keyword.arg in {"timeout", "timeout_ms", "connect_timeout", "read_timeout"} and isinstance(keyword.value, ast.Constant) and type(keyword.value.value) in {int, float} and keyword.value.value > 0:
                        reject(keyword.value, "request/wait timeouts must come from typed config or the owning step")
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "").split(".")[-1]
                if module in {"env", "dotenv"} or any(a.name == "env" or a.name.startswith("env_") and a.name != "env_load_report" for a in node.names):
                    reject(node, "business code must consume typed config, not environment helpers")
            if isinstance(node, ast.Import) and any(a.name.endswith((".env", "dotenv")) for a in node.names):
                reject(node, "configuration loaders belong in env.py")
            if isinstance(node, ast.Call) and (name.split(".")[-1].startswith("env_") and name.split(".")[-1] != "env_load_report" or name.endswith(".load_env_file")):
                reject(node, "business code must consume typed config")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in {".env", "defaults.env", "settings.json", "config.json"}:
                reject(node, "configuration file access belongs in env.py")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.posonlyargs + node.args.args
                pairs = list(zip(args[len(args) - len(node.args.defaults):], node.args.defaults))
                pairs += list(zip(node.args.kwonlyargs, node.args.kw_defaults))
                for arg, default in pairs:
                    if arg.arg in TUNING_ARGUMENTS and default is not None and not (isinstance(default, ast.Constant) and default.value is None):
                        reject(default, f"{arg.arg} must be explicit or resolved from typed config")
        if path == CONFIG and isinstance(node, ast.Call) and name.split(".")[-1].startswith("env_"):
            if len(node.args) > 1 or node.keywords:
                reject(node, "configuration readers cannot accept fallback values")
        if isinstance(node, ast.ClassDef) and node.name.endswith("Config"):
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and field.value is not None:
                    reject(field, "config fields must be required; use from_env() to construct")
    return sorted(set(errors))


def test_production_configuration_boundary():
    errors = []
    for path in sorted(SOURCE.rglob("*.py")):
        errors.extend(violations(path.read_text(encoding="utf-8"), path.relative_to(SOURCE).as_posix()))
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("source", [
    "import os as system\nvalue = system.environ.get('X')",
    "from os import getenv as read\nvalue = read('X')",
    "import os\nread = os.getenv\nvalue = read('X')",
    "import os\nos.environ['X'] = '1'",
    "import os\ngetattr(os, 'getenv')('X')",
    "__import__('os').getenv('X')",
    "from count_and_design.application.env import env_int as read",
    "from count_and_design.application.config import env_int as read",
    "from count_and_design.application import env as settings",
    "from PySide6.QtCore import QSettings as Store\nStore()",
    "def run(timeout=30): pass",
    "class FooConfig:\n    timeout: float = 30",
    "open('.env', 'w')",
    "timeout = self.config.timeout or 30",
    "timeout = getattr(cfg, 'timeout', 30)",
    "workers = min(4, getattr(cab, 'workers', 2))",
    "timeout = getattr(client, 'timeout', None) or 30",
    "def close(timeout_ms=5000): pass",
    "def solve(max_time_seconds=10.0): pass",
    "def preview(max_size=1600): pass",
    "requests.post(url, timeout=30)",
    "process.join(.5)",
    "pipe.poll(.05)",
    "from count_and_design.application.config import load_configuration as load_env_file\ndef helper():\n    load_env_file()",
])
def test_guard_rejects_alternate_spellings(source):
    assert violations(source, "application/feature.py")


def test_guard_rejects_reader_fallback_inside_config():
    assert violations("env_int('TIMEOUT', 30)", CONFIG)


def test_config_dataclasses_require_explicit_fields():
    for name, cls in vars(config).items():
        if isinstance(cls, type) and is_dataclass(cls) and cls.__module__ == config.__name__:
            for field in fields(cls):
                assert field.default is MISSING and field.default_factory is MISSING, (name, field.name)


def _keys(path):
    keys = [line.split("=", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#") and "=" in line]
    assert len(keys) == len(set(keys)), f"duplicate configuration keys in {path}"
    return set(keys)


def test_config_keys_are_documented_and_packaged():
    defaults = _keys(SOURCE / "resources" / "defaults.env")
    template = _keys(ROOT / ".env.example")
    assert defaults <= template
    tree = ast.parse((SOURCE / CONFIG).read_text(encoding="utf-8"))
    used = {n.value for call in ast.walk(tree) if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name) and call.func.id.startswith(("env_", "_bedrock_")) and call.args
            for n in ast.walk(call.args[0]) if call.args and isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isupper()}
    assert used <= template, sorted(used - template)
    assert used <= defaults, sorted(used - defaults)
    assert '"src/count_and_design/resources/defaults.env"' in (ROOT / "count_and_design.spec").read_text(encoding="utf-8")


def test_missing_and_invalid_configuration_fails_without_silent_fallback(monkeypatch):
    monkeypatch.setattr(env, "_defaults", lambda: {})
    monkeypatch.delenv("AGENT3_CAB_DPI", raising=False)
    with pytest.raises(env.ConfigError, match="AGENT3_CAB_DPI"):
        env.env_int("AGENT3_CAB_DPI")
    for value in ("bad", "-1", "0"):
        monkeypatch.setenv("AGENT3_CAB_DPI", value)
        with pytest.raises(env.ConfigError, match="AGENT3_CAB_DPI"):
            env.env_int("AGENT3_CAB_DPI")
    monkeypatch.setenv("OPENROUTER_TIMEOUT", "nan")
    with pytest.raises(env.ConfigError, match="OPENROUTER_TIMEOUT"):
        env.env_float("OPENROUTER_TIMEOUT")


@pytest.mark.parametrize("key,value,factory", [
    ("AGENT3_CAB_CONFIDENCE", "1.1", config.CabConfig.from_env),
    ("AGENT3_CAB_TILE_OVERLAP", "-1", config.CabConfig.from_env),
    ("AGENT3_CAB_HULL_PADDING_RATIO", "-0.1", config.CabConfig.from_env),
    ("AGENT3_CAB_HULL_PADDING_RATIO", "1.1", config.CabConfig.from_env),
    ("AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS", "-2", config.RecognitionTimeouts.from_env),
])
def test_invalid_runtime_values_are_rejected_before_work_starts(monkeypatch, key, value, factory):
    monkeypatch.setenv(key, value)
    with pytest.raises(env.ConfigError, match=key):
        factory()


def test_shipped_defaults_never_override_process_or_deployment_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT3_CAB_DPI", "444")
    deployment = tmp_path / "deployment.env"
    deployment.write_text("AGENT3_CAB_DPI=555\n", encoding="utf-8")
    assert config.CabConfig.from_env().agent3_cab_dpi == 444
    config.load_configuration(deployment)
    assert config.CabConfig.from_env().agent3_cab_dpi == 555
    deployment.write_text("AGENT3_CAB_DPI=\n", encoding="utf-8")
    config.load_configuration(deployment)
    assert config.CabConfig.from_env().agent3_cab_dpi == 555


def test_system_paths_are_not_reported_as_missing_application_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.local_app_data() == tmp_path
    assert "LOCALAPPDATA" not in _keys(ROOT / ".env.example")


def test_runtime_budget_and_prompt_follow_configuration(monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.prompts import table_vision_prompt

    monkeypatch.setenv("AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS", "217")
    assert config.RecognitionTimeouts.from_env().agent3_table_extraction == 217
    assert "217-second time limit" in table_vision_prompt(config.RecognitionTimeouts.from_env().agent3_table_extraction)


def test_ocr_reads_bootstrapped_snapshot_without_reloading(tmp_path, monkeypatch):
    from count_and_design.application.ai.ocr.providers.screenshot import DeepSeekOcrService

    deployment = tmp_path / "ocr.env"
    deployment.write_text("SCREENSHOT_OCR_TIMEOUT_SECONDS=17\n", encoding="utf-8")
    monkeypatch.setenv("ENV_FILE", str(deployment))
    monkeypatch.setenv("SCREENSHOT_OCR_TIMEOUT_SECONDS", "3")
    config.load_configuration()
    deployment.write_text("SCREENSHOT_OCR_TIMEOUT_SECONDS=99\n", encoding="utf-8")
    client = DeepSeekOcrService(base_url="https://ocr.invalid")
    assert client._timeout == 17


def test_lynx_reads_bootstrapped_snapshot_without_reloading(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition import lynx_providers

    evidence = str(tmp_path / "evidence.json")
    deployment = tmp_path / "lynx.env"
    deployment.write_text(f"AGENT3_LYNX_EVIDENCE_PATH={evidence}\n", encoding="utf-8")
    monkeypatch.setenv("ENV_FILE", str(deployment))
    monkeypatch.setenv("AGENT3_LYNX_EVIDENCE_PATH", "old.json")
    monkeypatch.setattr(lynx_providers, "JsonLynxPageProvider", lambda path: path)
    config.load_configuration()
    deployment.write_text("AGENT3_LYNX_EVIDENCE_PATH=changed.json\n", encoding="utf-8")
    assert lynx_providers.default_lynx_provider() == evidence


def test_updater_preferences_use_the_config_write_boundary(monkeypatch):
    stored = {}
    monkeypatch.setattr(config, "write_preference", lambda group, key, value: stored.update({(group, key): value}))
    monkeypatch.setattr(config, "read_preference", lambda group, key, fallback: stored.get((group, key), fallback))
    config.set_update_channel("preview")
    config.set_auto_check_enabled(False)
    config.set_skipped_version("1.2.3")
    assert config.get_update_channel() == "preview"
    assert config.is_auto_check_enabled() is False
    assert config.get_skipped_version() == "1.2.3"
    with pytest.raises(env.ConfigError):
        config.set_update_channel("unknown")


@pytest.mark.parametrize("field", [field.name for field in fields(config.RecognitionTimeouts)])
def test_each_step_timeout_changes_only_its_own_budget(monkeypatch, field):
    before = config.RecognitionTimeouts.from_env()
    monkeypatch.setenv(field.upper() + "_TIMEOUT_SECONDS", "217")
    after = config.RecognitionTimeouts.from_env()
    for item in fields(before):
        assert getattr(after, item.name) == (217 if item.name == field else getattr(before, item.name))
    # Existing objects are snapshots, unaffected by subsequent environment edits.
    assert getattr(before, field) != 217


def test_removed_provider_and_page_limits_cannot_shorten_steps(monkeypatch):
    before = config.RecognitionTimeouts.from_env()
    for key in ("LLM_TIMEOUT", "OPENROUTER_TIMEOUT", "BEDROCK_TIMEOUT", "MINERU_TIMEOUT",
                "MINERU_CONNECT_TIMEOUT", "SYSTEMONE_TIMEOUT", "SYSTEMONE_CONNECT_TIMEOUT",
                "PROVIDER_QUEUE_TIMEOUT", "AGENT2_TASK_DEADLINE_SECONDS",
                "AGENT3_TABLE_DEADLINE_SECONDS", "AGENT3_NODE_DEADLINE_SECONDS"):
        monkeypatch.setenv(key, "0.001")
        assert key not in _keys(SOURCE / "resources/defaults.env")
    assert config.RecognitionTimeouts.from_env() == before


def test_step_budget_overrides_transport_limit_and_does_not_restart_on_retry(monkeypatch):
    from count_and_design.application.ai.llm import deadline
    from count_and_design.application.ai.llm.types import LlmServiceError

    now = [100.0]
    monkeypatch.setattr(deadline, "monotonic", lambda: now[0])
    with pytest.raises(LlmServiceError, match="exhausted"):
        with deadline.recognition_deadline(217):
            assert deadline.request_timeout(1) == 217
            now[0] += 31
            assert deadline.request_timeout(1) == 186
            now[0] += 186
            deadline.request_timeout(999)
    assert deadline.remaining() is None
    with deadline.recognition_deadline(19):
        assert deadline.request_timeout(1) == 19
    with pytest.raises(LlmServiceError, match="explicit step timeout"):
        deadline.request_timeout()


def test_table_location_and_extraction_have_independent_actual_deadlines(monkeypatch, tmp_path):
    from config_fixtures import config_fixture
    from count_and_design.application.ai import BoundingBox
    from count_and_design.application.ai.llm import deadline
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import recognizer as module

    now = [100.0]
    monkeypatch.setattr(deadline, "monotonic", lambda: now[0])
    monkeypatch.setenv("AGENT3_TABLE_LOCATION_TIMEOUT_SECONDS", "31")
    monkeypatch.setenv("AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS", "217")
    reader = module.BlockDiagramTableRecognizer(
        config_fixture(config.BlockDiagramTableConfig, strategy="mineru_glm"), mineru=object(),
    )
    observed = {}

    def locate(*args):
        observed["location"] = deadline.remaining()
        now[0] += 30
        return BoundingBox(0, 0, 100, 100)

    def extract(llm, images, prompt, **kwargs):
        observed.update(extraction=deadline.remaining(), prompt=prompt)
        raise module.BlockDiagramTableError("probe complete")

    crop = tmp_path / "crop.png"
    crop.write_bytes(b"test crop")
    monkeypatch.setattr(reader, "locate_table_bbox", locate)
    monkeypatch.setattr(reader, "crop_regions", lambda *args, **kwargs: [crop])
    monkeypatch.setattr(reader, "_vision_llm", lambda *args: object())
    monkeypatch.setattr(module, "extract_table_json_from_image", extract)
    location = reader.locate(None, b"page")
    # Changing the environment after construction cannot change this operation.
    monkeypatch.setenv("AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS", "1")
    with pytest.raises(module.BlockDiagramTableError, match="probe complete"):
        reader.extract_table_from_location(None, b"page", location, strategy="mineru_glm")
    assert observed["location"] == 31
    assert observed["extraction"] == 217
    assert "217-second time limit" in observed["prompt"]
    assert deadline.remaining() is None


def test_systemone_admission_and_http_consume_the_same_budget(monkeypatch):
    from types import SimpleNamespace
    from config_fixtures import config_fixture
    from count_and_design.application.ai.llm import deadline
    from count_and_design.application.ai.systemone import client as module

    now = [100.0]
    monkeypatch.setattr(deadline, "monotonic", lambda: now[0])
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    reader = module.SystemOneClient(config_fixture(config.SystemOneNodeConfig, base_url="https://systemone.invalid", timeout=1))
    observed = {}

    def acquire(timeout):
        observed["queue"] = timeout
        now[0] += 7
        return True

    def post(body, limit):
        observed["http"] = limit
        return {"answers": {"answer": {"choice": "A", "confidence": 1}}}

    reader._slots = SimpleNamespace(acquire=acquire, release=lambda: None)
    monkeypatch.setattr(reader, "_post", post)
    with deadline.recognition_deadline(19):
        assert reader.choose("label", {"A": "A"}).choice == "A"
    assert observed == {"queue": 19, "http": 12}


@pytest.mark.parametrize("entry", ["gui", "mcp", "model_self_test"])
def test_process_entrypoints_load_configuration_before_consuming_it(monkeypatch, tmp_path, entry):
    from types import SimpleNamespace

    target = tmp_path / "project"
    deployment = tmp_path / "entry.env"
    deployment.write_text(f"COUNT_DESIGN_PROJECT_ROOT={target}\n", encoding="utf-8")
    monkeypatch.setenv("ENV_FILE", str(deployment))
    seen = []

    def record(*args, **kwargs):
        seen.append(str(config.configured_project_root()))

    if entry == "mcp":
        from count_and_design.integration import mcp_server
        monkeypatch.setattr(mcp_server, "create_server", lambda: (record(), SimpleNamespace(run=lambda **kwargs: None))[1])
        mcp_server.main()
    elif entry == "model_self_test":
        from count_and_design import __main__
        from count_and_design.application.ai import YoloClient
        monkeypatch.setattr(YoloClient, "from_defaults", lambda: (record(), SimpleNamespace(detect=lambda *args, **kwargs: None))[1])
        __main__._run_agent3_model_self_test()
    else:
        from importlib import import_module
        main = import_module("count_and_design.main")

        class StopAtGuiConstruction(Exception):
            pass

        def app(*args):
            record()
            raise StopAtGuiConstruction()

        monkeypatch.setattr(main, "QApplication", app)
        with pytest.raises(StopAtGuiConstruction):
            main.main()
    assert seen == [str(target)]


@pytest.mark.parametrize("elapsed", [9, 50])
def test_agent2_mineru_retries_share_one_location_budget(monkeypatch, elapsed):
    from types import SimpleNamespace
    from config_fixtures import config_fixture
    from count_and_design.application.ai.llm import deadline
    from count_and_design.application.ai.llm.types import LlmServiceError
    from count_and_design.application.ai_statistics.info_recognition import overall_site as module

    now = [100.0]
    monkeypatch.setattr(deadline, "monotonic", lambda: now[0])
    monkeypatch.setenv("AGENT2_TABLE_LOCATION_TIMEOUT_SECONDS", "41")
    observed = []

    def parse(*args, **kwargs):
        observed.append(deadline.request_timeout(1))
        now[0] += elapsed
        return SimpleNamespace(content_list=[] if len(observed) == 1 else [
            {"type": "table", "bbox": [0, 0, 100, 100]},
        ])

    reader = module.Agent2OverallSiteRecognizer(
        config=config_fixture(config.OverallSiteExtractionConfig, mineru_max_attempts=2),
        mineru=SimpleNamespace(parse_file=parse),
    )
    monkeypatch.setattr(module, "_sleep_with_cancellation", lambda *args: None)
    monkeypatch.setattr(module, "_downscale_png", lambda image, size: image)
    if elapsed < 41:
        assert reader._run_mineru(1, b"page").content_list
        assert observed == [41, 32]
    else:
        with pytest.raises(LlmServiceError, match="time limit"):
            reader._run_mineru(1, b"page")
        assert observed == [41]


def test_openrouter_admission_and_execution_have_one_timeout_scope(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from count_and_design.application.ai.llm import deadline
    from count_and_design.application.ai.llm.providers import openrouter_runtime as module

    now = [100.0]
    monkeypatch.setattr(deadline, "monotonic", lambda: now[0])
    allocated, released, observed = [], [], []

    class TimeoutScope:
        def __init__(self, seconds):
            allocated.append(seconds)

        async def __aenter__(self):
            pass

        async def __aexit__(self, *args):
            pass

    async def admission():
        now[0] += 7
        return SimpleNamespace(close=lambda: released.append("lease"))

    async def acquire_slot():
        pass

    async def operation(client):
        observed.append(deadline.remaining())
        return "done"

    runtime = object.__new__(module.OpenRouterRuntime)
    runtime.name = "openrouter"
    runtime._client = object()
    runtime._slots = SimpleNamespace(acquire=acquire_slot, release=lambda: released.append("slot"))
    runtime._budget = SimpleNamespace(acquire=admission)
    monkeypatch.setattr(module.asyncio, "timeout", TimeoutScope)
    with deadline.recognition_deadline(19):
        assert asyncio.run(runtime._execute(operation, 1)) == "done"
    assert allocated == [19]
    assert observed == [12]
    assert released == ["lease", "slot"]
