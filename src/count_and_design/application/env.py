"""Small typed environment and .env loading helpers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import logging
import math
from functools import lru_cache
import os
from pathlib import Path
import sys


logger = logging.getLogger(__name__)

# ``ENV_FILE`` selects which files to load, so a file must never rewrite it;
# otherwise a later ``load_env_file`` call could be redirected silently.
_PROTECTED_ENV_KEYS = frozenset({"ENV_FILE"})

# Shipped next to the executable (and read from the source tree in development)
# so the startup notice can list application settings that fell back to the
# process environment. Only key names are read from it.
_ENV_SCHEMA_FILENAME = ".env.example"


class ConfigError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class EnvLoadReport:
    """Outcome of the most recent :func:`load_env_file` call."""

    paths: tuple[Path, ...]
    key_count: int
    # Application settings supplied by the process environment because no
    # ``.env`` file defined them (or defined them with an empty value).
    fallback_keys: tuple[str, ...]


_last_report: EnvLoadReport | None = None


def env_load_report() -> EnvLoadReport | None:
    """Return the report from the most recent :func:`load_env_file` call."""

    return _last_report


def load_env_file(env_path: str | Path | None = None) -> Path | None:
    """Load .env values into ``os.environ``.

    ``.env`` files take precedence over the process environment: a non-empty
    value from a file replaces a value inherited from the process environment.
    The process environment is used only for keys that no file defines (or
    defines with an empty value). When several files exist, later files
    override earlier ones.

    ``ENV_FILE`` is never taken from a file: it selects which files to load.
    """

    global _last_report

    if env_path is not None:
        paths = [Path(env_path).expanduser()]
    else:
        paths = resolve_env_paths()

    loaded_paths: list[Path] = []
    file_keys: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        loaded_paths.append(path)
        file_keys.update(_apply_env_file(path))

    fallback_keys = _process_fallback_keys(
        file_keys,
        resolve_env_schema_path(env_path),
    )
    _last_report = EnvLoadReport(
        paths=tuple(loaded_paths),
        key_count=len(file_keys),
        fallback_keys=fallback_keys,
    )
    return loaded_paths[-1] if loaded_paths else None


def resolve_env_path(env_path: str | Path | None = None) -> Path | None:
    """Return the highest-priority existing .env path, if any."""

    paths = (
        [Path(env_path).expanduser()]
        if env_path is not None
        else resolve_env_paths()
    )
    existing = [path for path in paths if path.exists()]
    return existing[-1] if existing else (paths[0] if paths else None)


def resolve_env_paths(env_path: str | Path | None = None) -> list[Path]:
    """Return .env paths in load order for the active runtime."""

    if env_path is not None:
        return [Path(env_path).expanduser()]

    configured = os.environ.get("ENV_FILE")
    if configured:
        return [Path(configured).expanduser()]

    paths: list[Path] = []
    if getattr(sys, "frozen", False):
        bundle_dir = getattr(sys, "_MEIPASS", None)
        if bundle_dir:
            bundle_root = Path(bundle_dir)
            paths.extend(
                bundle_root / name
                for name in ("embedded.env", ".env")
            )
        paths.append(Path(sys.executable).resolve().parent / ".env")
    paths.append(Path.cwd() / ".env")
    if not getattr(sys, "frozen", False):
        module_path = Path(__file__).resolve()
        if len(module_path.parents) > 3:
            paths.append(module_path.parents[3] / ".env")
    return paths


def resolve_env_schema_path(
    env_path: str | Path | None = None,
) -> Path | None:
    """Return the highest-priority ``.env.example`` key list, if any."""

    configured = (
        str(env_path) if env_path is not None else os.environ.get("ENV_FILE")
    )
    if configured:
        candidate = (
            Path(configured).expanduser().with_name(_ENV_SCHEMA_FILENAME)
        )
        if candidate.exists():
            return candidate

    paths: list[Path] = []
    if getattr(sys, "frozen", False):
        bundle_dir = getattr(sys, "_MEIPASS", None)
        if bundle_dir:
            paths.append(Path(bundle_dir) / _ENV_SCHEMA_FILENAME)
        paths.append(
            Path(sys.executable).resolve().parent / _ENV_SCHEMA_FILENAME
        )
    paths.append(Path.cwd() / _ENV_SCHEMA_FILENAME)
    if not getattr(sys, "frozen", False):
        module_path = Path(__file__).resolve()
        if len(module_path.parents) > 3:
            paths.append(
                module_path.parents[3] / _ENV_SCHEMA_FILENAME
            )
    existing = [path for path in paths if path.exists()]
    return existing[-1] if existing else None


def _deployment_entries(path: Path) -> Iterator[tuple[str, str, str]]:
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in _PROTECTED_ENV_KEYS:
            continue
        cleaned = _clean_env_value(value.strip())
        if not cleaned:
            # An empty entry means "not configured here": keep the process
            # environment value as the fallback instead of blanking it.
            continue
        yield key, cleaned, line


# Build hosts supply credentials only. Service URLs ship with defaults.env.
_EMBEDDED_CREDENTIALS = frozenset({
    "BEDROCK_API_KEY", "OPENROUTER_API_KEY", "ROBOFLOW_API_KEY",
    "COUNT_AND_DESIGN_OCR_API_KEY", "LLM_API_KEY", "SYSTEMONE_API_KEY",
    "UPDATER_GITLAB_TOKEN",
})


def write_embedded_env(source: Path, destination: Path) -> None:
    """Bundle only explicitly allowed credentials, excluding placeholders."""
    defaults = _defaults()
    entries = {key: (value, line) for key, value, line in _deployment_entries(source)
               if key in _EMBEDDED_CREDENTIALS}
    lines = [line + "\n" for key, (value, line) in entries.items() if value != defaults[key]]
    destination.write_text("".join(lines), encoding="utf-8")


def _apply_env_file(path: Path) -> set[str]:
    applied: set[str] = set()
    for key, cleaned, _ in _deployment_entries(path):
        previous = os.environ.get(key)
        if previous and previous != cleaned:
            logger.debug(
                "env: %s overrides %s from the process environment",
                path,
                key,
            )
        os.environ[key] = cleaned
        applied.add(key)
    return applied


def _read_schema_keys(path: Path) -> tuple[str, ...]:
    keys: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return tuple(keys)


def _process_fallback_keys(
    file_keys: set[str],
    schema_path: Path | None,
) -> tuple[str, ...]:
    if schema_path is None:
        return ()
    fallback: list[str] = []
    for key in _read_schema_keys(schema_path):
        if key in file_keys or key in _PROTECTED_ENV_KEYS:
            continue
        if os.environ.get(key):
            fallback.append(key)
    return tuple(fallback)


@lru_cache(maxsize=1)
def _defaults() -> dict[str, str]:
    # Public, non-secret shipped values. Never copy these into os.environ:
    # deployed files and inherited process values keep their existing priority.
    path = Path(__file__).resolve().parents[1] / "resources" / "defaults.env"
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = _clean_env_value(value.strip())
    return values


def env_str(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    defaults = _defaults()
    if name not in defaults:
        raise ConfigError(f"Missing required environment variable: {name}")
    return defaults[name]


def env_required(name: str) -> str:
    value = env_str(name)
    if not value.strip():
        raise ConfigError(f"Missing required environment variable: {name}")
    return value


def env_optional(name: str) -> str | None:
    """An explicitly optional setting; missing/empty means absent."""
    return os.environ.get(name) or None


def env_float(name: str) -> float:
    try:
        value = float(env_required(name))
    except ValueError as exc:
        raise ConfigError(f"Invalid float value for {name}") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite.")
    return value


def env_integer(name: str) -> int:
    try:
        return int(env_required(name))
    except ValueError as exc:
        raise ConfigError(f"Invalid integer value for {name}") from exc


def env_positive_float(name: str) -> float:
    value = env_float(name)
    if value <= 0:
        raise ConfigError(f"{name} must be greater than zero.")
    return value


def env_nonnegative_float(name: str) -> float:
    value = env_float(name)
    if value < 0:
        raise ConfigError(f"{name} must not be negative.")
    return value


def env_probability(name: str) -> float:
    value = env_float(name)
    if not 0 <= value <= 1:
        raise ConfigError(f"{name} must be between zero and one.")
    return value


def env_nonnegative_int(name: str) -> int:
    value = env_integer(name)
    if value < 0:
        raise ConfigError(f"{name} must not be negative.")
    return value


def env_int(name: str) -> int:
    value = env_integer(name)
    if value <= 0:
        raise ConfigError(f"{name} must be greater than zero.")
    return value


def env_int_or_none(name: str) -> int | None:
    value = env_str(name)
    if value.lower() in {"", "none", "null", "0", "auto"}:
        return None
    return env_int(name)


def env_float_or_none(name: str) -> float | None:
    if env_str(name).lower() in {"", "none", "null"}:
        return None
    return env_float(name)


def env_bool(name: str) -> bool:
    normalized = env_required(name).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ConfigError(f"Invalid boolean value for {name}")


def environment_snapshot() -> dict[str, str]:
    """Copy the process environment for child-process launch at the boundary."""
    return os.environ.copy()


def system_local_app_data() -> str | None:
    """OS-provided location, not an application setting missing from .env."""
    return os.environ.get("LOCALAPPDATA") or None


def effective_values() -> dict[str, str]:
    return {**_defaults(), **{key: value for key, value in os.environ.items() if value}}


def read_preference(group: str, key: str, fallback):
    from PySide6.QtCore import QSettings
    settings = QSettings()
    settings.beginGroup(group)
    return settings.value(key, fallback)


def write_preference(group: str, key: str, value) -> None:
    from PySide6.QtCore import QSettings
    settings = QSettings()
    settings.beginGroup(group)
    settings.setValue(key, value)
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise ConfigError(f"Could not persist preference: {group}/{key}")


def _clean_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _codex_review_skill_source() -> Path:
    """Locate the same skill in a checkout, wheel or PyInstaller bundle."""
    package_root = Path(__file__).resolve().parents[1]
    if getattr(sys, "frozen", False):
        package_root = Path(sys._MEIPASS) / "count_and_design"
    packaged = package_root / "resources" / "codex" / "skills" / "count-design-review"
    if packaged.is_dir() or getattr(sys, "frozen", False):
        return packaged
    return package_root.parents[1] / "integrations" / "codex" / "skills" / "count-design-review"


def ensure_codex_review_skill() -> Path | None:
    """Install the bundled review skill if absent; never update a user's copy.

    CODEX_HOME is Codex's process-level home override, independent of the
    application's deployment .env. Installation failures must not block startup.
    """
    import shutil
    from tempfile import TemporaryDirectory

    try:
        configured_home = os.environ.get("CODEX_HOME", "").strip()
        codex_home = Path(configured_home).expanduser() if configured_home else Path.home() / ".codex"
        target = codex_home / "skills" / "count-design-review"
        if target.exists() or target.is_symlink():
            return target
        source = _codex_review_skill_source()
        if not (source / "SKILL.md").is_file():
            raise FileNotFoundError(f"Bundled Codex review skill not found: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy everything before publishing: a failed copy must leave the next
        # launch free to retry. Windows rename never replaces an existing folder.
        with TemporaryDirectory(prefix=".count-design-review-", dir=target.parent) as staging:
            staged = Path(staging) / target.name
            shutil.copytree(source, staged)
            if target.exists() or target.is_symlink():
                return target
            try:
                staged.rename(target)
            except OSError:
                # Another GUI/MCP process may have installed it concurrently.
                if not (target.exists() or target.is_symlink()):
                    raise
        logger.info("Installed Codex review skill: %s", target)
        return target
    except (OSError, RuntimeError):
        logger.warning("Could not install the Codex review skill; startup will continue", exc_info=True)
        return None
