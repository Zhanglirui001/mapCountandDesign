"""Structural guards for the test suite.

These are cheap, static checks that run in the fast tier. They exist because
the person (or model) adding the next test has no reason to know the suite's
budget: the guard has to say no by itself.

If one of these fails, the fix is almost always one of:
  * make the test cheap (module-scoped fixture, fake the I/O, drop the sleep);
  * or declare the module slow:  pytestmark = [pytest.mark.integration, pytest.mark.slow]
"""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TESTS_DIR = Path(__file__).parent
REPO = TESTS_DIR.parent
BASELINE = REPO / "scripts" / "test_budget_baseline.json"

MODULE_MARKER = re.compile(r"^pytestmark\s*=\s*(.+)$", re.M)

# (callable, minimum literal argument worth flagging)
BLOCKING_CALLS = {
    "time.sleep": ("sleep", 0.05),
    "qWait": ("qWait", 50),          # QTest.qWait(milliseconds)
    "subprocess.Popen": ("popen", 0),
    "subprocess.run": ("run", 0),
}


def _load_baseline() -> dict:
    try:
        return json.loads(BASELINE.read_text(encoding="utf-8")).get("structure", {})
    except (OSError, ValueError):
        return {}


@cache
def _sources() -> list[tuple[Path, str]]:
    return [(p, p.read_text(encoding="utf-8")) for p in sorted(TESTS_DIR.glob("test_*.py"))]


def _marker(src: str) -> str:
    match = MODULE_MARKER.search(src)
    return match.group(1) if match else ""


def test_every_test_module_declares_a_tier():
    """A new test file has to say which tier it belongs to."""

    known = set(_load_baseline().get("unmarked_modules", []))
    missing = [
        path.name
        for path, src in _sources()
        if not _marker(src) and path.name not in known
    ]
    assert not missing, (
        "these test modules do not declare a tier; add one of\n"
        "  pytestmark = pytest.mark.unit\n"
        "  pytestmark = pytest.mark.integration\n"
        "  pytestmark = [pytest.mark.integration, pytest.mark.slow]\n"
        "to the top of each file: " + ", ".join(missing)
    )


def _blocking_calls(path: Path, src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        candidates = []
        if isinstance(func, ast.Attribute):
            candidates.append(func.attr)
            if isinstance(func.value, ast.Name):
                candidates.insert(0, func.value.id + "." + func.attr)
        elif isinstance(func, ast.Name):
            candidates.append(func.id)
        else:
            continue
        name = next((c for c in candidates if c in BLOCKING_CALLS), None)
        if name is None:
            continue
        label, minimum = BLOCKING_CALLS[name]
        if minimum:
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            value = node.args[0].value
            if not isinstance(value, (int, float)) or value < minimum:
                continue
        found.append("%s:%d %s" % (path.name, node.lineno, name))
    return found


def test_fast_modules_do_not_use_blocking_primitives():
    """Sleeps, big Qt waits, subprocesses and multiprocessing belong to slow modules."""

    allowed = set(_load_baseline().get("blocking_allowed", []))
    violations = []
    for path, src in _sources():
        if "slow" in _marker(src):
            continue
        violations.extend(v for v in _blocking_calls(path, src) if v not in allowed)
    assert not violations, (
        "these use blocking primitives but are not marked slow:\n  "
        + "\n  ".join(violations)
        + "\nmark the module slow, or use a fake/in-memory equivalent."
    )


def test_slow_modules_are_marked_slow():
    """A module that opts into the heavy tier must be deselectable by default."""

    unmarked = [
        path.name
        for path, src in _sources()
        if "integration" in _marker(src) and "slow" not in _marker(src)
        and path.name in _load_baseline().get("expected_slow", [])
    ]
    assert not unmarked, "these were expected to be slow but are not: " + ", ".join(unmarked)
