"""Map changed source files to the test modules that depend on them.

Used by scripts/test.ps1 -Tier affected so a one-line edit does not trigger the
whole suite.

The naive "transitive import closure" is useless in this codebase: packages
such as count_and_design.models re-export everything from their __init__, so
every test transitively reaches every module.  Instead each "from X import Y"
is resolved to the module that actually defines Y, and the package hub edge is
dropped once its names resolve.  That keeps the graph honest without turning
every change into a full-suite run.

Output (stdout, JSON):

    {"mode": "files" | "all" | "fast", "targets": [...], "reason": "..."}
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

PACKAGE = "count_and_design"
# A change here can affect any test, so stop guessing and run everything.
ALWAYS_ALL = {
    "tests/conftest.py",
    "tests/support_factories.py",
    "tests/config_fixtures.py",
    "tests/config_fixtures.json",
    "src/count_and_design/resources/defaults.env",
    ".env.example",
    "tests/__init__.py",
    "pyproject.toml",
}
# Above this share of the suite, "affected" is just "everything" with extra
# steps - be honest and run the full tier instead.
MAX_SHARE = 0.7


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    ).stdout


def changed_files(repo: Path) -> list[str]:
    tracked = _git(repo, "diff", "--name-only", "HEAD")
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard")
    paths = {line.strip() for line in (tracked + untracked).splitlines() if line.strip()}
    return sorted(p.replace("\\", "/") for p in paths)


def module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_from(modname: str, is_pkg: bool, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    package = modname if is_pkg else modname.rpartition(".")[0]
    parts = package.split(".") if package else []
    up = node.level - 1
    if up:
        parts = parts[: len(parts) - up]
    base = ".".join(parts)
    if not node.module:
        return base
    return base + "." + node.module if base else node.module


def defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def build_index(repo: Path) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    """(module -> deps, symbol -> defining modules, known modules)"""

    src = repo / "src" / PACKAGE
    files = sorted(p for p in src.rglob("*.py") if "__pycache__" not in p.parts)
    known = {module_name(p.relative_to(repo / "src")) for p in files}

    trees = {module_name(p.relative_to(repo / "src")): parse(p) for p in files}
    symbols: dict[str, set[str]] = {}
    for mod, tree in trees.items():
        if tree is None:
            continue
        for name in defined_names(tree):
            symbols.setdefault(name, set()).add(mod)
    return trees, symbols, known


def imports_of(tree: ast.Module, modname: str, is_pkg: bool,
               symbols: dict[str, set[str]], known: set[str]) -> set[str]:
    """Files a module really depends on, with package hubs resolved away."""

    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known:
                    deps.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(modname, is_pkg, node)
            if not base.startswith(PACKAGE):
                continue
            resolved_any = False
            for alias in node.names:
                if alias.name == "*":
                    continue
                candidate = base + "." + alias.name
                if candidate in known:            # from pkg import submodule
                    deps.add(candidate)
                    resolved_any = True
                    continue
                owners = symbols.get(alias.name)
                if owners:                        # from pkg import SomeClass
                    deps |= owners
                    resolved_any = True
            if not resolved_any and base in known:
                deps.add(base)
    return deps


def closure(seeds: set[str], graph: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(seeds)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(graph.get(node, ()))
    return seen


def test_seeds(repo: Path, symbols: dict[str, set[str]], known: set[str]) -> dict[str, set[str]]:
    seeds: dict[str, set[str]] = {}
    for path in sorted((repo / "tests").glob("test_*.py")):
        tree = parse(path)
        if tree is None:
            continue
        seeds[path.name] = imports_of(tree, "tests." + path.stem, False, symbols, known)
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description="changed sources -> affected tests")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--changed", nargs="*", default=[])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    changed = [p.replace("\\", "/") for p in args.changed] or changed_files(repo)

    if not changed:
        print(json.dumps({"mode": "fast", "targets": [], "reason": "no changes detected"}))
        return 0

    shared = sorted(ALWAYS_ALL & set(changed))
    if shared:
        print(json.dumps({"mode": "all", "targets": [],
                          "reason": "shared config changed: " + ", ".join(shared)}))
        return 0

    trees, symbols, known = build_index(repo)
    graph = {
        mod: imports_of(tree, mod, False, symbols, known)
        for mod, tree in trees.items() if tree is not None
    }

    hubs = [p for p in changed if p.endswith("/__init__.py")]
    if hubs:
        print(json.dumps({"mode": "all", "targets": [],
                          "reason": "package surface changed: " + ", ".join(hubs)}))
        return 0

    hits: dict[str, str] = {}
    for path in changed:
        if (path.startswith("tests/test_") and path.endswith(".py")
                and (repo / path).is_file()):
            hits[Path(path).name] = "changed directly"

    changed_modules = {
        module_name(Path(path).relative_to("src"))
        for path in changed
        if path.startswith("src/" + PACKAGE + "/") and path.endswith(".py")
    }

    seeds = test_seeds(repo, symbols, known)
    total = len(seeds)
    for module in sorted(changed_modules):
        for name, seed_set in seeds.items():
            if name in hits:
                continue
            if module in closure(seed_set, graph):
                hits[name] = module

    if not hits:
        print(json.dumps({"mode": "fast", "targets": [],
                          "reason": "%d changed path(s), none imported by a test" % len(changed)}))
        return 0

    if len(hits) > MAX_SHARE * total:
        print(json.dumps({
            "mode": "all", "targets": [],
            "reason": "%d changed path(s) reach %d/%d test modules - a central change"
                      % (len(changed), len(hits), total),
        }))
        return 0

    # Architecture checks scan source rather than import it; always include them.
    hits["test_config_boundary.py"] = "configuration boundary (always checked)"
    ordered = sorted(hits)
    if args.verbose:
        for name in ordered:
            print("%-52s <- %s" % (name, hits[name]), file=sys.stderr)

    print(json.dumps({
        "mode": "files",
        "targets": ["tests/" + name for name in ordered],
        "reason": "%d changed path(s) -> %d/%d test module(s)" % (len(changed), len(ordered), total),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
