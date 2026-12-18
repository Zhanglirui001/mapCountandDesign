"""Startup installation must remain portable and preserve user-owned skills."""
from __future__ import annotations

import importlib
from pathlib import Path
import shutil
import sys
import tomllib
from unittest.mock import Mock

import pytest

from count_and_design.application import env

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def skill_home(tmp_path, monkeypatch):
    home = tmp_path / "Codex home with spaces"
    monkeypatch.setenv("CODEX_HOME", str(home))
    return home


def test_installs_all_resources_and_preserves_existing_copy(skill_home):
    source = env._codex_review_skill_source()
    target = env.ensure_codex_review_skill()
    assert target == skill_home / "skills" / "count-design-review"
    expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert "SKILL.md" in {str(p) for p in expected}
    assert len(expected) >= 6
    assert {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()} == expected
    (target / "SKILL.md").write_text("user edits", encoding="utf-8")
    assert env.ensure_codex_review_skill() == target
    assert (target / "SKILL.md").read_text(encoding="utf-8") == "user edits"


@pytest.mark.parametrize("home_value", [None, "   "])
def test_default_user_home(tmp_path, monkeypatch, home_value):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    if home_value is None:
        monkeypatch.delenv("CODEX_HOME", raising=False)
    else:
        monkeypatch.setenv("CODEX_HOME", home_value)
    assert env.ensure_codex_review_skill() == tmp_path / ".codex" / "skills" / "count-design-review"


def test_existing_directory_is_untouched_even_without_skill_file(skill_home, monkeypatch):
    target = skill_home / "skills" / "count-design-review"
    target.mkdir(parents=True)
    monkeypatch.setattr(env, "_codex_review_skill_source", Mock(side_effect=AssertionError("must skip")))
    assert env.ensure_codex_review_skill() == target
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("frozen", [False, True])
def test_packaged_resources_resolve_without_checkout(tmp_path, monkeypatch, skill_home, frozen):
    package = tmp_path / "bundle" / "count_and_design"
    target_source = package / "resources" / "codex" / "skills" / "count-design-review"
    shutil.copytree(env._codex_review_skill_source(), target_source)
    monkeypatch.setattr(env, "__file__", str(package / "application" / "env.py"))
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(package.parent), raising=False)
    assert env._codex_review_skill_source() == target_source
    target = env.ensure_codex_review_skill()
    assert (target / "references" / "evidence-review.md").is_file()


def test_failed_copy_is_nonfatal_and_next_launch_can_retry(skill_home, monkeypatch, capsys, caplog):
    original = shutil.copytree

    def fail_after_partial_copy(source, target, *args, **kwargs):
        Path(target).mkdir()
        (Path(target) / "SKILL.md").write_text("incomplete", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", fail_after_partial_copy)
    assert env.ensure_codex_review_skill() is None
    assert list((skill_home / "skills").iterdir()) == []
    assert "startup will continue" in caplog.text
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(shutil, "copytree", original)
    assert env.ensure_codex_review_skill() is not None


def test_unwritable_destination_is_nonfatal(skill_home):
    skill_home.write_text("file blocks directory creation", encoding="utf-8")
    assert env.ensure_codex_review_skill() is None
    assert skill_home.read_text(encoding="utf-8") == "file blocks directory creation"


def test_missing_bundle_is_nonfatal_and_does_not_create_target(skill_home, tmp_path, monkeypatch):
    monkeypatch.setattr(env, "_codex_review_skill_source", lambda: tmp_path / "missing")
    assert env.ensure_codex_review_skill() is None
    assert not skill_home.exists()


def test_concurrent_install_preserves_winner(skill_home, monkeypatch):
    target = skill_home / "skills" / "count-design-review"

    def another_process_wins(staged, destination):
        assert destination == target
        destination.mkdir()
        (destination / "SKILL.md").write_text("other process", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(Path, "rename", another_process_wins)
    assert env.ensure_codex_review_skill() == target
    assert (target / "SKILL.md").read_text(encoding="utf-8") == "other process"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("module_name", ["count_and_design.main", "count_and_design.integration.mcp_server"])
def test_startup_invokes_installer_after_configuration(monkeypatch, module_name):
    from count_and_design.application import config

    module = importlib.import_module(module_name)
    calls = []

    class StartupReached(Exception):
        pass

    def install():
        calls.append("install")
        raise StartupReached

    monkeypatch.setattr(config, "load_configuration", lambda: calls.append("configuration"))
    monkeypatch.setattr(config, "ensure_codex_review_skill", install)
    if module_name == "count_and_design.main":
        monkeypatch.setattr(module, "load_configuration", config.load_configuration)
        monkeypatch.setattr(module, "ensure_codex_review_skill", install)
        monkeypatch.setattr(module, "QApplication", Mock())
        monkeypatch.setattr(module, "_configure_logging", lambda: None)
    with pytest.raises(StartupReached):
        module.main()
    assert calls == ["configuration", "install"]


def test_wheel_and_exe_include_the_complete_skill_directory():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    destination = "count_and_design/resources/codex/skills/count-design-review"
    mapping = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert mapping["integrations/codex/skills/count-design-review"] == destination
    spec = (ROOT / "count_and_design.spec").read_text(encoding="utf-8")
    assert 'str(_spec_dir / "integrations/codex/skills/count-design-review")' in spec
    assert f'"{destination}"' in spec
