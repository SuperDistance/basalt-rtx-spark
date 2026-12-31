"""The Windows Arm64 release's upgrade path: upgrade.py (an earlier install's models and settings into a new one) and
update.py (which release is newer)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent / "release" / "windows-arm64"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


upgrade = load("upgrade")
update = load("update")


def install(d: Path, packs=("a.basalt",), port=8091) -> Path:
    for sub in ("bin", "models", "serve"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for f in ("bin/basalt.exe", "start.cmd", "setup.cmd"):
        (d / f).write_text("x")
    for p in packs:
        (d / "models" / p).write_text("pack " + p)
    cfg = {"version": 2, "models": [{"model": f"models/{packs[0]}"}], "server": {"port": port}}
    (d / "basalt_config.json").write_text(json.dumps(cfg))
    return d


@pytest.fixture
def here(tmp_path, monkeypatch):
    new = tmp_path / "new"
    (new / "models").mkdir(parents=True)
    monkeypatch.setattr(upgrade, "HERE", new)
    monkeypatch.setattr(upgrade, "MODELS", new / "models")
    monkeypatch.setattr(upgrade, "RECORD", tmp_path / "installs.txt")
    return new


def test_an_install_is_found_beside_this_one(here, tmp_path):
    old = install(tmp_path / "basalt-v0.7.2-rtx-spark.2-windows-arm64")
    (tmp_path / "unrelated").mkdir()
    assert upgrade.candidates([]) == [old] or old in upgrade.candidates([])
    assert upgrade.candidates([old]) == [old]


def test_move_renames_the_packs_and_carries_the_settings(here, tmp_path):
    old = install(tmp_path / "old", packs=("a.basalt", "a.basalt.ple"))
    assert upgrade.bring_models(old, link=False, dry=False) == []
    assert sorted(p.name for p in (here / "models").iterdir()) == ["a.basalt", "a.basalt.ple"]
    assert not (old / "models" / "a.basalt").exists()
    upgrade.carry_config(old, dry=False)
    chosen = json.loads((here / "setup.json").read_text())
    assert chosen == {"model": "models/a.basalt", "port": 8091}


def test_share_hard_links_the_packs_and_leaves_the_old_install_whole(here, tmp_path):
    old = install(tmp_path / "old")
    assert upgrade.bring_models(old, link=True, dry=False) == []
    assert (old / "models" / "a.basalt").is_file()
    assert os.stat(here / "models" / "a.basalt").st_nlink == 2


def test_a_different_file_of_the_same_name_is_left_alone(here, tmp_path):
    old = install(tmp_path / "old")
    (here / "models" / "a.basalt").write_text("another, longer pack")
    assert upgrade.bring_models(old, link=False, dry=False) == [old / "models" / "a.basalt"]
    assert (old / "models" / "a.basalt").read_text() == "pack a.basalt"


def test_dry_run_changes_nothing(here, tmp_path):
    old = install(tmp_path / "old")
    upgrade.bring_models(old, link=False, dry=True)
    upgrade.carry_config(old, dry=True)
    assert (old / "models" / "a.basalt").is_file() and not any((here / "models").iterdir())
    assert not (here / "setup.json").exists()


def test_unattended_choice_changes_nothing(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert upgrade.choose("? ", "msl", "m", auto=False) == ""
    assert upgrade.ask("? ", True, auto=False) is False


@pytest.mark.parametrize("a,b", [("v0.8.0-rtx-spark.1", "v0.7.2-rtx-spark.2"), ("v0.8.0-rtx-spark.2", "v0.8.0-rtx-spark.1"),
                                 ("v0.10.0-rtx-spark.1", "v0.9.9-rtx-spark.9")])
def test_newer_tags_order_after_older(a, b):
    assert update.key(a) > update.key(b)


def test_newer_offers_pre_releases_only_when_asked():
    rels = [{"tag": "v0.8.0-rtx-spark.1", "pre": True}, {"tag": "v0.7.2-rtx-spark.2", "pre": False},
            {"tag": "v0.7.2-rtx-spark.1", "pre": False}]
    assert [r["tag"] for r in update.newer(rels, "v0.7.2-rtx-spark.1", False)] == ["v0.7.2-rtx-spark.2"]
    assert [r["tag"] for r in update.newer(rels, "v0.7.2-rtx-spark.1", True)][0] == "v0.8.0-rtx-spark.1"
    assert update.newer(rels, "v0.8.0-rtx-spark.1", True) == []


def test_current_tag_from_the_release_file_or_the_folder_name(tmp_path, monkeypatch):
    d = tmp_path / "basalt-v0.8.0-rtx-spark.1-windows-arm64"
    d.mkdir()
    monkeypatch.setattr(update, "HERE", d)
    assert update.current_tag() == "v0.8.0-rtx-spark.1"
    (d / "release.txt").write_text("v0.8.0-rtx-spark.2\n")
    assert update.current_tag() == "v0.8.0-rtx-spark.2"


def test_import_previous_two_names_without_steering_the_base(here, tmp_path):
    old = install(tmp_path / "old")
    source = old / "basalt_config.json"
    base = {"alias": "work", "model": "models/a.basalt", "max-running": 3}
    previous = dict(base, **{"uncensored-alias": "custom", "control-vector": "v.gguf",
                             "cvec-mode": "project", "control-vector-layer-range": [4, 44]})
    cfg = {"version": 2, "models": [previous], "server": {"port": 8123}}
    source.write_text(json.dumps(cfg))
    upgrade.bring_models(old, link=True, dry=False)
    upgrade.carry_config(old, dry=False)
    migrated = json.loads((here / "basalt_config.json").read_text())
    assert migrated["models"] == [base, {"alias": "custom", "base": "work",
                                         "adapter": {"file": "v.gguf", "mode": "project", "layers": [4, 44]}}]
    assert migrated["server"] == cfg["server"]
    assert upgrade.split_adapters(migrated["models"]) == migrated["models"]
    assert json.loads(source.read_text()) == json.loads((here / "basalt_config.json.previous").read_text()) == cfg


def test_import_parallel_preserves_slots_and_original_settings(here, tmp_path):
    old = install(tmp_path / "old")
    src, dst = old / "basalt_config.json", here / "basalt_config.json"
    model = {"model": "models/a.basalt", "alias": "flash-next", "kv": "int8", "parallel": 4,
             "max-context": 262144, "gpu": "0", "vision": "dynamic"}
    config = {"version": 2, "models": [model], "engine": {"spec": 8}, "server": {"port": 8080}}
    src.write_text(json.dumps(config))
    original = src.read_bytes()
    dst.write_text("release")
    upgrade.bring_models(old, link=True, dry=False)
    upgrade.carry_config(old, dry=True)
    assert dst.read_text() == "release"
    assert not (here / "basalt_config.json.previous").exists()
    upgrade.carry_config(old, dry=False)
    model["max-running"] = model.pop("parallel")
    assert json.loads(dst.read_text()) == config
    assert (here / "basalt_config.json.previous").read_bytes() == src.read_bytes() == original
    assert (here / "basalt_config.json.release").read_text() == "release"


def test_import_parallel_keeps_shared_defaults_and_explicit_overrides(here, tmp_path):
    old = install(tmp_path / "old")
    config = {"version": 2, "engine": {"--parallel": 3, "kv": "int8"}, "server": {"port": 8080},
              "models": [{"model": "models/a.basalt", "alias": "work", "parallel": 1,
                          "uncensored-alias": "custom", "control-vector": "v.gguf", "cvec-mode": "project"},
                         {"model": "b.basalt", "parallel": 4, "max_running": 2},
                         {"model": "c.basalt"}]}
    (old / "basalt_config.json").write_text(json.dumps(config))
    upgrade.bring_models(old, link=True, dry=False)
    upgrade.carry_config(old, dry=False)
    migrated = json.loads((here / "basalt_config.json").read_text())
    assert migrated["engine"] == {"max-running": 3, "kv": "int8"}
    assert migrated["models"] == [
        {"model": "models/a.basalt", "alias": "work", "max-running": 1},
        {"alias": "custom", "base": "work", "adapter": {"file": "v.gguf", "mode": "project"}},
        {"model": "b.basalt", "max_running": 2},
        {"model": "c.basalt"},
    ]


def test_nested_install_is_never_a_cleanup_candidate(here, tmp_path, monkeypatch):
    old = install(tmp_path / "old")
    monkeypatch.setattr(upgrade, "HERE", install(old / "new"))
    assert upgrade.candidates([old]) == []


def test_upgrade_dry_run_does_not_create_models(here, tmp_path, monkeypatch):
    dest = here / "empty"
    monkeypatch.setattr(upgrade, "MODELS", dest)
    assert upgrade.main(["--dry-run", "--from", str(tmp_path / "missing")]) == 0
    assert not dest.exists() and not upgrade.RECORD.exists()


@pytest.mark.parametrize("contents", ["{", "[]", '{"models": [null]}', '{"models": [], "server": null}'])
def test_bad_settings_leave_old_install_intact(here, tmp_path, monkeypatch, contents):
    old = install(tmp_path / "old")
    (old / "basalt_config.json").write_text(contents)
    monkeypatch.setattr(upgrade, "servers_in", lambda path: [])
    monkeypatch.setattr(upgrade, "tasks_in", lambda path: [])
    monkeypatch.setattr(upgrade, "delete_install", lambda *args: pytest.fail("unsafe cleanup"))
    assert upgrade.main(["--yes", "--from", str(old)]) == 0
    assert (old / "basalt_config.json").read_text() == contents
    assert (old / "models" / "a.basalt").is_file()


def test_failed_repoint_keeps_the_task_target(here, tmp_path, monkeypatch):
    old = install(tmp_path / "old")
    monkeypatch.setattr(upgrade, "servers_in", lambda path: [])
    monkeypatch.setattr(upgrade, "tasks_in", lambda path: [("old service", "")])
    monkeypatch.setattr(upgrade, "repoint_task", lambda *args: False)
    monkeypatch.setattr(upgrade, "delete_install", lambda *args: pytest.fail("unsafe cleanup"))
    assert upgrade.main(["--yes", "--from", str(old)]) == 0
    assert (old / "start.cmd").exists()
