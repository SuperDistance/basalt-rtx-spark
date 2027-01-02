"""The Windows Arm64 release's upgrade path: upgrade.py (an earlier install's models and settings into a new one) and
update.py (release selection, download and setup)."""
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import zipfile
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


@pytest.fixture
def release_download(tmp_path, monkeypatch):
    here = tmp_path / "previous version"
    here.mkdir()
    (here / "release.txt").write_text("v0.8.0-rtx-spark.2")
    monkeypatch.setattr(update, "HERE", here)
    monkeypatch.setattr(update, "NEXT", here / "update-next.txt")
    tag = "v0.12.0-rtx-spark.1"
    dest = tmp_path / f"basalt-{tag}-windows-arm64"
    archive = tmp_path / (dest.name + ".zip")
    rel = {"name": archive.name, "title": tag, "tag": tag, "pre": False, "zip": "https://example.org/z",
           "sha": "https://example.org/sum"}
    monkeypatch.setattr(update, "releases", lambda: [rel])

    def assets(*, marker=tag, setup=True, checksum=None, extra=False):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as z:
            z.writestr(dest.name + "/release.txt", marker + "\n")
            if setup:
                z.writestr(dest.name + "/setup.cmd", "@echo off")
            if extra:
                z.writestr("unexpected.txt", "another root")
        data = payload.getvalue()
        digest = hashlib.sha256(data).hexdigest() if checksum is None else checksum
        monkeypatch.setattr(update, "download", lambda url, path: path.write_bytes(data))
        monkeypatch.setattr(update.urllib.request, "urlopen",
                            lambda *a, **kw: io.BytesIO(f"{digest}  {archive.name}\n".encode()))

    assets()
    return dest, archive, rel, assets


def test_check_leaves_pending_setup_alone(release_download):
    update.NEXT.write_text("pending")
    assert update.main(["--check"]) == 0
    assert update.NEXT.read_text() == "pending"


def test_install_leaves_an_existing_download_alone(release_download):
    dest, archive, _, _ = release_download
    archive.write_bytes(b"earlier download")
    assert update.main(["--yes"]) == 0
    assert (dest / "setup.cmd").is_file()
    assert (update.HERE / update.NEXT.read_text().strip()).resolve() == dest.resolve()
    assert update.NEXT.read_text().isascii()
    assert archive.read_bytes() == b"earlier download"
    assert set(dest.parent.iterdir()) == {dest, archive, update.HERE}


@pytest.mark.parametrize("problem", ["missing sum", "bad sum", "missing setup", "different release", "empty sum", "extra root"])
def test_invalid_download_leaves_no_install_or_handoff(release_download, problem):
    dest, archive, rel, assets = release_download
    if problem == "missing sum":
        rel["sha"] = ""
    elif problem == "bad sum":
        assets(checksum="0" * 64)
    elif problem == "missing setup":
        assets(setup=False)
    elif problem == "extra root":
        assets(extra=True)
    elif problem == "different release":
        assets(marker="v0.7.2-rtx-spark.2")
    else:
        assets(checksum="")
    assert update.main(["--yes"]) == 1
    assert not update.NEXT.exists()
    assert set(dest.parent.iterdir()) == {update.HERE}


def test_existing_folder_is_never_marked_for_automatic_setup(release_download):
    dest, archive, _, _ = release_download
    dest.mkdir()
    (dest / "setup.cmd").write_text("an earlier install")
    assert update.main(["--yes"]) == 0
    assert (dest / "setup.cmd").read_text() == "an earlier install"
    assert not update.NEXT.exists()


def test_unattended_update_requires_opt_in_for_a_pre_release(release_download):
    dest, _, rel, _ = release_download
    rel["pre"] = True
    assert update.main(["--yes"]) == 0
    assert not dest.exists()
    assert not update.NEXT.exists()
    assert update.main(["--yes", "--pre"]) == 0
    assert (dest / "setup.cmd").is_file()


def test_check_and_unattended_update_use_the_same_order(release_download, monkeypatch, capsys):
    dest, _, rel, _ = release_download
    rel["pre"] = True
    stable = dict(rel, pre=False, tag="v0.9.0-rtx-spark.1")
    monkeypatch.setattr(update, "releases", lambda: [rel, stable])
    assert update.main(["--pre", "--check"]) == 0
    assert "Newer: " + rel["tag"] in capsys.readouterr().out
    assert update.main(["--pre", "--yes"]) == 0
    assert (dest / "setup.cmd").is_file()


@pytest.mark.skipif(os.name != "nt", reason="uses the Windows release launcher")
def test_launcher_queries_return_status_without_consuming_setup(tmp_path):
    # Use the test interpreter and an offline stand-in so the launcher sees both outcomes.
    launcher = (HERE / "update.cmd").read_text(encoding="utf-8")
    launcher = launcher.replace(r".venv\Scripts\python.exe", "%TEST_PYTHON%")
    (tmp_path / "update.cmd").write_text(launcher, encoding="utf-8")
    (tmp_path / "update.py").write_text('import sys\nsys.exit(int("--pre" not in sys.argv))\n')
    pending = tmp_path / "update-next.txt"
    pending.write_text("pending")
    for args, status in [("--pre --check", 0), ("--check", 1)]:
        result = subprocess.run([os.environ["COMSPEC"], "/d", "/c", f"call update.cmd {args}"], cwd=tmp_path,
                                env={**os.environ, "TEST_PYTHON": sys.executable}, stdin=subprocess.DEVNULL, timeout=30)
        assert result.returncode == status
        assert pending.read_text() == "pending"


def test_moved_pack_and_vector_with_absolute_paths_follow_the_files(here, tmp_path):
    old = install(tmp_path / "old", packs=("a.basalt", "custom.gguf"))
    src = old / "basalt_config.json"
    cfg = json.loads(src.read_text())
    cfg["models"][0]["model"] = str(old / "models" / "a.basalt")
    cfg["models"].append({"alias": "style", "base": "a",
                          "adapter": {"file": str(old / "models" / "custom.gguf"), "mode": "project"}})
    src.write_text(json.dumps(cfg))
    assert upgrade.bring_models(old, link=False, dry=False) == []
    upgrade.carry_config(old, dry=False)
    model, style = json.loads((here / "basalt_config.json").read_text())["models"]
    assert (here / model["model"]).resolve() == here / "models" / "a.basalt"
    assert (here / style["adapter"]["file"]).resolve() == here / "models" / "custom.gguf"
    assert json.loads((here / "basalt_config.json.previous").read_text()) == cfg


def test_same_name_and_size_do_not_redirect_imported_settings_to_another_pack(here, tmp_path):
    old = install(tmp_path / "old")
    target = here / "models" / "a.basalt"
    target.write_text("pack b.basalt")
    assert upgrade.bring_models(old, link=False, dry=False) == [old / "models" / "a.basalt"]
    upgrade.carry_config(old, dry=False)
    model = json.loads((here / "basalt_config.json").read_text())["models"][0]["model"]
    assert (here / model).read_text() == "pack a.basalt"
    assert target.read_text() == "pack b.basalt"


@pytest.mark.parametrize("asset", ["local.basalt", "vector.gguf"])
def test_referenced_file_outside_models_preserves_the_earlier_folder(here, tmp_path, monkeypatch, asset):
    old = install(tmp_path / "old")
    (old / asset).write_text("custom file")
    src = old / "basalt_config.json"
    cfg = json.loads(src.read_text())
    if asset.endswith(".basalt"):
        cfg["models"][0]["model"] = asset
    else:
        cfg["models"][0].update({"alias": "a", "uncensored-alias": "b", "control-vector": asset,
                                 "cvec-mode": "project"})
    src.write_text(json.dumps(cfg))
    monkeypatch.setattr(upgrade, "servers_in", lambda path: [])
    monkeypatch.setattr(upgrade, "tasks_in", lambda path: [])
    monkeypatch.setattr(upgrade, "delete_install", lambda *args: pytest.fail("still in use"))
    assert upgrade.main(["--yes", "--from", str(old)]) == 0
    migrated = json.loads((here / "basalt_config.json").read_text())["models"]
    file = migrated[0]["model"] if len(migrated) == 1 else migrated[1]["adapter"]["file"]
    assert (here / file).samefile(old / asset)


def test_pack_sharing_and_bundled_vector_keep_relative_paths(here, tmp_path):
    old = install(tmp_path / "old")
    path = "data/control-vectors/projection.gguf"
    for d in (old, here):
        (d / path).parent.mkdir(parents=True)
        (d / path).write_text(d.name)
    src = old / "basalt_config.json"
    cfg = json.loads(src.read_text())
    cfg["models"][0].update({"alias": "a", "uncensored-alias": "b", "control-vector": path,
                             "cvec-mode": "project"})
    src.write_text(json.dumps(cfg))
    assert upgrade.bring_models(old, link=True, dry=False) == []
    assert upgrade.carry_config(old, dry=False) is None
    model, style = json.loads((here / "basalt_config.json").read_text())["models"]
    assert model["model"] == "models/a.basalt"
    assert style["adapter"]["file"] == path
    assert (here / model["model"]).samefile(old / model["model"])
