"""The Windows Arm64 release's first-run setup (tools/release/windows-arm64/onboard.py): which model, quant and
config each machine size gets."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent / "release" / "windows-arm64" / "onboard.py"
spec = importlib.util.spec_from_file_location("onboard", SRC)
onboard = importlib.util.module_from_spec(spec)
sys.modules["onboard"] = onboard   # dataclasses look the module up by name
spec.loader.exec_module(onboard)


def machine(total, gpu):
    return onboard.Machine(installed_gib=total, host_gib=total - gpu, gpu_name="NVIDIA RTX Spark N1X", gpu_gib=gpu,
                           free_disk_gib=500)


@pytest.mark.parametrize("total,gpu,first,ctx,budget,vision", [
    (128, 64, "flash-next", 262144, None, "dynamic"),
    (128, 96, "flash-next", 262144, 1, "dynamic"),   # every expert on the GPU: the pinned copy capped
    (64, 32, "qwen4-35b-a3b", 262144, None, "dynamic"),
    (48, 24, "qwen4-35b-a3b", 65536, None, "dynamic"),
    (32, 16, "qwen4-35b-a3b", 65536, 6, None),
])
def test_recommendation_by_size(total, gpu, first, ctx, budget, vision):
    options, _ = onboard.recommend(machine(total, gpu))
    assert len(options) == 2 and options[0].key == first
    assert {o.key for o in options} == {"flash-next", "qwen4-35b-a3b"}
    entry = onboard.config_for(options[0], 8080)["models"][0]
    assert entry["max-context"] == ctx
    assert entry.get("resident-budget-gib") == budget
    assert entry.get("vision") == vision
    assert entry["kv"] == "int8" and entry["max-running"] == 4


@pytest.mark.parametrize("total,gpu,where", [(128, 96, "vram"), (128, 80, "vram"), (128, 64, "vram"), (64, 32, "ram"),
                                             (48, 24, None), (32, 16, None)])
def test_a3b_puts_its_ngram_table_on_the_gpu_or_in_ram_where_there_is_room(total, gpu, where):
    options, _ = onboard.recommend(machine(total, gpu))
    a3b = next(o for o in options if o.key == "qwen4-35b-a3b")
    fn = next(o for o in options if o.key == "flash-next")
    assert a3b.entry.get("ple-io") == where
    assert "ple-io" not in fn.entry   # the engine chooses at load time


@pytest.mark.parametrize("total,gpu,fn_cap,a3b_cap", [(128, 96, 1, 1), (128, 80, None, 1), (128, 64, None, 1),
                                                     (64, 32, None, None), (48, 24, None, None), (32, 16, None, 6)])
def test_pinned_copy_capped_only_where_every_expert_fits_on_the_gpu(total, gpu, fn_cap, a3b_cap):
    options, _ = onboard.recommend(machine(total, gpu))
    by = {o.key: o.entry.get("resident-budget-gib") for o in options}
    assert by == {"flash-next": fn_cap, "qwen4-35b-a3b": a3b_cap}


def test_moving_the_table_to_the_gpu_rechecks_the_cap(monkeypatch):
    m = machine(64, 40)   # every expert fits beside the table only without it: capped with the table on the SSD
    a3b = next(o for o in onboard.recommend(m)[0] if o.key == "qwen4-35b-a3b")
    assert "ple-io" not in a3b.entry and a3b.entry.get("resident-budget-gib") == 1
    answers = iter(["", "", "vram", "", "", ""])
    monkeypatch.setattr(onboard, "ask", lambda prompt, default, auto: next(answers, "") or default)
    onboard.customize(a3b, m, 8080, auto=False)
    assert a3b.entry["ple-io"] == "vram" and "resident-budget-gib" not in a3b.entry


def test_settings_say_the_capped_copy_is_a_copy():
    fn = onboard.recommend(machine(128, 96))[0][0]
    rows = dict(onboard.settings(fn, 8080))
    assert rows["Experts in RAM"] == "a 1 GiB copy: every expert is on the GPU"


def test_ple_choices_offer_only_what_fits():
    a3b = onboard.a3b()
    assert list(onboard.ple_choices(a3b, machine(128, 96))) == ["auto", "vram", "ram", "direct"]
    assert list(onboard.ple_choices(a3b, machine(32, 16))) == ["auto", "direct"]
    assert "vram" not in onboard.ple_choices(onboard.flash_next(), machine(128, 96))


@pytest.mark.parametrize("choice", ["auto", "direct", "ram"])
def test_table_choice_distinguishes_direct_from_auto(monkeypatch, choice):
    machine_size = machine(128, 80)
    c = onboard.flash_next()
    assert "auto" in dict(onboard.settings(c, 8080))["n-gram table"]
    answers = iter(["", "", choice])
    monkeypatch.setattr(onboard, "ask", lambda prompt, default, auto: next(answers, "") or default)
    onboard.customize(c, machine_size, 8080, auto=False)
    model = onboard.config_for(c, 8080)["models"][0]
    assert model.get("ple-io") == (None if choice == "auto" else choice)
    table = dict(onboard.settings(c, 8080))["n-gram table"]
    assert {"auto": "auto", "direct": "SSD", "ram": "RAM"}[choice] in table


def test_config_shape():
    fn = onboard.recommend(machine(128, 64))[0][0]
    cfg = onboard.config_for(fn, 8081)
    assert cfg["version"] == 2 and cfg["server"] == {"port": 8081} and cfg["engine"] == {"spec": 8}
    assert cfg["models"][0]["model"] == "models/Qwen3.8-FN-UD-IQ3_XXS.basalt"
    a3b = onboard.config_for(onboard.a3b(), 8080)
    assert "engine" not in a3b and a3b["models"][0]["alias"] == "qwen4-35b-a3b"


def test_shipped_config_is_the_128_gb_recommendation():
    shipped = json.loads((SRC.parent / "basalt_config.json").read_text(encoding="utf-8"))
    fn = onboard.recommend(machine(128, 64))[0][0]
    assert onboard.config_for(fn, 8080) == shipped


def test_check_reports_a_missing_pack(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onboard, "HERE", tmp_path)
    monkeypatch.setattr(onboard, "CONFIG", tmp_path / "basalt_config.json")
    (tmp_path / "basalt_config.json").write_text(json.dumps(onboard.config_for(onboard.a3b(), 8080)), encoding="utf-8")
    assert onboard.check() == 1
    assert "Qwen4-35B-A3B-NVFP4.basalt" in capsys.readouterr().out
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"")
    assert onboard.check() == 0


def test_each_model_has_the_uncensored_name_and_its_vector():
    for choice, layers in ((onboard.flash_next(), [4, 44]), (onboard.a3b(), [1, 39])):
        entry, view = onboard.config_for(choice, 8080)["models"]
        assert "adapter" not in entry and "uncensored-alias" not in entry
        assert view["base"] == entry["alias"] and view["alias"] == choice.alias + "-uncensored"
        adapter = view["adapter"]
        assert adapter["layers"] == layers and adapter["mode"] == "project"
        assert (SRC.parent.parent.parent.parent / adapter["file"]).is_file()
        choice.adapter.clear()
        assert onboard.config_for(choice, 8080)["models"] == [entry]


def test_info_names_the_uncensored_alias(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onboard, "CONFIG", tmp_path / "basalt_config.json")
    for choice, third in ((onboard.flash_next(), "flash-next-uncensored"), (onboard.a3b(), "qwen4-35b-a3b-uncensored")):
        (tmp_path / "basalt_config.json").write_text(json.dumps(onboard.config_for(choice, 8080)), encoding="utf-8")
        assert onboard.info() == 0
        assert capsys.readouterr().out.split() == [choice.alias, "8080", third]
