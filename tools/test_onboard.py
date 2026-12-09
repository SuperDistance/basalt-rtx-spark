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
    (128, 96, "flash-next", 262144, None, "dynamic"),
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
