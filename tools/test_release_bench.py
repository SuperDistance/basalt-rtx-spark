"""Power labels in the Windows Arm64 release's community benchmark."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

path = Path(__file__).resolve().parent / "release" / "windows-arm64" / "bench.py"
spec = importlib.util.spec_from_file_location("release_bench", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_skip_incomplete_gpu_records(tmp_path):
    log = tmp_path / "gpu.csv"
    good = [f"t, P0, {w}, 2000, 70.5, 50" for w in range(31, 51)]
    bad = ["t, P0, 99, N/A, 71, 90", "t, P0, 98, 2100, N/A, 90", "t, P8, 2, 250, 40, 49",
           "t, P4, nan, 2034, 70, 99", "t, P4, 0, 2034, 70, 99"]
    log.write_text("\n".join(good + bad), encoding="utf-8")
    assert bench.gpu_summary(log) == {
        "samples": 20, "power_median_w": 40.5, "power_p95_w": 49.0,
        "sm_mhz_median": 2000, "temp_max_c": 70.5, "pstates": "P0 20",
    }


@pytest.mark.parametrize("samples, prior", [(4, 0), (0, 55), (6, 0), (6, 55)])
def test_local_row_needs_measured_power(tmp_path, monkeypatch, samples, prior):
    class Monitor:
        def __init__(self, _args, *, stdout, stderr):
            stdout.write("t, P0, 63.1, 2000, 70, 90\n" * samples)

        def terminate(self):
            pass

        def wait(self, timeout):
            return 0

    def native(args, cwd):
        out = Path(args[args.index("--community-dir") + 1]) / "runs" / "model"
        out.mkdir(parents=True)
        (out / "row.json").write_text(json.dumps({"gpus": [{"power_w": 60}]}), encoding="utf-8")
        return 0

    settings = tmp_path / "settings.json"
    results = tmp_path / "results"
    original = {"submitter": "test"}
    if prior:
        original["power_label_w"] = prior
    settings.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(bench, "CONFIG", tmp_path / "config.json")
    monkeypatch.setattr(bench, "BENCH", Path(__file__))
    monkeypatch.setattr(bench, "SETTINGS", settings)
    monkeypatch.setattr(bench, "RESULTS", results)
    monkeypatch.setattr(bench, "pick_model", lambda _: Path("test.basalt"))
    monkeypatch.setattr(bench, "facts", lambda: dict(laptop="test", share_gb=80, driver="", build=0, power="AC", mode=""))
    monkeypatch.setattr(bench, "wait_for_free_gpu", lambda _: None)
    monkeypatch.setattr(bench, "keep_awake", lambda _: None)
    monkeypatch.setattr(bench, "to_clipboard", lambda _: pytest.fail("local run wrote the clipboard"))
    monkeypatch.setattr(bench.webbrowser, "open", lambda _: pytest.fail("local run opened a page"))
    monkeypatch.setattr(bench.subprocess, "Popen", Monitor)
    monkeypatch.setattr(bench.subprocess, "call", native)
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **_: None, raising=False)
    code = bench.main(["--no-open"])
    saved = list(results.glob("*.json"))
    setting = json.loads(settings.read_text(encoding="utf-8"))
    if samples < 5:
        assert code != 0 and not saved
        assert setting == original
    else:
        assert code == 0 and len(saved) == 1
        run = json.loads(saved[0].read_text(encoding="utf-8"))
        assert setting["power_label_w"] == run["row"]["gpus"][0]["power_w"] == (prior or 65)
        assert run["gpu"]["power_p95_w"] == 63.1
        assert "63.1 W" in run["row"]["notes"]
