"""The community benchmark of this install's model, ready to post: bench.cmd runs it.

It runs `basalt-bench --community` on the pack basalt_config.json names (the decode fixtures and a 16K and a 64K prompt
read, each in a fresh engine, about ten minutes), logs the GPU's power and clock beside it, and writes the row to
bench-results\\. Then it copies the row to the clipboard and opens a new post in the repository's Benchmarks discussion
with the row and this laptop's facts filled in; nothing is posted until you press "Start discussion" there.

    python bench.py               ask for the name to show (once), run, open the post
    python bench.py --no-open     run and save, open nothing
    python bench.py --model N     the Nth model of basalt_config.json (default: the first)
    python bench.py --print-post FILE.json   rebuild the post for a saved row and open it

The row records no user or host name. The laptop's maker and model, its GPU share, driver and Windows build, and whether
it ran plugged in go into the post (and the row's notes), where you can edit them before posting.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "basalt_config.json"
SETTINGS = HERE / "bench-settings.json"
RESULTS = HERE / "bench-results"
BENCH = HERE / "bin" / "basalt-bench.exe"
REPO = "SuperDistance/basalt-rtx-spark"
NEW_POST = f"https://github.com/{REPO}/discussions/new"
GUIDE = f"https://github.com/{REPO}/blob/main/docs/community.md"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
MAX_URL = 7000
# Windows' power mode overlays (Settings > System > Power), by GUID
POWER_MODES = {
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
    "00000000-0000-0000-0000-000000000000": "Balanced",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "Balanced",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
}


def ask(prompt: str, default: str = "") -> str:
    try:
        got = input(prompt).strip()
    except EOFError:
        print()
        got = ""
    return got or default


def load(path: Path) -> dict:
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def run(cmd: list[str], timeout: float = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def smi(fields: str) -> list[str]:
    out = run(["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    return [x.strip() for x in out.split(",")] if out else []


def laptop() -> str:
    out = run(["powershell", "-NoProfile", "-Command",
               "$c = Get-CimInstance Win32_ComputerSystem; $c.Manufacturer + '|' + $c.Model"])
    maker, _, model = out.partition("|")
    maker = re.sub(r"\b(Inc|Co|Ltd|Corporation|Corp|Limited)\b\.?", "", maker).strip(" ,.")
    text = f"{maker} {model}".strip() if model.lower().find(maker.lower()) < 0 else model.strip()
    return re.sub(r"\s+", " ", text)


def power_source() -> str:
    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                    ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    s = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return ""
    return {0: "Battery", 1: "Plugged in"}.get(s.ac, "")


def power_mode(on_battery: bool) -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes") as k:
            guid, _ = winreg.QueryValueEx(k, "ActiveOverlayDcPowerScheme" if on_battery else "ActiveOverlayAcPowerScheme")
        return POWER_MODES.get(str(guid).lower(), "")
    except OSError:
        return ""


def keep_awake(on: bool) -> None:
    """Keep the system and the display on while the GPU is loaded (a display going to sleep mid-run can stop the run)."""
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except (AttributeError, OSError):
        pass


def pick_model(index: int) -> Path:
    cfg = load(CONFIG)
    models = [m for m in cfg.get("models", []) if isinstance(m, dict) and m.get("model")]
    if not models:
        raise SystemExit("basalt_config.json names no model: run setup.cmd first.")
    if not 1 <= index <= len(models):
        raise SystemExit(f"basalt_config.json has {len(models)} model(s); --model takes 1 to {len(models)}.")
    pack = (HERE / models[index - 1]["model"]).resolve()
    if not pack.is_file():
        raise SystemExit(f"The model pack is missing: {pack}\nRun start.cmd --setup to download it.")
    return pack


def wait_for_free_gpu(port: int) -> None:
    while port_busy(port):
        print(f"\nA server is running on port {port}. The benchmark needs the GPU to itself: stop the server (Ctrl+C in its")
        if ask("window), then press Enter here (q to quit): ").lower() == "q":
            raise SystemExit(1)
    used = smi("memory.used,memory.total")
    if len(used) == 2 and used[0].isdigit() and int(used[0]) > 6 * 1024:
        print(f"\nOther programs hold {int(used[0]) / 1024:.1f} GiB of the GPU's {int(used[1]) / 1024:.0f} GiB "
              "(another server, a game?). The run needs the whole pack on the GPU and may refuse to write a row.")
        if ask("Continue anyway? [y/N] ").lower() not in ("y", "yes"):
            raise SystemExit(1)


def submitter(settings: dict) -> str:
    name = settings.get("submitter", "")
    if NAME_RE.fullmatch(name):
        print(f"Name shown in the table: {name} (change it in {SETTINGS.name})")
        return name
    print("\nThe name shown with your run in the community table: your GitHub user name is best.")
    while True:
        name = ask("Name (letters, digits, - _ . ; up to 40): ")
        if NAME_RE.fullmatch(name):
            settings["submitter"] = name
            SETTINGS.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            return name
        print("  One word, no spaces, please.")


def gpu_summary(log: Path) -> dict:
    """Median and 95th-percentile GPU power, median SM clock and the highest temperature over the samples with the GPU
    at least half busy."""
    power, clock, temp, states = [], [], [], {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue
        try:
            watts, mhz, degrees, util = map(float, f[2:6])
        except ValueError:
            continue
        if not (50 <= util <= 100 and 0 < watts < math.inf and 0 < mhz < math.inf and math.isfinite(degrees)):
            continue
        power.append(watts)
        clock.append(mhz)
        temp.append(degrees)
        states[f[1]] = states.get(f[1], 0) + 1
    if len(power) < 5:
        return {}
    power.sort()
    return {"samples": len(power), "power_median_w": statistics.median(power),
            "power_p95_w": power[math.ceil(0.95 * len(power)) - 1],
            "sm_mhz_median": statistics.median(clock), "temp_max_c": max(temp),
            "pstates": ", ".join(f"{k} {v}" for k, v in sorted(states.items()))}


def clean(text: str) -> str:
    """Text the community checker accepts in a row: no markup characters, nothing that reads as a link or address."""
    text = re.sub(r"[<>`\\@]|//", " ", text)
    text = re.sub(r"\b([A-Za-z0-9-]+)\.(com|net|org|io|dev|ai|app|xyz|co|me|gg|ly|sh|to|cc|info)\b", r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def facts() -> dict:
    src = power_source()
    total = smi("memory.total,driver_version")
    return {
        "laptop": clean(laptop()),
        "share_gb": round(int(total[0]) / 1024) if total and total[0].isdigit() else 0,
        "driver": total[1] if len(total) > 1 else "",
        "build": str(sys.getwindowsversion().build),
        "power": src,
        "mode": power_mode(src == "Battery"),
    }


def notes_for(f: dict, power_label: int, p95: float) -> str:
    parts = [f"Busy GPU p95 {p95:.1f} W, setup label {power_label} W", f["laptop"], f"GPU share {f['share_gb']} GB" if f["share_gb"] else "",
             f"driver {f['driver']}" if f["driver"] else "", f"Windows build {f['build']}",
             ", ".join(x for x in (f["power"], f["mode"]) if x)]
    text = clean("; ".join(p for p in parts if p))
    return text[:200].rstrip(" ;,")


def post_url(row: dict, f: dict, gpu: dict) -> tuple[str, bool]:
    """The new-post page with the form filled in, and whether the row fit in the address."""
    ram = row.get("ram_gib", 0)
    memory = min((32, 64, 128), key=lambda m: abs(m - ram)) if ram else 0
    gpu_line = (f"GPU while at least half busy: median {gpu['power_median_w']:.1f} W, 95th percentile {gpu['power_p95_w']:.1f} W, "
                f"median SM clock {gpu['sm_mhz_median']:.0f} MHz, at most {gpu['temp_max_c']:.0f} C over {gpu['samples']} "
                f"one-second samples (P-states: {gpu['pstates']}). Measured with bench.cmd.") if gpu else "Measured with bench.cmd."
    title = f"N1X {memory or round(ram)} GB, {row.get('model', '')} {row.get('quant', '')}".strip()
    fields = {"category": "benchmarks", "title": title, "laptop": f["laptop"],
              "split": f"{f['share_gb']} GB" if f["share_gb"] else "", "power": f["power"],
              "profile": f["mode"], "notes": gpu_line}
    if memory:
        fields["memory"] = f"{memory} GB"
    with_row = {**fields, "run": json.dumps(row, indent=2)}
    url = NEW_POST + "?" + urllib.parse.urlencode(with_row, quote_via=urllib.parse.quote)
    if len(url) <= MAX_URL:
        return url, True
    return NEW_POST + "?" + urllib.parse.urlencode(fields, quote_via=urllib.parse.quote), False


def to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["clip"], input=b"\xff\xfe" + text.encode("utf-16-le"), check=True, timeout=10)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def share(row: dict, f: dict, gpu: dict, open_page: bool) -> None:
    text = json.dumps(row, indent=2)
    print("\n" + "=" * 24 + " RESULT " + "=" * 24)
    print(text)
    print("=" * 22 + " END RESULT " + "=" * 22)
    print(f"\n  prompt read  16K {row.get('prefill_16k_tps', 0):,.0f} tok/s   64K {row.get('prefill_64k_tps', 0):,.0f} tok/s")
    print(f"  decode       {row.get('decode_tps', 0):.1f} tok/s (chat {row.get('decode_conv_tps', 0):.1f}, "
          f"structured {row.get('decode_struct_tps', 0):.1f}, prose {row.get('decode_prose_tps', 0):.1f})")
    if not open_page:
        print(f"\nTo share it, open {NEW_POST}?category=benchmarks and paste the result under Result.")
        return
    copied = to_clipboard(text)
    url, has_row = post_url(row, f, gpu)
    print("\nOpening a new post in the Benchmarks discussion with the result filled in. Check it, then press")
    print("\"Start discussion\" (you need a GitHub account). A bot replies within a minute or two.")
    if not has_row:
        print("The result is too long for the address: paste it under Result" + (" (it is on the clipboard)." if copied else "."))
    elif copied:
        print("The result is also on the clipboard, in case the page does not fill it in.")
    webbrowser.open(url)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The community benchmark of this install's model, ready to post.")
    ap.add_argument("--no-open", action="store_true", help="run and save the result; open no page")
    ap.add_argument("--model", type=int, default=1, help="the Nth model in basalt_config.json (default 1)")
    ap.add_argument("--print-post", metavar="FILE", help="open the post for a row saved in bench-results")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)   # in order with the bench's own lines, which it writes straight to the console
    settings = load(SETTINGS)

    if a.print_post:
        saved = load(Path(a.print_post))
        share(saved.get("row", saved), saved.get("facts") or facts(), saved.get("gpu", {}), not a.no_open)
        return 0

    if not BENCH.is_file():
        raise SystemExit(f"{BENCH} is missing: this release has no basalt-bench.")
    pack = pick_model(a.model)
    port = int(load(CONFIG).get("server", {}).get("port", 8080) or 8080)
    print(f"Community benchmark of {pack.name}: the decode fixtures and a 16K and a 64K prompt read, each in a fresh")
    print("engine. About ten minutes; keep the laptop plugged in and leave it alone while it runs.")
    print(f"What it measures and how the table compares runs: {GUIDE}")
    wait_for_free_gpu(port)
    name = submitter(settings)
    f = facts()
    if f["power"] == "Battery":
        print("\nThe laptop is on battery: the GPU gets less power, so the numbers will be lower than plugged in.")
    label = int(settings.get("power_label_w", 0) or 0)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    RESULTS.mkdir(exist_ok=True)
    out_dir = RESULTS / f"{stamp}-community"
    gpu_log = RESULTS / f"{stamp}.gpu.csv"
    print(f"\nRunning; the log and the result go to {RESULTS}\n")
    keep_awake(True)
    with gpu_log.open("w", encoding="utf-8") as fh:
        logger = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,pstate,power.draw,clocks.sm,temperature.gpu,"
                                   "utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"], stdout=fh,
                                  stderr=subprocess.DEVNULL)
        try:
            started = time.time()
            # The native preset requires a positive label before the first sample on an integrated GPU.
            # Mark its intermediate row until we have the actual measurements for the discussion.
            code = subprocess.call([str(BENCH), "--community", "--model", str(pack), "--submitter", name,
                                    "--power-label", str(label or 60), "--community-dir", str(out_dir),
                                    "--notes", "Intermediate row only. Power label pending bench.cmd telemetry."], cwd=str(HERE))
        finally:
            keep_awake(False)
            logger.terminate()
            logger.wait(timeout=10)
    rows = sorted(out_dir.glob("runs/*/*.json"))
    if code != 0 or not rows:
        print(f"\nThe benchmark did not write a row (exit code {code}); its messages above say why.")
        print(f"You can still post what it printed: {NEW_POST}?category=benchmarks")
        return 1
    row = load(rows[-1])
    gpu = gpu_summary(gpu_log)
    if not gpu:
        print(f"\nFewer than five valid busy GPU samples in {gpu_log}. Check nvidia-smi and rerun bench.cmd.")
        print("The native log is available locally. No community result was prepared.")
        return 1
    if not label:   # Keep one setup key across runs. Each result also records its own measured draw.
        label = max(5, round(gpu["power_p95_w"] / 5.0) * 5)
        settings["power_label_w"] = label
        SETTINGS.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    for g in row.get("gpus", []):
        if isinstance(g, dict):
            g["power_w"] = label
    row["notes"] = notes_for(f, label, gpu["power_p95_w"])
    saved = RESULTS / f"{stamp}.json"
    saved.write_text(json.dumps({"row": row, "facts": f, "gpu": gpu, "minutes": round((time.time() - started) / 60, 1)},
                                indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes. Saved: {saved}")
    share(row, f, gpu, not a.no_open)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        keep_awake(False)
        print("\nStopped.")
        sys.exit(130)
