"""First-run setup of a basalt-rtx-spark release: reads this machine's memory and GPU share, recommends Qwen4-35B-A3B or
Qwen3.8-Flash-Next with a quant and a port, writes basalt_config.json and offers to download the pack.

The recommendations follow docs/rtx-spark-setup.md ("Choose a model and memory split"). Only packs published by Basalt
are offered for download.

    python onboard.py                 ask, write the config, offer the download
    python onboard.py --dry-run       print what it detects and the config it would write; change nothing
    python onboard.py --yes           take the recommendation and the suggested port without asking
    python onboard.py --check         exit 1 (and say which) if a pack basalt_config.json names is missing
    python onboard.py --info          print the configured model name, port and uncensored name (for start.cmd)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "basalt_config.json"
CHOSEN = HERE / "setup.json"   # the model and port setup last configured here, or upgrade.py carried over
MODELS = HERE / "models"
GIB = 1 << 30


@dataclass
class Choice:
    key: str
    title: str
    quant: str
    repo: str
    file: str
    size_gib: float
    ple_gib: float         # the n-gram table the engine writes beside the pack on its first start
    gpu_weights_gib: float  # what the pack keeps on the GPU with every expert there
    alias: str
    entry: dict = field(default_factory=dict)
    engine: dict = field(default_factory=dict)
    why: str = ""

    @property
    def path(self) -> Path:
        return MODELS / self.file


FLASH_NEXT_VECTOR = "data/control-vectors/Qwen3.8-Flash-Next-refusal-projection.gguf"
A3B_VECTOR = "data/control-vectors/Qwen4-35B-A3B-refusal-projection.gguf"


def uncensored(alias: str, vector: str, layers: list[int]) -> dict:
    """The model entry's refusal vector and its second name: requests naming `alias`-uncensored run with the vector,
    requests naming `alias` without it (data/control-vectors/SOURCE.md)."""
    return {"uncensored-alias": f"{alias}-uncensored", "control-vector": vector,
            "control-vector-layer-range": layers, "cvec-mode": "project"}


def flash_next() -> Choice:
    return Choice(
        key="flash-next", title="Qwen3.8-Flash-Next", quant="UD-IQ3_XXS",
        repo="jesdga/Qwen3.8-Flash-Next-Basalt", file="Qwen3.8-FN-UD-IQ3_XXS.basalt", size_gib=81.6, ple_gib=26.8, gpu_weights_gib=76.0, alias="flash-next",
        entry={"kv": "int8", "max-running": 4, "max-context": 262144, "gpu": "0", "vision": "dynamic", **uncensored("flash-next", FLASH_NEXT_VECTOR, [4, 44])},
        engine={"spec": 8})


def a3b() -> Choice:
    return Choice(
        key="qwen4-35b-a3b", title="Qwen4-35B-A3B", quant="NVFP4 (Basalt's pack)",
        repo="jesdga/Qwen4-35B-A3B-Basalt", file="Qwen4-35B-A3B-NVFP4.basalt", size_gib=32.0, ple_gib=10.7, gpu_weights_gib=19.0, alias="qwen4-35b-a3b",
        entry={"kv": "int8", "max-running": 4, "max-context": 262144, "gpu": "0", "vision": "dynamic",
               **uncensored("qwen4-35b-a3b", A3B_VECTOR, [1, 39])})


@dataclass
class Machine:
    installed_gib: float   # the whole machine, GPU share included
    host_gib: float        # what Windows has after the GPU's share
    gpu_name: str
    gpu_gib: float         # the GPU's share, as nvidia-smi reports it
    free_disk_gib: float


def detect() -> Machine:
    installed = host = 0.0
    if os.name == "nt":
        kb = ctypes.c_ulonglong(0)
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
            installed = kb.value / (1 << 20)

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_avail", ctypes.c_ulonglong), ("virt_total", ctypes.c_ulonglong),
                        ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
        st = Status()
        st.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            host = st.total / GIB
    gpu_name, gpu = "", 0.0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            name, _, mib = line.rpartition(",")
            if mib.strip().isdigit():
                gpu_name, gpu = name.strip(), int(mib) / 1024
                break
    except (OSError, subprocess.SubprocessError):
        pass
    if installed == 0.0:
        installed = host + gpu
    return Machine(installed, host, gpu_name, gpu, shutil.disk_usage(MODELS if MODELS.is_dir() else HERE).free / GIB)


PLE_RAM_SPARE_GIB = 16   # host RAM left for Windows and other apps after the n-gram table is locked in RAM
PLE_VRAM_SPARE_GIB = 24  # GPU memory left for the KV cache and the engine's buffers beside the weights and the table


def place_ple(c: Choice, m: Machine) -> None:
    """Where the model's n-gram table lives. On the GPU (--ple-io vram) when the GPU's share holds it beside every
    expert with PLE_VRAM_SPARE_GIB to spare: Qwen4-35B-A3B gives the same replies at the same speed as in RAM and
    leaves 10.7 GiB more RAM to Windows. Otherwise in RAM (--ple-io ram) when the host keeps PLE_RAM_SPARE_GIB beside
    it: it decodes 2-8% faster and reads a 32K prompt 11% faster than the default SSD reads. Otherwise on the SSD."""
    if m.gpu_gib - c.gpu_weights_gib - c.ple_gib >= PLE_VRAM_SPARE_GIB:
        c.entry["ple-io"] = "vram"
    elif m.host_gib - c.ple_gib >= PLE_RAM_SPARE_GIB:
        c.entry["ple-io"] = "ram"


EXPERTS_ON_GPU_SPARE_GIB = 16   # GPU memory beside the weights (and a table on the GPU) that still holds every expert
PINNED_COPY_GIB = 1             # the page-locked RAM copy of experts the engine keeps when every expert is on the GPU


def cap_pinned_copy(c: Choice, m: Machine) -> None:
    """When the GPU's share holds every expert with EXPERTS_ON_GPU_SPARE_GIB to spare, cap the engine's page-locked RAM
    copy of experts at PINNED_COPY_GIB (--resident-budget-gib). Without a cap the engine pins up to 45% of RAM: 8.8-9.2
    GiB on a 96 GiB GPU / 32 GiB Windows split, copies of experts that all sit on the GPU. Capped, both models gave the
    same replies with decode within about 1%, the engine's working set fell from 14-16 to 6-8 GiB and Windows kept 7-8 GiB
    more free; prompt reads were 1-2% slower at 16K and under 1% at 64K (Qwen4-35B-A3B with the table on the GPU,
    Flash-Next). With less room some experts run from that copy, so it stays uncapped."""
    table = c.ple_gib if c.entry.get("ple-io") == "vram" else 0
    if "resident-budget-gib" not in c.entry and \
            m.gpu_gib - c.gpu_weights_gib - table >= EXPERTS_ON_GPU_SPARE_GIB:
        c.entry["resident-budget-gib"] = PINNED_COPY_GIB


def recommend(m: Machine) -> tuple[list[Choice], str]:
    """The two options, recommended first, and a note on the machine's size."""
    fn, small = flash_next(), a3b()
    if m.installed_gib >= 40:
        place_ple(small, m)
    for c in (fn, small):
        cap_pinned_copy(c, m)
    size = m.installed_gib
    if size >= 100:
        fn.why = "fits this machine: about 104 tok/s for one chat and 137 across four on a 128 GB laptop"
        small.why = "lighter: about 19 GiB of weights on the GPU, 132 tok/s for one chat, 288 across four"
        return [fn, small], "128 GB class"
    fn.why = "needs a 128 GB machine: its 82 GiB pack does not fit here"
    if size >= 40:
        small.why = "about 19 GiB of weights on the GPU: 131 tok/s for one chat, 344 across four code streams at a 32 GiB share"
        if m.gpu_gib and m.gpu_gib < 30:
            small.entry["max-context"] = 65536
        return [small, fn], "48-64 GB class"
    small.entry.update({"max-context": 65536, "resident-budget-gib": 6})
    del small.entry["vision"]   # the vision tower's memory is not spared at a 16 GiB share; add it by hand if wanted
    small.why = ("at most 6 GiB of experts in RAM, the rest read from the model file: about 66-79 tok/s for one "
                 "chat. The setup guide's UD-IQ3_XXS conversion is faster here (114-241) but has no ready-made pack")
    if size >= 28:
        return [small, fn], "32 GB class"
    small.why = "may not fit: " + small.why
    return [small, fn], "under 32 GB: the setup guide suggests a small llama.cpp model instead of Basalt"


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def suggest_port(start: int = 8080) -> int:
    for p in range(start, start + 20):
        if port_free(p):
            return p
    return start


def ask(prompt: str, default: str, auto: bool) -> str:
    if auto or not sys.stdin.isatty():
        print(f"{prompt}{default}")
        return default
    try:
        got = input(prompt).strip()
    except EOFError:
        print()
        got = ""
    return got or default


def config_for(c: Choice, port: int, where: str = "") -> dict:
    entry = {"model": where or f"models/{c.file}", "alias": c.alias, **c.entry}
    cfg = {"version": 2, "models": [entry], "server": {"port": port}}
    if c.engine:
        cfg["engine"] = dict(c.engine)
    return cfg


def current() -> tuple[str, int]:
    """The model path and port setup chose before, here or in an earlier install upgrade.py moved in; none in a new
    folder (its basalt_config.json is the release's example)."""
    try:
        got = json.loads(CHOSEN.read_text(encoding="utf-8"))
        return str(got.get("model", "")), int(got.get("port", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return "", 0


def check() -> int:
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"basalt_config.json cannot be read: {e}")
        return 1
    missing = [x.get("model", "") for x in cfg.get("models", []) if not (HERE / x.get("model", "")).is_file()]
    for x in missing:
        print(f"Model pack not found: {x}")
    return 1 if missing else 0


def info() -> int:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    e = cfg["models"][0]
    print(e.get("alias") or Path(e["model"]).stem, cfg.get("server", {}).get("port", 8080), e.get("uncensored-alias") or "-")
    return 0


def split_advice(m: Machine) -> str:
    """One line on the GPU's share of memory for this machine size, from the setup guide's table."""
    g = m.gpu_gib
    if not g:
        return "no NVIDIA GPU was found: check the driver (nvidia-smi) before starting the server"
    if m.installed_gib >= 100:
        if g < 70:
            return (f"{g:.0f} GiB for the GPU runs Flash-Next, but slower (74 against 92 tok/s at 96 GiB): 80 GiB GPU / "
                    f"48 GiB Windows suits daily use, 96 / 32 dedicated inference. The split is the GPU memory setting "
                    f"of the laptop's firmware or vendor app")
        return ("96 / 32: the fastest split for inference; Windows keeps 32 GiB" if g >= 90 else
                "80 / 48: inference with room for Windows apps; 96 / 32 is faster for dedicated inference")
    if m.installed_gib >= 40:
        return (f"{g:.0f} GiB for the GPU: Qwen4-35B-A3B needs about 22 GiB on the GPU; 32 / 32 is the tested split"
                if g < 24 else f"{g:.0f} GiB for the GPU holds Qwen4-35B-A3B whole")
    return "16 / 16 is the tested split for 32 GB machines: most experts are read from the model file"


def ple_choices(c: Choice, m: Machine) -> dict[str, str]:
    """The n-gram table placements this machine can take, with what each means here."""
    out = {}
    if c.key != "flash-next" and m.gpu_gib - c.gpu_weights_gib - c.ple_gib >= 8:
        out["vram"] = f"on the GPU: same speed as in RAM, leaves {c.ple_gib:.1f} GiB of RAM to Windows"
    if m.host_gib - c.ple_gib >= 8:
        out["ram"] = f"in RAM: {c.ple_gib:.1f} GiB of RAM locked; faster than SSD reads"
    out["direct"] = "read from the SSD: no memory of its own, slightly slower"
    return out


def settings(c: Choice, port: int) -> list[tuple[str, str]]:
    e = c.entry
    ple = {"vram": "on the GPU", "ram": "in RAM"}.get(e.get("ple-io", "direct"), "read from the SSD")
    rows = [("Chats at once", str(e.get("max-running", 1))),
            ("Context per chat", f"{e.get('max-context', 0):,} tokens"),
            ("KV cache", "INT8 (half of FP16's memory)" if e.get("kv") == "int8" else e.get("kv", "fp16"))]
    if c.ple_gib:
        rows.append(("n-gram table", f"{ple} ({c.ple_gib:.1f} GiB)"))
    if e.get("resident-budget-gib") == PINNED_COPY_GIB:
        rows.append(("Experts in RAM", f"a {PINNED_COPY_GIB} GiB copy: every expert is on the GPU"))
    elif e.get("resident-budget-gib"):
        rows.append(("Experts in RAM", f"at most {e['resident-budget-gib']} GiB, the rest read from the file"))
    rows += [("Pictures", "on" if e.get("vision") else "off"),
             ("Second, uncensored name", e.get("uncensored-alias") or "off"),
             ("Port", str(port))]
    return rows


def customize(c: Choice, m: Machine, port: int, auto: bool) -> int:
    """Asks each setting in turn, the recommendation as its default; returns the port."""
    e = c.entry
    got = ask(f"  Chats at once, 1-4 [{e.get('max-running', 4)}]: ", str(e.get("max-running", 4)), auto)
    if got.isdigit() and 1 <= int(got) <= 4:
        e["max-running"] = int(got)
    ctxs = [32768, 65536, 131072, 262144]
    got = ask(f"  Context per chat, one of {', '.join(f'{x:,}' for x in ctxs)} [{e['max-context']:,}]: ",
              str(e["max-context"]), auto).replace(",", "")
    if got.isdigit() and int(got) in ctxs:
        e["max-context"] = int(got)
    if c.ple_gib:
        opts = ple_choices(c, m)
        for k, v in opts.items():
            print(f"    {k:<7} {v}")
        cur = e.get("ple-io", "direct")
        got = ask(f"  n-gram table, {'/'.join(opts)} [{cur}]: ", cur, auto).lower()
        if got in opts:
            if got == "direct":
                e.pop("ple-io", None)
            else:
                e["ple-io"] = got
        if e.get("resident-budget-gib") == PINNED_COPY_GIB:   # the table's place decides whether every expert still fits
            e.pop("resident-budget-gib")
            cap_pinned_copy(c, m)
    got = ask(f"  Pictures (vision), y/n [{'y' if e.get('vision') else 'n'}]: ", "y" if e.get("vision") else "n", auto)
    if got.lower().startswith("y"):
        e["vision"] = "dynamic"
    elif got.lower().startswith("n"):
        e.pop("vision", None)
    if e.get("control-vector"):
        got = ask("  Second, uncensored model name (a refusal vector on the same loaded model), y/n [y]: ", "y", auto)
        if got.lower().startswith("n"):
            for k in ("uncensored-alias", "control-vector", "control-vector-layer-range", "cvec-mode"):
                e.pop(k, None)
    got = ask(f"  Port [{port}]: ", str(port), auto)
    return int(got) if got.isdigit() and 1 <= int(got) <= 65535 else port


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="take the recommendation and the suggested port")
    ap.add_argument("--dry-run", action="store_true", help="print the detection and the config; change nothing")
    ap.add_argument("--no-download", action="store_true", help="write the config only")
    ap.add_argument("--check", action="store_true", help="exit 1 if a configured pack is missing")
    ap.add_argument("--info", action="store_true", help="print the configured model name and port")
    ap.add_argument("--assume-gib", type=float, help=argparse.SUPPRESS)        # test the rules for another machine size
    ap.add_argument("--assume-gpu-gib", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if a.info:
        return info()
    auto = a.yes or a.dry_run

    m = detect()
    if a.assume_gib:
        m.installed_gib = a.assume_gib
    if a.assume_gpu_gib:
        m.gpu_gib = a.assume_gpu_gib
    if a.assume_gib or a.assume_gpu_gib:
        m.host_gib = max(m.installed_gib - m.gpu_gib, 0)
    print()
    print("Basalt RTX Spark setup")
    print(f"  Memory: {m.installed_gib:.0f} GiB in this machine: {m.gpu_gib:.0f} GiB for the GPU, "
          f"{m.host_gib:.0f} GiB for Windows" + (f" ({m.gpu_name})" if m.gpu_name else ""))
    print(textwrap.fill("Split: " + split_advice(m), 112, initial_indent="  ", subsequent_indent="    "))
    print(f"  Free space for models: {m.free_disk_gib:.0f} GiB")
    options, note = recommend(m)
    print(f"  Size: {note}")
    had_model, had_port = current()
    pick_default = "1"
    for i, c in enumerate(options, 1):
        if had_model and Path(had_model).name == c.file:
            pick_default = str(i)
            print(f"  You chose {c.title} before: setup offers it again, with this version's settings.")
    print()
    print("Step 1 of 3: the model")
    for i, c in enumerate(options, 1):
        here = c.path.is_file() or (had_model and Path(had_model).name == c.file and Path(had_model).is_file())
        have = "  [downloaded]" if here else f"  [{c.size_gib:.0f} GiB download]"
        tag = "  (recommended)" if i == 1 and m.installed_gib >= 28 else ""
        print(f"  [{i}] {c.title} {c.quant}{tag}{have}")
        print(textwrap.fill(c.why, 112, initial_indent="      ", subsequent_indent="      "))
    pick = ask(f"Model [{pick_default}]: ", pick_default, auto)
    if pick not in ("1", "2"):
        print(f"No option {pick}.")
        return 1
    c = options[int(pick) - 1]
    if c.key == "flash-next" and m.installed_gib < 100:
        sure = ask("Flash-Next needs a 128 GB machine. Configure it anyway? [y/N] ", "n", auto)
        if sure.lower() != "y":
            return 1

    want = had_port or 8080
    port = suggest_port(want)
    if port != want:
        print(f"Port {want} is in use; {port} is free.")
    print()
    print(f"Step 2 of 3: the settings recommended for {c.title} on this machine")
    for label, value in settings(c, port):
        print(f"  {label:<26}{value}")
    got = ask("Use these settings? [Y]es / [c]hange them: ", "y", auto).lower()
    if got.startswith("c"):
        port = customize(c, m, port, auto)
        print("  Settings now:")
        for label, value in settings(c, port):
            print(f"    {label:<24}{value}")
    if not port_free(port):
        print(f"Port {port} is in use now; the server will not start on it until it is free.")

    # a pack the upgrade left where it was (on another drive) stays named in place
    where = had_model if had_model and Path(had_model).is_absolute() and Path(had_model).name == c.file \
        and Path(had_model).is_file() else ""
    cfg = config_for(c, port, where)
    text = json.dumps(cfg, indent=2) + "\n"
    if a.dry_run:
        print("\nbasalt_config.json would be:\n" + text)
        return 0
    if CONFIG.is_file() and CONFIG.read_text(encoding="utf-8") != text:
        shutil.copyfile(CONFIG, CONFIG.with_suffix(".json.bak"))
        print("The previous configuration is kept as basalt_config.json.bak.")
    CONFIG.write_text(text, encoding="utf-8")
    CHOSEN.write_text(json.dumps({"model": cfg["models"][0]["model"], "port": port}) + "\n", encoding="utf-8")
    names = f"model name \"{c.alias}\"" + (f" (uncensored: \"{c.entry['uncensored-alias']}\")"
                                          if c.entry.get("uncensored-alias") else "")
    print(f"Wrote basalt_config.json: {c.title} {c.quant} on port {port}, {names}.")

    print()
    print("Step 3 of 3: the model file")
    if c.path.is_file() or where:
        print("  Already here.")
        return 0
    if a.no_download:
        print(f"  Download it later into the models folder: https://huggingface.co/{c.repo}")
        return 0
    need = c.size_gib + c.ple_gib + 4
    if m.free_disk_gib < need:
        print(f"The pack and the n-gram table the server writes beside it on its first start need about {need:.0f} GiB "
              f"free, and this drive has {m.free_disk_gib:.0f} GiB. "
              f"Free some space, then run start.cmd --setup again, or download {c.file} from "
              f"https://huggingface.co/{c.repo} into the models folder.")
        return 1
    # an unattended run (no console) downloads only with --yes
    got = ask(f"Download {c.file} ({c.size_gib:.0f} GiB) now? [Y/n] ", "y" if a.yes or sys.stdin.isatty() else "n", a.yes)
    if got.lower() not in ("y", "yes"):
        print(f"Download it later into the models folder: https://huggingface.co/{c.repo}")
        return 0
    hf = Path(sys.executable).with_name("hf.exe")
    cmd = [str(hf) if hf.is_file() else "hf", "download", c.repo, c.file, "--local-dir", str(MODELS)]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
