"""Moves an earlier basalt-rtx-spark install into this one, so an upgrade is: extract the new ZIP, run setup.cmd.

It looks for earlier installs (folders with bin\\basalt.exe, start.cmd, setup.cmd and serve\\) beside this folder, in
Downloads, Desktop and Documents, and where earlier setups recorded them. For each one it asks, then:
- stops its server if it is running;
- moves its model packs and n-gram tables into this folder's models\\ (a rename when both are on one drive, so
  nothing is downloaded or copied again), or shares them through hard links and leaves the earlier install working;
- carries its basalt_config.json over as this folder's starting point, so onboard.py offers the same model and port;
- points scheduled tasks that start it at this folder;
- deletes the old folder, or keeps it, as the user picks.

    python upgrade.py              find earlier installs and ask before each step
    python upgrade.py --yes        take every step without asking
    python upgrade.py --dry-run    print what it would do; change nothing
    python upgrade.py --from DIR   only the install in DIR
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
GIB = 1 << 30
RECORD = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "basalt-rtx-spark" / "installs.txt"
# what an install holds of the user's own besides models\: the settings and the server's saved totals
CARRIED = ("basalt_config.json", "basalt_config.totals.json")


def is_install(d: Path) -> bool:
    """A basalt-rtx-spark release folder, of any version since the first."""
    return all((d / f).is_file() for f in ("bin/basalt.exe", "start.cmd", "setup.cmd")) and (d / "serve").is_dir()


def same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def candidates(extra: list[Path]) -> list[Path]:
    """Earlier installs, oldest first: the folders this one sits among, the usual download places (two levels, as a
    ZIP often extracts into a folder of its own name) and the folders earlier setups recorded."""
    roots = [HERE.parent] + [Path.home() / n for n in ("Downloads", "Desktop", "Documents")]
    seen: list[Path] = []

    def add(d: Path) -> None:
        if not d.is_dir() or not is_install(d) or same(d, HERE) or any(same(d, s) for s in seen):
            return
        # Moving models or deleting the old tree is unsafe when either install contains the other.
        here, old = HERE.resolve(), d.resolve()
        if not here.is_relative_to(old) and not old.is_relative_to(here):
            seen.append(d)

    for d in extra:
        add(d)
    if extra:
        return seen
    try:
        for line in RECORD.read_text(encoding="utf-8").splitlines():
            if line.strip():
                add(Path(line.strip()))
    except OSError:
        pass
    for r in roots:
        try:
            level1 = [p for p in r.iterdir() if p.is_dir()]
        except OSError:
            continue
        for p in level1:
            add(p)
            try:
                for q in p.iterdir():
                    if q.is_dir():
                        add(q)
            except OSError:
                pass
    return sorted(seen, key=lambda d: (d / "bin" / "basalt.exe").stat().st_mtime)


def record_here() -> None:
    """Note this install, so the next version's setup finds it wherever it was extracted."""
    try:
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        lines = [x for x in (RECORD.read_text(encoding="utf-8").splitlines() if RECORD.is_file() else []) if x.strip()]
        lines = [x for x in lines if Path(x).is_dir() and not same(Path(x), HERE)] + [str(HERE)]
        RECORD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        pass


def powershell(script: str) -> str:
    r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                       capture_output=True, text=True, timeout=60)
    return r.stdout


def servers_in(d: Path) -> list[int]:
    """Process ids of the old install's programs that are running: its basalt.exe and its .venv's Python."""
    out = powershell("Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath } | "
                     "ForEach-Object { \"$($_.ProcessId)`t$($_.ExecutablePath)\" }")
    root = str(d.resolve()).lower().rstrip("\\") + "\\"
    pids = []
    for line in out.splitlines():
        pid, _, path = line.partition("\t")
        if path.lower().startswith(root) and pid.strip().isdigit():
            pids.append(int(pid))
    return pids


def launcher_names(f: Path, root: str, depth: int = 3) -> bool:
    """Whether a batch file, or one it calls (%~dp0 resolved), names the folder `root`."""
    try:
        text = f.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if root in text.lower():
        return True
    if depth <= 1:
        return False
    for m in re.finditer(r'"?([^"\r\n]*?\.(?:cmd|bat))"?', text, re.I):
        word = m.group(1).replace("%~dp0", str(f.parent) + "\\").strip()
        word = word.split(" ")[-1] if not Path(word).is_absolute() else word
        q = Path(word) if Path(word).is_absolute() else f.parent / word
        if q.is_file() and not same(q, f) and launcher_names(q, root, depth - 1):
            return True
    return False


def tasks_in(d: Path) -> list[tuple[str, str]]:
    """Scheduled tasks that start the old install: (name, "") when their action names it, (name, launcher) when they
    run a .cmd or .bat file that names it."""
    try:
        out = subprocess.run(["schtasks", "/query", "/fo", "csv", "/v"], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    root = str(d.resolve()).lower()
    found: list[tuple[str, str]] = []
    for row in csv.DictReader(io.StringIO(out)):
        run = (row.get("Task To Run") or "") + " " + (row.get("Start In") or "")
        name = row.get("TaskName") or ""
        if not name or name == "TaskName" or any(name == n for n, _ in found):
            continue
        if root in run.lower():
            found.append((name, ""))
            continue
        for word in run.replace('"', " ").split():
            if word.lower().endswith((".cmd", ".bat")) and Path(word).is_file() and launcher_names(Path(word), root):
                found.append((name, word))
                break
    return found


def repoint_task(name: str, old: Path, new: Path) -> bool:
    """Replaces the old folder with this one in the task's program, arguments and start folder."""
    o, n = str(old.resolve()).replace("'", "''"), str(new).replace("'", "''")
    path, _, leaf = name.rpartition("\\")
    script = (f"$t = Get-ScheduledTask -TaskPath '{(path or '') + chr(92)}' -TaskName '{leaf}' -ErrorAction Stop; "
              f"foreach ($a in $t.Actions) {{ foreach ($p in 'Execute','Arguments','WorkingDirectory') {{ "
              f"if ($a.$p) {{ $a.$p = $a.$p -ireplace [regex]::Escape('{o}'), '{n}' }} }} }}; "
              f"Set-ScheduledTask -InputObject $t -ErrorAction Stop | Out-Null; 'ok'")
    return powershell(script).strip().endswith("ok")


def packs(d: Path) -> list[Path]:
    m = d / "models"
    return sorted(p for p in m.rglob("*") if p.is_file()) if m.is_dir() else []


def size_gib(files: list[Path]) -> float:
    return sum(f.stat().st_size for f in files) / GIB


def ask(prompt: str, default: bool, auto: bool) -> bool:
    if auto:
        print(prompt + ("y" if default else "n"))
        return default
    if not sys.stdin.isatty():   # unattended without --yes: change nothing
        print(prompt + "n")
        return False
    try:
        got = input(prompt).strip().lower()
    except EOFError:   # no one to answer (input from NUL, which Windows reports as a console): change nothing
        print()
        return False
    return default if not got else got in ("y", "yes")


def rename_parallel(settings: dict) -> None:
    """Keep the old slot count unless the same section already sets max-running."""
    # Match serve.config.config_name without requiring the server environment during upgrade.
    names = {k: str(k).strip().lower().replace("_", "-").removeprefix("--") for k in settings}
    for key, name in names.items():
        if name == "parallel":
            value = settings.pop(key)
            if "max-running" not in names.values():
                settings["max-running"] = value


def split_adapters(models: list[dict]) -> list[dict]:
    """Turn the two names written by earlier setup releases into a base and its named adapter."""
    rows = []
    for entry in models:
        name, base = entry.get("uncensored-alias"), entry.get("alias")
        path = entry.get("control-vector")
        if not (name and base and isinstance(path, str) and path and entry.get("cvec-mode") == "project"
                and "adapter" not in entry):
            rows.append(entry)
            continue
        row = dict(entry)
        adapter = {"file": row.pop("control-vector"), "mode": row.pop("cvec-mode")}
        if "control-vector-layer-range" in row:
            adapter["layers"] = row.pop("control-vector-layer-range")
        row.pop("uncensored-alias")
        rows.extend([row, {"alias": name, "base": base, "adapter": adapter}])
    return rows


def read_settings(src: Path) -> dict:
    """Check the structure the importer needs before moving any pack."""
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))
    if (not isinstance(cfg, dict) or not isinstance(cfg.get("models"), list)
            or not all(isinstance(m, dict) and isinstance(m.get("model", ""), str) for m in cfg["models"])
            or not all(isinstance(cfg.get(key, {}), dict) for key in ("engine", "server"))):
        raise ValueError("expected a list of model settings and optional engine and server objects")
    return cfg


def carry_config(old: Path, dry: bool) -> Path | None:
    """Import the settings and return a file outside models that still needs the old folder, if any."""
    src = old / "basalt_config.json"
    if not src.is_file():
        return None
    cfg = read_settings(src)
    if isinstance(cfg.get("engine"), dict):
        rename_parallel(cfg["engine"])
    for model in cfg["models"]:
        rename_parallel(model)
    cfg["models"] = split_adapters(cfg["models"])
    old = old.resolve()
    packs_dir = (old / "models").resolve()
    needed = None
    for entry in cfg["models"]:
        for row, key in ((entry, "model"), (entry, "control-vector"), (entry.get("adapter"), "file")):
            if not isinstance(row, dict) or not isinstance(row.get(key), str) or not row[key]:
                continue
            p = Path(row[key])
            source = (old / p).resolve()
            if source.is_relative_to(packs_dir):
                target = MODELS / source.relative_to(packs_dir)
                # A rename removes the source. A shared pack has two names for the same file.
                if target.is_file() and (not source.exists() or same(source, target)):
                    if p.is_absolute() or not same(HERE / p, target):
                        row[key] = str(target)
                    continue
            elif key != "model" and not p.is_absolute() and p.is_relative_to("data/control-vectors") and (HERE / p).is_file():
                continue  # a vector supplied with the release
            if source.is_file():
                if not p.is_absolute():
                    row[key] = str(source)
                if source.is_relative_to(old) and not source.is_relative_to(packs_dir):
                    needed = source
    if dry:
        print("  would carry basalt_config.json over")
        return needed
    dst = HERE / "basalt_config.json"
    if dst.is_file():
        shutil.copyfile(dst, HERE / "basalt_config.json.release")
    if cfg != read_settings(src):
        shutil.copyfile(src, HERE / "basalt_config.json.previous")
    dst.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    first = (cfg.get("models") or [{}])[0]
    (HERE / "setup.json").write_text(json.dumps({"model": first.get("model", ""),
                                                 "port": cfg.get("server", {}).get("port", 8080)}) + "\n",
                                     encoding="utf-8")
    for name in CARRIED[1:]:
        if (old / name).is_file() and not (HERE / name).is_file():
            shutil.copyfile(old / name, HERE / name)
    print("  Carried basalt_config.json over: setup offers the same model and port, with this version's settings.")
    return needed


def same_drive(a: Path, b: Path) -> bool:
    return os.path.splitdrive(str(a.resolve()))[0].lower() == os.path.splitdrive(str(b.resolve()))[0].lower()


def bring_models(old: Path, link: bool, dry: bool) -> list[Path]:
    """Moves the packs here (link: hard-links them, so both installs use the same files and no space is taken twice).
    Returns the files that stay where they are: on another drive (the configuration names them in place), or with a
    different file of the same name already here."""
    left = []
    verb = "link" if link else "move"
    for f in packs(old):
        rel = f.relative_to(old / "models")
        dst = MODELS / rel
        if dst.exists():
            print(f"  {rel} is already here" if same(f, dst) else
                  f"  {rel}: a different file of that name is already here; the old one stays")
            left.append(f)
            continue
        if not same_drive(f, MODELS):
            print(f"  {rel} is on another drive: it stays there and the configuration names it in place")
            left.append(f)
            continue
        if dry:
            print(f"  would {verb} {rel} ({f.stat().st_size / GIB:.1f} GiB)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, dst) if link else os.replace(f, dst)
        except OSError as e:
            print(f"  could not {verb} {rel}: {e}")
            left.append(f)
            continue
        print(f"  moved {rel} ({dst.stat().st_size / GIB:.1f} GiB)" if not link else f"  linked {rel}")
    return left


def choose(prompt: str, keys: str, default: str, auto: bool) -> str:
    """One letter of `keys`; `default` when Enter is pressed or --yes is given; "" (change nothing) unattended."""
    if auto:
        print(prompt + default)
        return default
    if not sys.stdin.isatty():
        print(prompt + "(no answer: left as it is)")
        return ""
    while True:
        try:
            got = input(prompt).strip().lower()[:1]
        except EOFError:
            print()
            return ""
        if not got:
            return default
        if got in keys:
            return got
        print(f"  Type one of {', '.join(keys)}.")


def stop_server(old: Path, a: argparse.Namespace) -> bool:
    pids = servers_in(old)
    if not pids:
        return True
    print(f"  Its server is running (process {', '.join(map(str, pids))}).")
    if a.dry_run:
        print("  would stop it")
        return True
    if ask("  Stop it now? [Y/n] ", True, a.yes):
        for pid in pids:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
        time.sleep(2)
    if servers_in(old):
        print("  It still runs, so its models cannot move. Stop it, then run setup.cmd again.")
        return False
    return True


def delete_install(old: Path, left: list[Path]) -> None:
    keep = " except its models\\ folder" if left else ""
    for p in old.iterdir():
        if p.name == "models" and left:
            continue
        try:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
        except OSError as e:
            print(f"  could not delete {p}: {e}")
    if not left:
        try:
            old.rmdir()
        except OSError:
            pass
    print("  Deleted." if not old.exists() else f"  Deleted{keep}.")


def upgrade(old: Path, a: argparse.Namespace) -> None:
    files = packs(old)
    print(f"\nEarlier install: {old}")
    print(f"  {len(files)} model file(s), {size_gib(files):.0f} GiB; server "
          + ("running" if servers_in(old) else "not running"))
    print("  [m] move its models and settings into this version, then clean the earlier install up (recommended)")
    print("  [s] share its models with this version (hard links: no second copy) and leave the earlier install as it is")
    print("  [l] leave it alone")
    how = choose("  What to do with it? [M/s/l] ", "msl", "m", a.yes or a.dry_run)
    if how in ("", "l"):
        print("  Left as it is.")
        return
    src = old / "basalt_config.json"
    if src.is_file():
        try:
            read_settings(src)
        except (OSError, ValueError) as e:
            print(f"  Cannot import {src}: {e}. The earlier install stays as it is.")
            return
    if how == "m" and not stop_server(old, a):
        return
    left = bring_models(old, how == "s", a.dry_run)
    needed = carry_config(old, a.dry_run)
    if how == "s":
        print("  The earlier install keeps working as before. Run one server at a time: both use the GPU's memory.")
        return
    still_in_use = False
    for name, via in tasks_in(old):
        if via:
            still_in_use = True
            print(f"  Scheduled task \"{name}\" starts the earlier install through {via}: change the folder there "
                  f"to {HERE}.")
            continue
        print(f"  Scheduled task \"{name}\" starts the earlier install.")
        if a.dry_run:
            print("  would point it at this folder")
        elif ask("  Point it at this folder? [Y/n] ", True, a.yes) and repoint_task(name, old, HERE):
            print("  done")
        else:
            print("  The task still points to the earlier folder. Update it in Task Scheduler.")
            still_in_use = True
    if needed:
        print(f"  Keeping the earlier folder. The imported settings still refer to {needed}.")
        return
    if still_in_use:
        print("  Keeping the earlier folder. Point its tasks and launchers at the new folder before restarting.")
        return
    keep = " (its models\\ folder stays: a pack there is still in use)" if left else ""
    if a.dry_run:
        print(f"  would ask to delete {old}{keep}")
        return
    what = choose(f"  Clean up the earlier install{keep}? [D]elete it / [k]eep the folder ", "dk", "d", a.yes)
    if what == "d":
        delete_install(old, left)
    else:
        print("  Kept. Its models are here now; delete the folder whenever you like.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="take every step without asking")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do; change nothing")
    ap.add_argument("--from", dest="src", type=Path, action="append", default=[], help="only the install in DIR")
    a = ap.parse_args(argv)
    if not a.dry_run:
        MODELS.mkdir(exist_ok=True)
    olds = candidates([p.resolve() for p in a.src])
    for old in olds:
        upgrade(old, a)
    if not a.dry_run:
        record_here()
    return 0


if __name__ == "__main__":
    sys.exit(main())
