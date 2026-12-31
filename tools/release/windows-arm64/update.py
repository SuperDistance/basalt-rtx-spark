"""Upgrades this basalt-rtx-spark install to the latest release: finds it on GitHub, downloads its ZIP, checks its
SHA-256, unpacks it beside this folder and hands over to its setup.cmd, which moves this install's models and settings
in (or shares them) and asks whether to clean this folder up or leave it.

    python update.py            show this version and the latest ones, ask which to install
    python update.py --check    print whether a newer release is out (exit 0) or not (exit 1); change nothing
    python update.py --notice   start.cmd's once-a-day line when a newer release is out; silent otherwise
    python update.py --pre      include pre-releases in checks and unattended upgrades
    python update.py --yes      install the latest stable release without asking (add --pre for previews)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "SuperDistance/basalt-rtx-spark"
API = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
NEXT = HERE / "update-next.txt"      # update.cmd starts setup.cmd in the folder named here
CHECKED = HERE / "update-check.json"  # when --notice last asked GitHub, and what it found
UA = {"User-Agent": "basalt-rtx-spark-update", "Accept": "application/vnd.github+json"}


def current_tag() -> str:
    try:
        return (HERE / "release.txt").read_text(encoding="utf-8").strip()
    except OSError:
        m = re.match(r"basalt-(v[0-9][^\\/]*?)-windows-arm64$", HERE.name)
        return m.group(1) if m else ""


def key(tag: str) -> tuple:
    """Orders tags: v0.8.0-rtx-spark.2 after v0.8.0-rtx-spark.1 after v0.7.2-rtx-spark.2."""
    return tuple(int(n) for n in re.findall(r"\d+", tag))


def releases(timeout: float = 20) -> list[dict]:
    with urllib.request.urlopen(urllib.request.Request(API, headers=UA), timeout=timeout) as r:
        got = json.loads(r.read().decode("utf-8"))
    out = []
    for rel in got:
        tag = rel.get("tag_name", "")
        assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
        name = f"basalt-{tag}-windows-arm64.zip"
        if rel.get("draft") or name not in assets or not re.fullmatch(r"v[0-9][0-9A-Za-z._+-]*", tag):
            continue
        out.append({"tag": tag, "pre": bool(rel.get("prerelease")), "title": rel.get("name") or tag,
                    "zip": assets[name], "sha": assets.get(name + ".sha256", ""), "name": name})
    return sorted(out, key=lambda r: key(r["tag"]), reverse=True)


def newer(rels: list[dict], cur: str, pre: bool) -> list[dict]:
    return [r for r in rels if (pre or not r["pre"]) and (not cur or key(r["tag"]) > key(cur))]


def ask(prompt: str, default: str, auto: bool) -> str:
    if auto:
        print(prompt + default)
        return default
    if not sys.stdin.isatty():
        print(prompt + "(no answer)")
        return ""
    try:
        return input(prompt).strip() or default
    except EOFError:
        print()
        return ""


def download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 1 or done == total:
                last = time.time()
                pct = f" {100 * done / total:3.0f}%" if total else ""
                print(f"\r  {done / (1 << 20):6.0f} MiB{pct}", end="", flush=True)
    print()


def unpack(release: dict, dest: Path) -> None:
    """Check the entire download in a private sibling directory before publishing the new folder."""
    if not release["sha"]:
        raise ValueError("No SHA-256 file is available for this release.")
    req = urllib.request.Request(release["sha"], headers={"User-Agent": UA["User-Agent"]})
    with urllib.request.urlopen(req, timeout=30) as data:
        parts = data.read(4096).decode("utf-8").split()
    if not parts or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
        raise ValueError("Invalid release checksum.")

    with tempfile.TemporaryDirectory(dir=HERE.parent, prefix=".basalt-update-") as folder:
        work = Path(folder)
        archive = work / "release.zip"
        print(f"Downloading {release['name']} ...")
        download(release["zip"], archive)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != parts[0].lower():
                raise ValueError("The download does not match the release SHA-256.")
        print("SHA-256 checked.")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if (not name.startswith(dest.name + "/") or "\\" in name or ":" in name
                        or ".." in name.split("/")):
                    raise ValueError("Unexpected archive layout.")
            z.extractall(work)
        ready = work / dest.name
        tag = (ready / "release.txt").read_text(encoding="utf-8").strip()
        if not (ready / "setup.cmd").is_file() or tag != release["tag"]:
            raise ValueError("The archive does not contain setup for the selected version.")
        ready.rename(dest)


def notice() -> int:
    """At most once a day: one line when a newer stable release is out. Never fails start.cmd."""
    try:
        seen = json.loads(CHECKED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        seen = {}
    try:
        if time.time() - float(seen.get("at", 0)) > 86400:
            rels = newer(releases(timeout=4), current_tag(), False)
            seen = {"at": time.time(), "latest": rels[0]["tag"] if rels else ""}
            CHECKED.write_text(json.dumps(seen) + "\n", encoding="utf-8")
        latest = seen.get("latest", "")
        if latest and key(latest) > key(current_tag()):
            print(f"Basalt RTX Spark {latest} is out (this is {current_tag() or 'an older release'}): run update.cmd "
                  f"to upgrade; your models and settings move over.")
    except Exception:   # offline, rate-limited, a read-only folder: start.cmd goes on
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--check", action="store_true", help="exit 0 when a newer release is out")
    ap.add_argument("--notice", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pre", action="store_true", help="include pre-releases in checks and unattended upgrades")
    ap.add_argument("--yes", action="store_true", help="install the newest without asking")
    a = ap.parse_args(argv)
    if a.notice:
        return notice()
    if not a.check:
        NEXT.unlink(missing_ok=True)
    cur = current_tag()
    try:
        rels = releases()
    except Exception as e:
        print(f"Could not read the releases from GitHub ({e}). Check the connection, or download the ZIP from "
              f"https://github.com/{REPO}/releases and run its setup.cmd.")
        return 2
    offer = newer(rels, cur, a.pre)
    print(f"\nThis install: {cur or 'an unknown release'} ({HERE})")
    if a.check:
        print(f"Newer: {offer[0]['tag']}" if offer else "This is the latest release.")
        return 0 if offer else 1
    if a.yes:
        options = offer[:1]
    else:
        stable = newer(rels, cur, False)
        pre = [r for r in newer(rels, cur, True) if r["pre"]]
        options = stable[:1] + (pre[:3] if a.pre else pre[:1])
        if a.pre:
            options.sort(key=lambda r: key(r["tag"]), reverse=True)
    if not options:
        print("This is the latest release.")
        return 0
    for i, r in enumerate(options, 1):
        print(f"  [{i}] {r['tag']}{'  (pre-release: newer, tested less)' if r['pre'] else ''}  {r['title']}")
    pick = ask("Install which? [Enter for 1, n to cancel] ", "1", a.yes)
    if not pick.isdigit() or not 1 <= int(pick) <= len(options):
        print("Nothing changed.")
        return 0
    r = options[int(pick) - 1]
    dest = HERE.parent / f"basalt-{r['tag']}-windows-arm64"
    if dest.parent != HERE.parent:
        print("Unexpected release name.")
        return 1
    if dest.exists():
        print(f"{dest} already exists. Check the folder and run its setup.cmd if it is complete.")
        return 0
    try:
        unpack(r, dest)
        # update.cmd reads this from HERE in the console code page. Keep the parent path out of the handoff.
        NEXT.write_text(str(Path("..") / dest.name) + "\n", encoding="utf-8")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Could not install {r['tag']}. {exc}")
        return 1
    print(f"Ready in {dest}. Its setup.cmd runs next in a new window: it brings your models and settings over and asks whether to "
          f"clean this install up or leave it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
