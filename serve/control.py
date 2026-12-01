"""`basalt park`, `basalt unpark` and `basalt status`: control a running `basalt serve` over its HTTP API.

park    ends the model's engine so its RAM and VRAM go back to the machine (the server keeps listening); it waits for
        the running requests first, and requests get a 503 until `unpark` (or, with --wake-on-request, the next
        request loads it again)
unpark  loads the model again and says how long it took
status  one line: loaded, parked or unloaded, and what the last park freed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def _request(base: str, path: str, body: dict | None, key: str, timeout: float) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except ValueError:
            return e.code, {}


def _message(out: dict) -> str:
    err = out.get("error")
    return err.get("message", "") if isinstance(err, dict) else str(err or "")


def _mib(v) -> str:
    return f"{v / 1024:.1f} GiB" if isinstance(v, (int, float)) else "?"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basalt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("park", "unpark", "status"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=None, help="the model to act on when the server holds several (default: the shown one)")
    ap.add_argument("--api-key", default=os.environ.get("BASALT_API_KEY", ""),
                    help="the server's --api-key (default: $BASALT_API_KEY)")
    ap.add_argument("--wait", type=float, default=None, metavar="SECONDS",
                    help="park: how long to wait for running requests (default 600)")
    ap.add_argument("--wake-on-request", action="store_true",
                    help="park: the next request loads the model again instead of getting a 503")
    ap.add_argument("--json", action="store_true", help="print the server's JSON answer")
    a = ap.parse_args(argv)
    base = f"http://{a.host}:{a.port}"
    body = {"model": a.model} if a.model else {}
    try:
        if a.command == "park":
            if a.wait is not None:
                body["wait_s"] = a.wait
            if a.wake_on_request:
                body["wake_on_request"] = True
            code, out = _request(base, "/v1/park", body, a.api_key, (a.wait if a.wait is not None else 600.0) + 120.0)
        elif a.command == "unpark":
            code, out = _request(base, "/v1/unpark", body, a.api_key, 1800.0)
        else:
            code, out = _request(base, "/v1/status", None, a.api_key, 30.0)
    except (urllib.error.URLError, OSError) as e:
        print(f"basalt {a.command}: no server at {base} ({getattr(e, 'reason', e)})", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(out, indent=1))
    if code >= 400:
        print(f"basalt {a.command}: {code} {_message(out)}", file=sys.stderr)
        return 1
    if a.json:
        return 0
    if a.command == "park":
        p = out.get("park") or out
        if out.get("status") != "parked":
            print(f"basalt park: {out.get('status')}")
            return 1
        print(f"parked: {_mib(p.get('freed_vram_mib'))} of VRAM and {_mib(p.get('freed_ram_mib'))} of RAM freed "
              f"(waited {p.get('waited_s', 0)} s); " +
              ("the next request loads it again" if p.get("wake_on_request") else "`basalt unpark` loads it again"))
    elif a.command == "unpark":
        print(f"loaded in {out.get('load_s')} s" if out.get("was_parked") or out.get("load_s", 0) >= 1 else "already loaded")
    else:
        park = out.get("park") or {}
        state = "parking" if park.get("parking") else "parked" if park.get("parked") else \
            "loading" if out.get("loading") else "loaded" if out.get("loaded") else "unloaded"
        line = f"{out.get('model')}: {state}"
        if park.get("parked"):
            line += f" ({_mib(park.get('freed_vram_mib'))} VRAM, {_mib(park.get('freed_ram_mib'))} RAM freed)"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
