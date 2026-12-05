"""`basalt park`, `basalt unpark` and `basalt status`: control a running `basalt serve` over its HTTP API.

park    POST /sleep: the model's GPU memory goes back to the machine and the server keeps listening.  It waits for the
        running requests first (--wait, default 600 s).  Requests that come meanwhile wait in the queue and run, in
        their order, after `unpark`; with --reject they get a 503 instead, and with --wake-on-request the next request
        wakes the model.  An engine that parks to its model file (qwen4exp on one card) keeps its
        process: unpark reads the expert cache back from the file.
unpark  POST /wake: the model takes its memory back, and says how long that took
status  one line: loaded, asleep (parked) or unloaded
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
    return err.get("message", "") if isinstance(err, dict) else str(err or out.get("status") or "")


def _gpu_used_mib(out: dict):
    gpu = (out.get("machine") or {}).get("gpu") or {}
    return gpu.get("used_mib")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basalt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("park", "unpark", "status"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--api-key", default=os.environ.get("BASALT_API_KEY", ""),
                    help="the server's --api-key (default: $BASALT_API_KEY)")
    ap.add_argument("--wait", type=float, default=600.0, metavar="SECONDS",
                    help="park: how long to wait for running requests (default 600)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--wake-on-request", action="store_true",
                      help="park: the next request wakes the model instead of waiting for unpark")
    mode.add_argument("--reject", action="store_true",
                      help="park: requests get a 503 until unpark instead of waiting in the queue")
    ap.add_argument("--json", action="store_true", help="print the server's JSON answer")
    a = ap.parse_args(argv)
    base = f"http://{a.host}:{a.port}"
    try:
        before = _request(base, "/v1/status", None, a.api_key, 30.0)[1] if a.command != "status" else {}
        t0 = time.time()
        if a.command == "park":
            body = {"wait_s": max(0.0, min(a.wait, 3600.0)), "hold": not a.wake_on_request,
                    "queue": not (a.wake_on_request or a.reject)}
            code, out = _request(base, "/sleep", body, a.api_key, a.wait + 300.0)
        elif a.command == "unpark":
            code, out = _request(base, "/wake", {}, a.api_key, 1800.0)
        else:
            code, out = _request(base, "/v1/status", None, a.api_key, 30.0)
        took = time.time() - t0
        after = _request(base, "/v1/status", None, a.api_key, 30.0)[1] if a.command != "status" else out
    except (urllib.error.URLError, OSError) as e:
        print(f"basalt {a.command}: no server at {base} ({getattr(e, 'reason', e)})", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(out, indent=1))
    if code >= 400:
        hint = {409: " (requests still running; try a longer --wait)",
                501: " (this engine cannot sleep here; POST /v1/unload ends it instead)"}.get(code, "")
        print(f"basalt {a.command}: {code} {_message(out)}{hint}", file=sys.stderr)
        return 1
    if a.json:
        return 0
    u0, u1 = _gpu_used_mib(before), _gpu_used_mib(after)
    moved = f"; GPU memory in use {u0 / 1024:.1f} -> {u1 / 1024:.1f} GiB" if u0 is not None and u1 is not None else ""
    if a.command == "park":
        print(f"parked in {took:.1f} s{moved}; " +
              ("the next request wakes it" if a.wake_on_request else
               "requests get a 503 until `basalt unpark`" if a.reject else
               "requests wait in the queue until `basalt unpark`"))
    elif a.command == "unpark":
        print(f"awake in {took:.1f} s{moved}")
    else:
        state = ("loading" if out.get("loading") else "parked" if out.get("asleep") else
                 "loaded" if out.get("loaded") else "unloaded")
        used = _gpu_used_mib(out)
        print(f"{out.get('model')}: {state}" + (f" (GPU memory in use {used / 1024:.1f} GiB)" if used is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
