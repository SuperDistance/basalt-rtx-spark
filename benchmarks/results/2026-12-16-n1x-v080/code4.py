"""Four greedy code requests at once against a fresh server: aggregate output tokens per second.

    python code4.py OUT.json REPS -- SERVER COMMAND...

Starts the server, waits until it has loaded, sends four different code prompts together at temperature 0
(1,024 output tokens each, thinking off), and records per repetition the sum of completion tokens over the wall time
from the first request to the last reply. Also records what the server log says it placed on the GPU.
"""
import json, subprocess, sys, threading, time, urllib.request, re, os

out, reps = sys.argv[1], int(sys.argv[2])
cmd = sys.argv[sys.argv.index("--") + 1:]
port = int(cmd[cmd.index("--port") + 1])
alias = cmd[cmd.index("--alias") + 1] if "--alias" in cmd else "model"
PROMPTS = [
    "Write a Python module that implements a thread-safe LRU cache with per-entry expiry, with docstrings and unit tests.",
    "Write a C++17 command-line program that reads a CSV file and prints summary statistics for each numeric column.",
    "Write a TypeScript Express server with routes to create, list, update and delete todo items stored in SQLite.",
    "Write a Rust library for parsing and evaluating arithmetic expressions with variables, including tests.",
]
log_path = out.replace(".json", ".server.log")
logf = open(log_path, "w", encoding="utf-8", errors="replace")
srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=os.environ.get("SRV_CWD") or None)


def get(path):
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5).read())


t0 = time.time()
while True:
    if srv.poll() is not None:
        sys.exit("server exited")
    try:
        if get("/v1/status").get("loaded"):
            break
    except Exception:
        pass
    if time.time() - t0 > 900:
        srv.kill(); sys.exit("server never loaded")
    time.sleep(3)


def one(p, res, i):
    body = {"model": alias, "messages": [{"role": "user", "content": p}], "max_tokens": 1024, "temperature": 0,
            "reasoning_effort": "none", "seed": 17}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    res[i] = r["usage"]["completion_tokens"]


runs = []
try:
    one(PROMPTS[0][:40], [0], 0)  # warm the server once, as a client would
    for _ in range(reps):
        time.sleep(20)
        res = [0] * 4
        th = [threading.Thread(target=one, args=(p, res, i)) for i, p in enumerate(PROMPTS)]
        s = time.time()
        [t.start() for t in th]
        [t.join() for t in th]
        wall = time.time() - s
        runs.append({"tokens": res, "wall_s": round(wall, 3), "tps": round(sum(res) / wall, 1)})
        print(runs[-1], flush=True)
finally:
    subprocess.run(['taskkill', '/T', '/F', '/PID', str(srv.pid)], capture_output=True)
    srv.wait()
    logf.close()
log = open(log_path, encoding="utf-8", errors="replace").read()
placed = re.findall(r"loaded\s+[\d.]+GiB.*", log)
json.dump({"cmd": cmd, "runs": runs, "median_tps": sorted(r["tps"] for r in runs)[len(runs) // 2],
           "placed": placed[:1]}, open(out, "w"), indent=1)
print("median", sorted(r["tps"] for r in runs)[len(runs) // 2], placed[:1])
