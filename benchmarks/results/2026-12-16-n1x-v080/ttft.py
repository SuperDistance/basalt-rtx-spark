"""Short cold prompts, one output token each: time to the first token, per release.

    python ttft.py OUT.json N -- SERVER COMMAND...

Starts the server, sends N distinct ~140-token prompts one after another (each new, so nothing is cached), each asking
for one token at temperature 0, and records the whole request's time: the prompt read plus one token.
TTFT_REPEAT=K repeats the prompt's body K times (K=8: 698 tokens, K=14: 1,202 tokens).
"""
import json, subprocess, sys, time, urllib.request, os, statistics as st, http.client

out, n = sys.argv[1], int(sys.argv[2])
cmd = sys.argv[sys.argv.index("--") + 1:]
port = int(cmd[cmd.index("--port") + 1])
alias = cmd[cmd.index("--alias") + 1]
logf = open(out.replace(".json", ".server.log"), "w", encoding="utf-8", errors="replace")
srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=os.environ.get("SRV_CWD") or None)
t0 = time.time()
while True:
    if srv.poll() is not None:
        sys.exit("server exited")
    try:
        if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()).get("data"):
            break
    except Exception:
        pass
    if time.time() - t0 > 900:
        srv.kill(); sys.exit("never ready")
    time.sleep(3)
base = ("You are reviewing a design document for a small web service that stores notes for a team. The service has an "
        "HTTP API, a database and a background job that sends a daily summary by email. The authors want feedback on "
        "error handling, on how the job retries when the mail server is down, and on whether the API should page its "
        "results. Reply with the single most important change you would ask for, in one sentence.")


import os
base = base * int(os.environ.get("TTFT_REPEAT", "1"))
def one(i):
    body = {"model": alias, "messages": [{"role": "user", "content": f"Case {1000 + i}, reviewer {(i * 7919) % 1009}. " + base}], "max_tokens": 1,
            "temperature": 0, "reasoning_effort": "none"}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    s = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    body = json.loads(r.read())
    t = time.perf_counter() - s
    c.close()
    assert body["usage"]["completion_tokens"] >= 1, body
    one.prompt_tokens = body["usage"]["prompt_tokens"]
    return t * 1000


try:
    one(-1); time.sleep(5)
    ms = []
    for i in range(n):
        ms.append(round(one(i), 1)); time.sleep(1)
finally:
    subprocess.run(['taskkill', '/T', '/F', '/PID', str(srv.pid)], capture_output=True); srv.wait(); logf.close()
json.dump({"cmd": cmd, "prompt_tokens": one.prompt_tokens, "ms": ms, "median": st.median(ms)}, open(out, "w"), indent=1)
print(f"median {st.median(ms):.0f} ms  min {min(ms):.0f}  max {max(ms):.0f}")
