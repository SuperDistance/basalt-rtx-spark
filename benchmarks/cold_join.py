"""Measure a cold Flash-Next prompt arriving while three requests decode on the native server."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.engine.process import ProcessEngine


def generate(engine, prompt, limit, cancel, ready=None):
    started = time.perf_counter()
    ticks = []
    ids = []
    for token in engine.generate_batched(prompt, limit, {"temperature": 0, "seed": 17}, cancel):
        if type(token) is int:
            ticks.append(time.perf_counter())
            ids.append(token)
            if ready is not None and len(ids) == 16:
                ready.set()
    if not ticks:
        raise RuntimeError("Request ended without output")
    return started, ticks, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def measure(engine, short, long):
    cancel = threading.Event()
    epoch_offset = time.time() - time.perf_counter()
    pending = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        try:
            for _ in range(3):
                ready = threading.Event()
                job = pool.submit(generate, engine, short, 768, cancel, ready)
                pending.append(job)
                deadline = time.monotonic() + 180
                while not ready.wait(0.25):
                    if job.done():
                        job.result()
                        raise RuntimeError("An incumbent ended before its 16th output token")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("An incumbent did not reach its 16th output token")
            before = engine.trace()["path"]
            start, join, digest = generate(engine, long, 32, cancel)
            after = engine.trace()["path"]
            ongoing = []
            for job in pending:
                _, ticks, token_hash = job.result()
                gaps = [b - a for a, b in zip(ticks, ticks[1:]) if a < join[0] and b > start]
                ongoing.append({
                    "output_tokens": len(ticks), "output_sha256": token_hash,
                    "tokens_before_join": sum(t < start for t in ticks),
                    "tokens_during_join_prefill": sum(start <= t < join[0] for t in ticks),
                    "active_past_join_ttft": ticks[-1] > join[0],
                    "max_gap_during_join_s": max(gaps, default=None),
                })
            return {"prompt_tokens": len(long), "output_tokens": len(join), "output_sha256": digest,
                    "join_submit_unix_s": start + epoch_offset, "join_first_token_unix_s": join[0] + epoch_offset,
                    "join_ttft_s": join[0] - start, "ongoing": ongoing, **overlap(before, after)}
        finally:
            cancel.set()


def overlap(before, after):
    """Count native batch windows inside the fourth prompt's chunk scopes, excluding earlier admissions."""
    prior, current = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (before, after))
    end = [e["ts"] + e["dur"] for e in prior["traceEvents"] if e["ph"] == "X"]
    if not end:
        raise RuntimeError("The native trace contained no windows before the join")
    boundary = max(end)

    def intervals(name):
        return [(e["ts"], e["ts"] + e["dur"]) for e in current["traceEvents"]
                if e["ph"] == "X" and e["name"] == name and e["ts"] >= boundary and e["dur"] > 0]

    chunks, windows = intervals("prefill_chunk"), intervals("batch_window")
    chunks.sort()
    shared = [(a, b) for a, b in chunks if any(a <= c and d <= b for c, d in windows)]
    gaps = [(b, c) for (_, b), (c, _) in zip(chunks, chunks[1:]) if b < c]
    return {
        "trace_before": Path(before).name, "trace_after": Path(after).name,
        "trace_dropped": current["otherData"]["dropped"] - prior["otherData"]["dropped"],
        "chunk_jobs": len(shared), "prefill_chunks": len(chunks),
        "between_chunk_windows": sum(any(a <= c and d <= b for a, b in gaps) for c, d in windows),
        "overlapped_windows": sum(any(a <= c and d <= b for a, b in shared) for c, d in windows),
    }


def native_activity(log, prompt_tokens):
    drafts = re.findall(r"drafts accepted (\d+) of (\d+)", log)
    return {
        "cold_read_verified": bool(re.search(
            rf"prompt {prompt_tokens} tokens = 0 reused \+ {prompt_tokens} read\b", log)),
        "drafts_accepted": sum(int(a) for a, _ in drafts),
        "drafts_offered": sum(int(o) for _, o in drafts),
        "checkpoint_reuse_observed": bool(re.search(r"prompt \d+ tokens = [1-9]\d* reused", log)),
        "kv_growth_observed": bool(re.search(r"elastic KV: \d+ cells backed \(\+", log)),
        "separate_prompt_scratch_observed": "of memory of its own and lends no cache slot" in log,
    }


def verified_schedule(result, scenario):
    if result["trace_dropped"] != 0:
        return False
    if scenario == "interleaved-join":
        return result["between_chunk_windows"] > 0 and result["drafts_offered"] > 0
    return result["overlapped_windows"] > 0 and result["chunk_jobs"] > 0


def yield_evidence(lines, tokens):
    # Solo and slot admissions use different log messages. A checkpoint alone does not prove a yield.
    yielded = re.search(rf"(?:the prompt|slot \d+'s) read gives way at (\d+) of {tokens} tokens", lines)
    at = int(yielded[1]) if yielded else 0
    return {
        "yield_at": at,
        "initial_read_cold": bool(0 < at < tokens and re.search(
            rf"prompt {tokens} tokens = 0 reused \+ {at} of {tokens} read\b", lines)),
        "resumed_from_yield": bool(0 < at < tokens and re.search(
            rf"prompt {tokens} tokens = {at} reused \+ {tokens - at} read\b", lines)),
    }


def short_during_prefill(engine, short, long):
    cancel = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(generate, engine, long, 16, cancel)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                progress = engine.progress
                if progress and 1024 <= progress[0] < len(long) - 8192:
                    break
                if job.done():
                    job.result()
                    raise RuntimeError("Long prompt finished before the short arrival")
                time.sleep(0.025)
            else:
                raise TimeoutError("Did not observe the long prompt being read")
            start, reply, digest = generate(engine, short, 16, cancel)
            long_start, long_reply, long_digest = job.result()
            return {"prompt_tokens": len(long), "read_at_arrival": progress[0],
                    "short_ttft_s": reply[0] - start, "long_ttft_s": long_reply[0] - long_start,
                    "short_output_tokens": len(reply), "long_output_tokens": len(long_reply),
                    "short_sha256": digest, "long_sha256": long_digest,
                    "short_finished_before_long_ttft": reply[-1] < long_reply[0]}
        finally:
            cancel.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this arm")
    parser.add_argument("--scenario", choices=("cold-join", "interleaved-join", "short-during-prefill"), default="cold-join")
    parser.add_argument("engine_args", nargs=argparse.REMAINDER, help="Additional native options after --")
    args = parser.parse_args()
    extra = args.engine_args[1:] if args.engine_args[:1] == ["--"] else args.engine_args
    # With MTP the scheduler runs windows between chunks. The simultaneous read has its own test.
    spec = "0" if args.scenario == "cold-join" else "8"
    native = ["--model", str(args.model.resolve()), "--gpu", "0", "--max-running", "4", "--max-context", "262144",
              "--kv", "int8", "--spec", spec, *extra]
    fixtures = ROOT / "data/bench"
    short = list(map(int, (fixtures / "struct.ids").read_text().strip().split(",")))
    head, body, tail = [list(map(int, line.split(","))) for line in (fixtures / "prefill.ids").read_text().splitlines()]
    interrupt = args.scenario == "short-during-prefill"
    # Cross even the wide grid's first boundary with a full tail. The kernel chunk can be
    # smaller than the scheduling interval, so verify the interruption in the native log.
    long = head + body * (5 if interrupt else 1) + tail
    args.out.mkdir(parents=True, exist_ok=False)
    if not interrupt:
        native += ["--trace-ring", "60", "--trace-dir", str(args.out.resolve())]
    log = args.out.resolve() / "engine.log"
    binary = args.engine.resolve()
    digest = hashlib.sha256()
    with binary.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    (args.out / "launch.json").write_text(json.dumps({"engine": str(binary), "sha256": digest.hexdigest(),
                                                     "scenario": args.scenario, "args": native}, indent=2), encoding="utf-8")
    engine = ProcessEngine(str(binary), native, cwd=str(binary.parent), log=str(log))
    try:
        result = short_during_prefill(engine, short, long) if interrupt else measure(engine, short, long)
    finally:
        engine.close()
    lines = log.read_text(encoding="utf-8", errors="replace")
    if interrupt:
        result.update(yield_evidence(lines, len(long)))
        result["passed"] = (result["initial_read_cold"] and result["resumed_from_yield"]
                            and result["short_finished_before_long_ttft"]
                            and result["short_output_tokens"] == 16 and result["long_output_tokens"] == 16)
    else:
        result.update(native_activity(lines, result["prompt_tokens"]))
        result["scenario"] = args.scenario
        result["passed"] = bool(result["cold_read_verified"] and verified_schedule(result, args.scenario)
                                and result["output_tokens"] == 32
                                and all(r["tokens_before_join"] >= 16 and r["tokens_during_join_prefill"] > 0
                                        and r["active_past_join_ttft"] and r["output_tokens"] == 768
                                        for r in result["ongoing"]))
    (args.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
