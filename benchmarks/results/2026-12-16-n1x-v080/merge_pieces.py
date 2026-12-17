"""Merge a run_pieces.py run's kept pieces into one BetterBench results.json plus power.json.

    python merge_pieces.py RUN_DIR [COOL_C]
"""
import json, sys
from pathlib import Path

run = Path(sys.argv[1]); cool = sys.argv[2] if len(sys.argv) > 2 else "56"
pieces = json.loads((run / "pieces.json").read_text(encoding="utf-8"))
kept = [p for p in pieces if p.get("kept")]
out = None
for p in kept:
    d = json.loads((run / "pieces" / p["file"]).read_text(encoding="utf-8"))
    if out is None:
        out = {k: d[k] for k in d if k not in ("single_stream", "sample_gate", "prefill", "concurrency")}
        out.update(single_stream={}, sample_gate={}, prefill=[], concurrency=[])
    out["single_stream"].update(d.get("single_stream") or {})
    sg = d.get("sample_gate")
    if isinstance(sg, dict):
        out["sample_gate"].update(sg)
    out["prefill"] += d.get("prefill") or []
    out["concurrency"] += d.get("concurrency") or []
out["prefill"].sort(key=lambda x: x["target_depth"])
out["concurrency"].sort(key=lambda x: x["level"])
out["assembly"] = {
    "method": "one BetterBench call per decode scenario, prefill depth and concurrency level against one server process, "
              f"each after a cool-down (under {cool} C), kept when the GPU was in P0 for at least 90% of busy samples "
              "(best of three otherwise)",
    "pieces": [{k: p[k] for k in ("piece", "try", "p0_share", "busy_w", "file")} for p in kept]}
(run / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
w = [p["busy_w"] for p in kept]
(run / "power.json").write_text(json.dumps({"pieces": pieces, "kept_min_p0_share": min(p["p0_share"] for p in kept),
                                            "kept_busy_w_range": [min(w), max(w)]}, indent=1), encoding="utf-8")
print(run.name, len(kept), "pieces")
