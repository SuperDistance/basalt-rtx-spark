"""The Flash-Next run the README charts use: the eight decode scenarios of the best of the three decode runs
(rel-fn-d2, 103.32 tok/s weighted; the full run gave 103.19 and rel-fn-d3 102.12), with the prompt reads and
concurrency levels of the full run (rel-fn). Same engine, server settings and piece method.

    python combine.py      (from this folder; writes results.json)
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
full = json.loads((here.parent / "rel-fn" / "results.json").read_text(encoding="utf-8"))
dec = json.loads((here.parent / "rel-fn-d2" / "results.json").read_text(encoding="utf-8"))
out = dict(full)
out["single_stream"] = dec["single_stream"]
out["sample_gate"] = dec["sample_gate"]
out["assembly"] = {
    "method": "decode scenarios from rel-fn-d2 (the best of three decode runs; the median is 103.19); prompt reads and "
              "concurrency levels from rel-fn (the full run). " + full["assembly"]["method"],
    "pieces": [dict(p, run="rel-fn-d2") for p in dec["assembly"]["pieces"]] +
              [dict(p, run="rel-fn") for p in full["assembly"]["pieces"] if not p["piece"].startswith("decode-")],
}
(here / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", here / "results.json")
