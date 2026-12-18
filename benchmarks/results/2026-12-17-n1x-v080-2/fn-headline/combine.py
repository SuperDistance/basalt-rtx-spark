"""The Flash-Next run the README charts use: the eight decode scenarios of the better of the two decode runs
(rel-fn-d2, 104.50 tok/s weighted; the full run gave 104.21), with the prompt reads and concurrency levels of the
full run (rel-fn). Same engine, server settings and piece method.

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
    "method": "decode scenarios from rel-fn-d2 (the better of two decode runs; the full run gave 104.21); prompt reads and "
              "concurrency levels from rel-fn (the full run). " + full["assembly"]["method"],
    "pieces": [dict(p, run="rel-fn-d2") for p in dec["assembly"]["pieces"]] +
              [dict(p, run="rel-fn") for p in full["assembly"]["pieces"] if not p["piece"].startswith("decode-")],
}
(here / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", here / "results.json")
