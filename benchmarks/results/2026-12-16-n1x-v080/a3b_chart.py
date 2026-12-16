"""Draw benchmarks/img/a3b-v080-overview-16k.svg with benchmarks/plot.py's overview: chat-scenario decode, four
BetterBench chats and the cold 16K prompt read. This project's row is rel-a3b (v0.8.0, December 16, 96 / 32 split, the
n-gram table on the GPU as setup.cmd sets it); the reference rows are the December 6-8 runs at a 64 / 64 split.

    python benchmarks/results/2026-12-16-n1x-v080/a3b_chart.py      (from the repository root)
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "benchmarks"))
import plot

a3b = plot.load(Path(__file__).resolve().parent / "rel-a3b" / "results.json")
R = [  # label, chat decode, 4-chat aggregate, 16K cold prompt read
    ("Basalt RTX Spark 0.8.0 (NVFP4 · 128 GB)", a3b["decode"]["chat"], a3b["conc"][4], a3b["prefill"][16000]),
    ("TensorFold c05d9ff3 + A3B commits (RadixArk NVFP4)", 67.8, 162.9, 3670),
    ("Native llama.cpp b13043 (UD-IQ3_XXS)", 66.4, 142.0, 1970),
    ("Native llama.cpp b13043 (UD-Q4_K_XL)", 62.4, 102.8, 2038),
]
runs = [(l, {"weighted": d, "conc": {4: c}, "prefill": {2000: p}, "decode": {}}) for l, d, c, p in R]
out = root / "benchmarks/img/a3b-v080-overview-16k.svg"
plot.overview(runs, out)
s = out.read_text(encoding="utf-8")
old_t = "BetterBench · decode, four streams and cold prefill"
new_t = "Qwen4-35B-A3B · decode, four streams and cold prefill"
s = s.replace(f">{old_t}<", f">{new_t}<").replace(f'<title id="title">{old_t}</title>', f'<title id="title">{new_t}</title>')
s = s.replace("weighted output tok/s", "chat output tok/s").replace("input tok/s · 2K target", "input tok/s · 16K target")
for _, d, _, _ in R:
    s = s.replace(f">{d:.2f}<", f">{d:.1f}<").replace(f" {d:.2f} tok/s", f" {d:.1f} tok/s")
out.write_text(s, encoding="utf-8")
print(out)
