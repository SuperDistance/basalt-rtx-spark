"""Check the 392-request runs and regenerate the comparison plots from their public result files.

Run python benchmarks/results/2026-12-31-n1x-v012/report.py in a checkout.
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path.insert(0, str(BENCH))
import plot

IMG = BENCH / "img"
LABEL = "Basalt RTX Spark v0.12.0"
REF = HERE.parent / "2026-11-28-n1x-reference-engines"


def read(file):
    return file.read_text(encoding="utf-8")


def medians(path):
    result = json.loads(read(path))
    weights = {"code": 0.3, "reasoning": 0.2, "prose": 0.15, "json": 0.15, "file_edit": 0.1, "summarization": 0.1}
    assert result["config"]["weights"] == weights
    assert set(result["single_stream"]) == set(weights) | {"chat", "math"}
    assert all(len(samples) == 20 for samples in result["single_stream"].values())
    measurements = [s for c in result["single_stream"].values() for s in c]
    prompts = result["prefill"]
    assert len(measurements) == 160 and all(s["ok"] for s in measurements)
    assert sum(len(p["pp_tps"]) for p in prompts) == 40
    assert sum(c["ok"] for c in result["concurrency"]) == 192
    stats = plot.load(path)
    stats["ttft"] = st.median(x["ttft_ms"] for x in measurements)
    stats["short_p95"] = st.quantiles([x["ttft_ms"] for x in measurements], n=20, method="inclusive")[-1]
    stats["concurrent_p95"] = {p["level"]: st.quantiles(p["ttft_ms"], n=20, method="inclusive")[-1]
                               for p in result["concurrency"]}
    stats["prefill_ttft"] = {p["target_depth"]: st.median(p["ttft_ms"]) for p in prompts}
    stats["actual"] = {p["target_depth"]: st.median(p["prompt_tokens"]) for p in prompts}
    four = next(p["ttft_ms"] for p in result["concurrency"] if p["level"] == 4)
    stats["c4_ttft_mean"] = st.mean(four)
    stats["c4_ttft_max"] = max(four)
    stats["c4_ttft_over_second"] = sum(v > 1000 for v in four)
    stats["concurrent_ttft"] = {p["level"]: st.median(p["ttft_ms"]) for p in result["concurrency"]}
    return stats


def average(runs):
    """Give each server run equal weight. Compute the quantiles inside a run before averaging."""
    first, second = runs
    return {k: ({j: st.mean([value, second[k][j]]) for j, value in v.items()}
                if isinstance(v, dict) else st.mean([v, second[k]])) for k, v in first.items()}


def abba(model):
    group = HERE / f"bb-{model}"
    legs = sorted(group.glob("*/results.json"))
    assert len(legs) == 4
    revisions = [json.loads(read(p.parent / "run.json"))["engine"]["revision"] for p in legs]
    assert revisions[0] == revisions[3] != revisions[1] == revisions[2]
    values = []
    for leg, sha in zip(legs, revisions):
        r = medians(leg)
        data = json.loads(read(leg))
        assert len(data["assembly"]["pieces"]) == 17
        assert not any(n for x in data["prefill"] for n in x["cached_tokens"])
        print(model, leg.parent.name, sha[:10], f"{r['weighted']:.2f} weighted tok/s, {r['ttft']:.0f} ms to first token,",
              f"{r['conc'][4]:.2f} tok/s at four chats, {r['concurrent_p95'][4]:.0f} ms p95 to first token")
        values.append(r)
    return average(values[::3]), average(values[1:3])


def flash_charts(new):
    runs = [(f"{LABEL} (IQ3 · 80 GiB)", new)]
    for name, title in (("llama-cpp-iq3", "llama.cpp b12359 (IQ3 · 96 GiB)"),
                        ("tensorfold-fp4-local", "TensorFold 1.3.7 (FP4-Local · 96 GiB)"),
                        ("vllm-fp4-local", "vLLM Spark 0.2.0 (FP4-Local · 96 GiB)")):
        runs.append((title, medians(REF / name / "results.json")))
    prefix = "engines-v012"
    plot.overview(runs, IMG / f"{prefix}-overview-64k.svg", 64000, "Qwen3.8 Flash Next")
    for field, title, unit in (("decode", "Single-stream decode by scenario", "output tok/s"),
                               ("prefill", "Cold prefill by target prompt depth", "input tok/s"),
                               ("conc", "Aggregate output by concurrency", "output tok/s")):
        keys = plot.SCENARIOS if field == "decode" else sorted(new[field])
        labels = [f"{k // 1000}K" if field == "prefill" else str(k) for k in keys]
        series = [(name, [run[field].get(k) for k in keys]) for name, run in runs]
        file = "concurrency" if field == "conc" else field
        plot.bars(title, unit, labels, series, IMG / f"{prefix}-{file}.svg")
    # plot uses the platform line ending. Keep the published SVG files identical on Windows and Linux.
    for chart in IMG.glob(f"{prefix}-*.svg"):
        chart.write_text(read(chart), encoding="utf-8", newline="")


def a3b_chart(new):
    rows = [(f"{LABEL} (NVFP4 · 80 GiB)", new["decode"]["chat"], new["conc"][4], new["prefill"][16000])]
    for ref in json.loads(read(HERE / "reference-a3b.json"))["rows"]:
        name = ref["engine"].removesuffix(" commits")
        rows.append((f"{name} ({ref['format']} · 64 GiB)", ref["chat_tps"],
                     ref["concurrency_4_tps"], ref["prefill_target_16000_tps"]))
    chart = [(label, dict(weighted=chat, conc={4: four}, prefill={16000: pp})) for label, chat, four, pp in rows]
    out = IMG / "a3b-v012-overview-16k.svg"
    plot.overview(chart, out, 16000, "Qwen4-35B-A3B")
    out.write_text(read(out).replace("weighted output tok/s", "chat scenario · tok/s"), encoding="utf-8", newline="")


def release_chart(pairs):
    """Compare mixed requests at C1–4. Each metric uses one scale for both packs."""
    from xml.sax.saxutils import escape

    colors = ("#768493", "#017767")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="644" viewBox="0 0 1040 644" '
           'font-family="Segoe UI, Arial, sans-serif" role="img" aria-labelledby="title desc">',
           '<title id="title">One to four clients on Basalt RTX Spark</title>',
           '<desc id="desc">Mean throughput and median time to first token across two runs of each build. '
           'Each concurrency level uses 48 requests per run. Bars start at zero.</desc>']

    def label(x, y, text, size=16, weight=400, color="#172f36", anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(text)}</text>')

    def box(x, y, w, h, color, r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>')

    box(0, 0, 1040, 644, "#ffffff")
    label(24, 39, "One to four clients", 27, 700)
    label(24, 66, "RTX Spark N1X  ·  80 GiB GPU  ·  BetterBench mixed requests", 16, color="#465a64")
    for i, title in enumerate(["0.8.0 Spark.2", "0.12.0 Spark.1"]):
        x = 688 + i * 160
        box(x, 34, 22, 10, colors[i], 3)
        label(x + 32, 45, title, 16, 600)
    box(0, 88, 1040, 42, "#edf3f3")
    label(24, 115, "Clients", 17, 600)
    for x, title in [(112, "Total output, tok/s"), (578, "Median first token, ms")]:
        label(x, 115, title, 17, 600)
        label(x + 319, 115, "0.8", 16, 600, anchor="end")
        label(x + 403, 115, "0.12", 16, 600, anchor="end")
    for j, (model, title) in enumerate([("fn", "Qwen3.8-Flash-Next  ·  UD-IQ3_XXS"),
                                        ("a3b", "Qwen4-35B-A3B  ·  NVFP4")]):
        top = 160 + 230 * j
        label(24, top, title, 18, 700)
        for clients in range(1, 5):
            y = top + 40 + (clients - 1) * 44
            if clients % 2 == 0:
                box(16, y - 20, 1008, 42, "#f5f8f8", 4)
            label(53, y + 6, str(clients), 17, 600, anchor="middle")
            for x, metric, ceiling in [(112, "conc", 300), (578, "concurrent_ttft", 600)]:
                for k, build in enumerate(pairs[model]):
                    value = build[metric][clients]
                    assert 0 < value <= ceiling
                    box(x, y - 12 + 14 * k, 244 * value / ceiling, 10, colors[k], 2)
                    label(x + 319 + 84 * k, y + 6, f"{value:.1f}", 17, 600, ("#465a64", colors[1])[k], "end")
    box(24, 582, 992, 1, "#cedada")
    label(24, 609, "Each build ran 48 requests per client count twice. Values average the two run results.", 15, color="#405961")
    label(24, 631, "Bars start at zero. Longer is better for output. Shorter is better for first-token latency.", 15, color="#405961")
    (IMG / "paired-v012-clients.svg").write_text("\n".join(out + ["</svg>"]) + "\n", encoding="utf-8", newline="")


if __name__ == "__main__":
    pairs = {}
    for name, render in [("fn", flash_charts), ("a3b", a3b_chart)]:
        baseline, candidate = abba(name)
        pairs[name] = (baseline, candidate)
        render(candidate)
        for key in ("weighted", "ttft", "conc", "prefill", "prefill_ttft", "actual", "decode"):
            print(key, baseline[key], candidate[key])
    release_chart(pairs)
