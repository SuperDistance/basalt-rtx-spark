#!/usr/bin/env python3
"""Writes the table of community runs into docs/community.md, between its runs:start and runs:end markers.

    community_table.py [--check]    --check: exit 1 when the table is not the one the run files give

One table per model, fastest decode first. Stdlib only; the run files are read as data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402

DOC = Path("docs/community.md")
START, END = "<!-- runs:start -->", "<!-- runs:end -->"


def num(v, digits=1):
    return f"{v:,.{digits}f}" if isinstance(v, (int, float)) else "-"


def gpu_text(row):
    gpus = [g for g in row.get("gpus", []) if isinstance(g, dict)]
    if not gpus:
        return "-"
    names = [str(g.get("name", "?")).split(" (")[0] for g in gpus]
    text = names[0] if len(set(names)) == 1 else " + ".join(names)
    if len(gpus) > 1 and len(set(names)) == 1:
        text = f"{len(gpus)}x {text}"
    return text


def cell(s):
    return str(s).replace("|", "/")


def table(rows):
    """Markdown for [(relative path, row)]."""
    by_model = {}
    for rel, row in rows:
        by_model.setdefault(row.get("model", "?"), []).append(row)
    out = []
    for model in sorted(by_model):
        out += [f"### {model}", "",
                "| GPU | RAM | OS | Quant | KV | Prefill 16K tok/s | Prefill 64K tok/s | Decode tok/s | Engine | Submitter | Date |",
                "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
        for r in sorted(by_model[model], key=lambda r: -(r.get("decode_tps") or 0)):
            engine = r.get("engine_version") or str(r.get("commit", "-"))[:10]
            out.append(f"| {cell(gpu_text(r))} | {num(r.get('ram_gib'), 0)} GiB | {cell(r.get('os', '-'))} | {cell(r.get('quant', '-'))} | "
                       f"{cell(r.get('kv', '-'))} | {num(r.get('prefill_16k_tps'))} | {num(r.get('prefill_64k_tps'))} | "
                       f"**{num(r.get('decode_tps'))}** | {cell(engine)} | {cell(r.get('submitter', '-'))} | {cell(r.get('date', '-'))} |")
        out.append("")
    return "\n".join(out).rstrip("\n")


def render(doc_text, rows):
    a, b = doc_text.find(START), doc_text.find(END)
    if a < 0 or b < a:
        raise SystemExit(f"{DOC}: the {START} and {END} markers are missing")
    return doc_text[:a + len(START)] + "\n" + table(rows) + "\n" + doc_text[b:]


def main(argv):
    problems, rows = cb.check_dir(cb.DEFAULT_DIR)
    for p in problems:
        print(p, file=sys.stderr)
    text = DOC.read_text(encoding="utf-8")
    new = render(text, rows)
    if "--check" in argv:
        if new != text:
            print(f"{DOC}: the runs table is out of date; run: python3 tools/community_table.py", file=sys.stderr)
            return 1
        return 0
    if new != text:
        DOC.write_text(new, encoding="utf-8", newline="\n")
        print(f"{DOC}: table rewritten ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
