#!/usr/bin/env python3
"""A community run posted in the Benchmarks discussion category, checked the way a run file in a pull request is.

    discussion_run.py check OUT_DIR   reads the post (BODY) and its author's login (AUTHOR) from the environment, finds
                                      the run in it, runs the community gate against docs/community/runs, and writes
                                      OUT_DIR/result.json and OUT_DIR/comment.md (the reply)
    discussion_run.py add OUT_DIR     the same check; unless it failed, also writes the run file and the table in
                                      docs/community.md (the workflow commits them)

The post is data: nothing in it is executed, and the run file's path comes from the row's own content. Stdlib only.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402
import community_gate as gate  # noqa: E402
import community_table  # noqa: E402

MARKER = "<!-- community-run -->"
LABEL = "add-to-table"
FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)
MAX_BODY = 65536
TABLE = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', 'SuperDistance/basalt-rtx-spark')}/blob/main/docs/community.md#runs"


def find_row(body):
    """The run in a post: the first JSON object with a "preset" key, in a fenced block or bare. None when there is none."""
    body = body[:MAX_BODY]
    texts = FENCE_RE.findall(body)
    start, end = body.find("{"), body.rfind("}")
    if start >= 0 and end > start:
        texts.append(body[start:end + 1])
    for t in texts:
        t = t.strip()
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            continue
        try:
            row = cb.loads_strict(t[a:b + 1])
        except ValueError:
            continue
        if isinstance(row, dict) and "preset" in row:
            return row
    return None


def check(body, author, repo=".", known_commit=None):
    """{status, reasons, path, row} for a post: status none (no run in it), fail, human or pass."""
    row = find_row(body)
    if row is None:
        return {"status": "none", "reasons": [], "path": "", "row": None}
    problems = []
    cb.check_row(row, problems.append)
    if problems:
        return {"status": "fail", "reasons": problems, "path": "", "row": row}
    path = gate.RUNS_PREFIX + cb.run_path(row)
    text = cb.canonical_row(row)
    base = gate.read_tree(repo, gate.RUNS_PREFIX.rstrip("/"))
    status = "modified" if path in base else "added"
    if status == "modified" and base[path] == text:
        return {"status": "same", "reasons": [], "path": path, "row": row}
    g = gate.run_gate(base, {path: text}, author, [(path, status)], known_commit or gate.git_known_commit())
    return {"status": g.status, "reasons": g.reasons, "path": path, "row": row}


def num(v, digits=1):
    return f"{v:,.{digits}f}" if isinstance(v, (int, float)) else "-"


def comment(result, added=False):
    """The bot's reply: what it read, whether it can join the table, and what happens next."""
    st, row = result["status"], result["row"]
    out = [MARKER]
    if st == "none":
        out += ["I found no run in this post. Paste the block `bench.cmd` prints between its RESULT lines (a JSON object "
                "with a `\"preset\"` key) under **Result**, then edit the post: I check it again on every edit.",
                "", "A result from another tool is welcome as it is; it just does not go into the community table."]
        return "\n".join(out) + "\n"
    if row is not None and isinstance(row.get("gpus"), list) and row["gpus"]:
        g0 = row["gpus"][0] if isinstance(row["gpus"][0], dict) else {}
        out += ["| Model | Quant | KV | GPU | RAM | Prefill 16K | Prefill 64K | Decode |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
                f"| {row.get('model', '-')} | {row.get('quant', '-')} | {row.get('kv', '-')} | {g0.get('name', '-')} | "
                f"{num(row.get('ram_gib'), 0)} GiB | {num(row.get('prefill_16k_tps'))} | {num(row.get('prefill_64k_tps'))} | "
                f"{num(row.get('decode_tps'))} |", ""]
    if added:
        out.append(f"Added to the [community table]({TABLE}) as `{result['path']}`. Thank you!")
    elif st == "same":
        out.append(f"This run is already in the [community table]({TABLE}) (`{result['path']}`).")
    elif st == "fail":
        out.append("**This row cannot go into the table yet:**")
        out += [f"- {r}" for r in result["reasons"]]
        out += ["", "Run `bench.cmd` again and paste its new result, or fix the row and edit the post: I check it again on "
                "every edit."]
    else:
        out.append("**The row passed the checks.**" + (" A maintainer looks at it before it joins the table:" if result["reasons"] else ""))
        out += [f"- {r}" for r in result["reasons"]]
        out += ["", f"A maintainer adds it to the [community table]({TABLE}) with the "
                f"`{LABEL}` label; it is credited to you."]
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("check", "add"):
        print(__doc__)
        return 2
    mode, out = argv[1], Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    body, author = os.environ.get("BODY", ""), os.environ.get("AUTHOR", "")
    result = check(body, author)
    added = False
    if mode == "add" and result["status"] in ("pass", "human"):
        target = Path(result["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(cb.canonical_row(result["row"]), encoding="utf-8", newline="\n")
        community_table.main(["community_table.py"])
        problems, _ = cb.check_dir(cb.DEFAULT_DIR)
        if problems:
            target.unlink()
            result = {**result, "status": "fail", "reasons": problems}
        else:
            added = True
    (out / "result.json").write_text(json.dumps({**result, "added": added}, allow_nan=False), encoding="utf-8")
    (out / "comment.md").write_text(comment(result, added), encoding="utf-8", newline="\n")
    print(result["status"], result["path"], "added" if added else "")
    for r in result["reasons"]:
        print(" -", r)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
