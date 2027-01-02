"""Recompute the native window counts from windows.csv and cross-check the basalt-bench JSON files."""
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

GROUPS = ("native-fn-T", "native-a3b-T", "tag-fn-T", "tag-a3b-T", "repeat-fn-T")
FIXTURES = ("conv", "struct", "prose")


def report(folder, groups=GROUPS):
    records = defaultdict(list)
    with (folder / "windows.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["comparison"], r["run"], r["fixture"])
            windows = records[key]
            assert int(r["window"]) == len(windows) + 1
            windows.append(r)
    for group in groups:
        runs = json.loads((folder / group / "runs.json").read_text(encoding="utf-8"))
        assert len(runs) == 4
        for run in runs:
            data = json.loads((folder / group / run["result_file"]).read_text(encoding="utf-8"))
            for fixture, entry in zip(FIXTURES, data["results"][:3], strict=True):
                assert entry["test"] == "tg " + fixture
                rows = records.pop((group, run["arm"], fixture))
                assert len(rows) == entry["windows"]
                assert sum(int(r["accepted"]) for r in rows) == entry["accepted"]
                assert sum(int(r["width"]) - 1 for r in rows) == entry["drafted"]
                by_width = defaultdict(list)
                for r in rows:
                    by_width[int(r["width"])].append(float(r["verify_ms"]))
                # Use every observed window, including copied drafts. The engine's mix_verify_ms
                # excludes copies, uses the upper median for even counts and weights by width share.
                high = 0
                for values in by_width.values():
                    threshold = 1.2 * st.median(values)
                    high += sum(x > threshold for x in values)
                phases = [st.mean(float(r[key]) for r in rows) for key in ("before_ms", "verify_ms", "after_ms")]
                yield group, run["arm"], fixture, *phases, high, len(rows)
    assert not records


if __name__ == "__main__":
    print("Comparison   Run    Fixture  Before ms  Verify ms   After ms  Over 1.2x / all")
    for group, arm, fixture, before, verify, after, high, total in report(Path(__file__).resolve().parent):
        print(f"{group:<12} {arm:<6} {fixture:<8} {before:9.3f} {verify:10.3f} {after:10.3f} {high:9d} / {total}")
