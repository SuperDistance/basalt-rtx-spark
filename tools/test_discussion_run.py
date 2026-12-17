"""Tests of the Benchmarks discussion check (tools/discussion_run.py) and the community table (tools/community_table.py).

    python3 -m pytest tools/test_discussion_run.py
"""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402
import community_table as table  # noqa: E402
import discussion_run as dr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "tools" / "testdata" / "community"


def sample_row():
    f = next(p for p in sorted((SAMPLES / "runs").rglob("*.json")) if json.loads(p.read_text())["model"] == "Qwen3.8-Flash-Next")
    return json.loads(f.read_text())


def n1x_row(**kw):
    r = copy.deepcopy(sample_row())
    r.update(submitter="laptopuser", commit="0123456789", os="Windows", ram_gib=128.0, notes="Maker Model 16; GPU share 96 GB")
    r["gpus"] = [{"name": "RTX Spark N1X (6144-core Blackwell RTX GPU)", "vram_gib": 128.0, "power_w": 55}]
    r.update(kw)
    return r


def form_post(row):
    return ("### Result\n\n```json\n" + json.dumps(row, indent=2) + "\n```\n\n### Laptop\n\nMaker Model 16\n\n"
            "### Memory\n\n128 GB\n\n### Notes\n\nMeasured with bench.cmd.\n")


class Repo:
    """A checkout with docs/community holding the sample runs."""
    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp())
        shutil.copytree(SAMPLES, self.dir / "docs" / "community")
        return self.dir

    def __exit__(self, *exc):
        shutil.rmtree(self.dir, ignore_errors=True)


class FindRow(unittest.TestCase):
    def test_form_post(self):
        row = n1x_row()
        self.assertEqual(dr.find_row(form_post(row)), row)

    def test_bare_json(self):
        row = n1x_row()
        self.assertEqual(dr.find_row("my run:\n" + json.dumps(row) + "\nthanks"), row)

    def test_first_fence_without_preset_is_skipped(self):
        row = n1x_row()
        body = "```\n{\"other\": 1}\n```\n" + form_post(row)
        self.assertEqual(dr.find_row(body), row)

    def test_no_run(self):
        self.assertIsNone(dr.find_row("llama-bench says 60 t/s"))
        self.assertIsNone(dr.find_row("```json\n{not json}\n```"))


class Check(unittest.TestCase):
    def check(self, body, repo, author="laptopuser", known=True):
        return dr.check(body, author, repo=str(repo), known_commit=lambda s: known)

    def test_new_n1x_row_needs_a_person(self):
        with Repo() as repo:
            r = self.check(form_post(n1x_row()), repo)
        self.assertEqual(r["status"], "human")   # nothing comparable yet: no earlier N1X row
        self.assertEqual(r["path"], "docs/community/runs/" + cb.run_path(n1x_row()))

    def test_invalid_row_fails(self):
        with Repo() as repo:
            r = self.check(form_post(n1x_row(os="Plan 9")), repo)
        self.assertEqual(r["status"], "fail")
        self.assertTrue(any("os" in x for x in r["reasons"]))

    def test_unknown_commit_fails(self):
        with Repo() as repo:
            r = self.check(form_post(n1x_row()), repo, known=False)
        self.assertEqual(r["status"], "fail")

    def test_link_in_notes_fails(self):
        with Repo() as repo:
            r = self.check(form_post(n1x_row(notes="see example.com")), repo)
        self.assertEqual(r["status"], "fail")

    def test_same_row_again(self):
        row = n1x_row()
        with Repo() as repo:
            target = repo / "docs" / "community" / "runs" / cb.run_path(row)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(cb.canonical_row(row), encoding="utf-8")
            r = self.check(form_post(row), repo)
        self.assertEqual(r["status"], "same")

    def test_comment_says_what_next(self):
        with Repo() as repo:
            r = self.check(form_post(n1x_row()), repo)
        text = dr.comment(r)
        self.assertTrue(text.startswith(dr.MARKER))
        self.assertIn(dr.LABEL, text)
        self.assertIn("RTX Spark N1X", text)
        self.assertIn(dr.MARKER, dr.comment({"status": "none", "reasons": [], "path": "", "row": None}))


class Table(unittest.TestCase):
    def test_render_between_markers(self):
        rows = [("a.json", n1x_row()), ("b.json", n1x_row(submitter="other", decode_tps=999.0))]
        doc = f"intro\n{table.START}\nold\n{table.END}\nafter\n"
        out = table.render(doc, rows)
        self.assertTrue(out.startswith("intro\n" + table.START + "\n### Qwen3.8-Flash-Next"))
        self.assertTrue(out.endswith(table.END + "\nafter\n"))
        self.assertLess(out.index("other"), out.index("laptopuser"))   # fastest decode first
        self.assertIn("| RTX Spark N1X | 128 GiB | Windows |", out)
        self.assertEqual(table.render(out, rows), out)

    def test_repository_table_is_current(self):
        problems, rows = cb.check_dir(str(ROOT / "docs" / "community"))
        self.assertEqual(problems, [])
        doc = (ROOT / "docs" / "community.md").read_text(encoding="utf-8")
        self.assertEqual(table.render(doc, rows), doc, "run: python3 tools/community_table.py")


if __name__ == "__main__":
    unittest.main()
