"""The cold-arrival check counts only decode windows within the new prompt's chunks."""
import json
from pathlib import Path

import pytest

from benchmarks.cold_join import native_activity, overlap, verified_schedule, yield_evidence


def trace(path: Path, *spans, dropped=0):
    events = [{"ph": "M", "name": "process_name"}]
    events.extend({"ph": "X", "name": name, "ts": start, "dur": duration} for name, start, duration in spans)
    path.write_text(json.dumps({"traceEvents": events, "otherData": {"dropped": dropped}}))
    return path


def test_overlap_excludes_earlier_admissions_partial_windows_and_the_gaps(tmp_path):
    chunk, window = "prefill_chunk", "batch_window"
    old = [(chunk, 1, 15), (window, 3, 5), (window, 16, 6)]
    before = trace(tmp_path / "before.json", *old, dropped=2)
    after = trace(tmp_path / "after.json", *old, (chunk, 31, 21), (chunk, 70, 10),
                  (window, 27, 5), (window, 32, 3), (window, 35, 17), (window, 54, 9),
                  (window, 76, 7), (window, 78, 0), ("decode_window", 71, 4), dropped=3)
    result = overlap(before, after)
    assert result["overlapped_windows"] == 2
    assert result["prefill_chunks"] == 2
    assert result["between_chunk_windows"] == 1
    assert result["chunk_jobs"] == 1
    assert result["trace_dropped"] == 1


def test_overlap_requires_a_trace_before_the_join(tmp_path):
    empty = trace(tmp_path / "before.json")
    with pytest.raises(RuntimeError, match="before the join"):
        overlap(empty, empty)


def test_read_and_draft_counts_use_the_native_request_summary():
    log = ("basalt serve: prompt 17 tokens = 5 reused + 12 read in 9 ms, drafts accepted 1 of 2\n"
           "basalt serve: prompt 16664 tokens = 0 reused + 16664 read in 3000 ms, drafts accepted 8 of 9\n"
           "basalt serve: elastic KV: 16384 cells backed (+113 MiB), the expert cache 24576 -> 24576")
    counts = native_activity(log, 16664)
    assert counts["cold_read_verified"] and counts["checkpoint_reuse_observed"] and counts["kv_growth_observed"]
    assert (counts["drafts_accepted"], counts["drafts_offered"]) == (9, 11)
    assert not native_activity(log, 17)["cold_read_verified"]
    assert not native_activity(log.replace("16664 read", "9 of 16664 read"), 16664)["cold_read_verified"]


def test_interleaved_mtp_cannot_pass_as_concurrent_prefill(tmp_path):
    before = trace(tmp_path / "before.json", ("batch_window", 1, 4))
    after = trace(tmp_path / "after.json", ("prefill_chunk", 30, 12), ("prefill_chunk", 10, 8),
                  ("batch_window", 5, 2), ("batch_window", 16, 3), ("batch_window", 19, 4),
                  ("batch_window", 29, 5), ("batch_window", 45, 2))
    result = overlap(before, after)
    assert (result["between_chunk_windows"], result["overlapped_windows"]) == (1, 0)
    assert not verified_schedule(result, "cold-join")
    assert not verified_schedule(dict(result, drafts_offered=0), "interleaved-join")
    assert verified_schedule(dict(result, drafts_offered=7), "interleaved-join")
    assert not verified_schedule(dict(result, drafts_offered=7, trace_dropped=1), "interleaved-join")
    shared = dict(result, chunk_jobs=2, overlapped_windows=5, between_chunk_windows=0, drafts_offered=7)
    assert verified_schedule(shared, "cold-join")
    assert not verified_schedule(shared, "interleaved-join")


@pytest.mark.parametrize("source", ["slot 2's", "the prompt"])
def test_resume_needs_the_exact_interrupted_prefix(source):
    first = f"{source} read gives way at 65536 of 83000 tokens\nprompt 83000 tokens = 0 reused + 65536 of 83000 read\n"
    rest = "prompt 83000 tokens = 65536 reused + 17464 read in 1 ms"
    assert yield_evidence(first + rest, 83000) == {
        "yield_at": 65536, "initial_read_cold": True, "resumed_from_yield": True}
    assert not yield_evidence(first + rest.replace("65536", "65535"), 83000)["resumed_from_yield"]
    assert not yield_evidence(rest, 83000)["yield_at"]
    assert not yield_evidence(first.replace("0 reused", "1 reused") + rest, 83000)["initial_read_cold"]
