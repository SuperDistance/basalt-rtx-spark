# Basalt RTX Spark release `v0.4.1-rtx-spark.3` · November 28, 2026

This run refreshes the release ZIP row of the [results table](../../README.md). It is the published Windows Arm64 ZIP
of [`v0.4.1-rtx-spark.3`](https://github.com/SuperDistance/basalt-rtx-spark/releases/tag/v0.4.1-rtx-spark.3), unpacked
and started as downloaded, on the same laptop, cooling, memory split and BetterBench 0.6.1 preset as the
[November 27 source-build runs](../2026-11-27-n1x-main-rerun). The ZIP is built from `main` at `314303f2`, so it has the
capped first thinking pass and the `device_copy` fix of the source-build rows.

| Run | Quant | Weighted decode (tok/s) | 1 / 2 / 3 / 4 chats (tok/s) | Median first token | Prompt read at 2K / 8K / 16K / 32K / 64K (tok/s) | Busy decode GPU W |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [release-iq3](release-iq3) | `UD-IQ3_XXS` | 103.53 | 93.1 / 105.8 / 117.7 / 121.5 | 311 ms | 1,828 / 2,224 / 2,386 / 2,372 / 2,433 | 53.9 |

The November 25 release ZIP (`v0.4.1-rtx-spark.2`) scored 97.10 weighted on the same preset, so the `.3` ZIP is 6.6%
faster in single-chat decode. The server started with the ZIP's defaults: four 262,144-token slots, INT8 KV and MTP
window 8. [`server-command.txt`](release-iq3/server-command.txt) has the command line.

## How the run was assembled

The method is the [November 25 one](../2026-11-25-n1x-rerun#how-the-runs-were-assembled): seventeen cooled pieces
against one server process, each kept when the GPU was in P0 for at least 90% of busy samples, otherwise the best of
three tries. `pieces.json` and `power.json` list every try.

- **Three pieces were run again.** In the first pass, the 32K and 64K prompt reads and the one-chat concurrency level
  overlapped other work on the laptop that took 1.2–1.4 GB of memory. The engine's low-memory guard (it keeps 2 GiB
  free) stopped some of their requests. Those tries are marked `dropped` in `pieces.json` and not used. The three
  pieces ran again against a fresh server of the same ZIP, with nothing else running; that server's log is in
  [release-iq3-redo2](release-iq3-redo2).
- **Deep prompt reads.** The 32K and 64K reads stayed below 90% P0 in all three new tries (kept shares 0.86 and 0.85)
  while the GPU drew 57–58 W. As on November 25 and 27, the driver labels part of heavy IQ3 prefill as P4 at full
  power, so this is a P-state label, not a power drop.
- Every other piece ran once at a P0 share of 0.985 or more.
