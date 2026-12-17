# Basalt RTX Spark v0.8.0-rtx-spark.1 · December 16, 2026

These runs refresh the README's numbers for v0.8.0-rtx-spark.1, the fork's resync onto upstream Basalt 0.8.0.

**Setup:**
- One 128 GB RTX Spark N1X with a 96 GiB GPU / 32 GiB Windows split, on AC power with the laptop's performance profile.
- The engine is the release ZIP's `basalt.exe`, built from `b4e3b1cf0`.
- BetterBench 0.6.1 with the shared preset, run in pieces by the same method as the [November 27 runs](../2026-11-27-n1x-main-rerun#how-the-runs-were-assembled): one BetterBench call per decode scenario, prompt depth and number of chats, each on a cool GPU (under 56 °C), kept when the GPU stayed in P0 for at least 90% of busy samples.
- [`merge_pieces.py`](merge_pieces.py) merges each run's kept pieces into its `results.json` and `power.json`.

## Qwen3.8-Flash-Next `UD-IQ3_XXS`

**Server flags:** `--kv int8 --max-context 262144 --max-running 4` (four 262,144-token slots, MTP 8). The exact command is in [rel-fn/server-command.txt](rel-fn/server-command.txt).

| Run | Weighted decode (tok/s) | 1 / 2 / 3 / 4 chats (tok/s) | Median first token | Prompt read at 2K / 8K / 16K / 32K / 64K (tok/s) | Busy decode GPU W |
| --- | ---: | ---: | ---: | ---: | ---: |
| [rel-fn](rel-fn) (full run) | 103.19 | 87.9 / 103.3 / 115.7 / 124.8 | 582 ms | 1,201 / 2,477 / 2,604 / 2,724 / 2,773 | 54.4 |
| [rel-fn-d2](rel-fn-d2) (decode only) | **103.32** | | | | 55.2 |
| [rel-fn-d3](rel-fn-d3) (decode only) | 102.12 | | | | 55.0 |

[fn-headline](fn-headline), rebuilt by its `combine.py`, is what the README's charts use. It takes the decode scenarios of the best of the three decode runs and the rest from the full run, the same method as November 27.

**Against November 27** (`main` at the time, IQ3, the same split and preset):
- **Decode:** within 2%. The full runs gave 103.19 against 100.34; the best decode runs gave 103.32 against 105.44.
- **Four chats:** within 2% (124.8 against 125.3).
- **Long prompt reads:** faster from 8K tokens up (2,773 against 2,404 tok/s at 64K).
- **Short prompts:** slower. 1,201 against 1,928 tok/s at the 2K target, and a median first token of 582 against 267 ms.

### First token

[`ttft.py`](ttft.py) starts a release's server with no other flags and sends 20 distinct prompts of 110 tokens one after another, each new from its first token, so nothing is reused. Each asks for one output token at temperature 0, and the script times the whole request. The table gives the median, fastest and slowest of the 20.

| Server | Median | Fastest | Slowest |
| --- | ---: | ---: | ---: |
| v0.4.1-rtx-spark.3 | 419 ms | 267 ms | 572 ms |
| v0.6.2-rtx-spark.1 | 408 ms | 271 ms | 548 ms |
| v0.7.2-rtx-spark.2 | 547 ms | 519 ms | 673 ms |
| v0.8.0-rtx-spark.1 | 516 ms | 484 ms | 701 ms |
| v0.8.0, `--exp f16_elastic=0` | 517 ms | 493 ms | 697 ms |
| v0.8.0, `--short-read 128` | 583 ms | 564 ms | 791 ms |
| v0.8.0 again | 514 ms | 493 ms | 668 ms |

The slower short prompt came with 0.7. The engine's log shows where the time goes:
- v0.6.2 reads a 103-row chunk in about 210 ms, and v0.8.0 in about 430 ms.
- Keeping the dense layers' FP16 copies out (`f16_elastic=0`) does not change it.
- Sending a 110-token prompt through the decode windows (`--short-read 128`) is slower.

The cause is not yet found.

## Qwen4-35B-A3B NVFP4

**[rel-a3b](rel-a3b):** the same piece method, with the n-gram table on the GPU as `setup.cmd` sets it at this split (`--kv int8 --max-context 262144 --max-running 4 --ple-io vram`).

| | Result |
| --- | --- |
| Weighted decode | 157.66 tok/s |
| Decode by scenario (tok/s) | chat 132.3, code 178.5, prose 101.4 |
| 1 / 2 / 3 / 4 chats | 140.3 / 215.9 / 256.0 / 287.7 tok/s |
| First token, median | 161 ms at one chat, 254 ms at four |
| Prompt read at 2K / 8K / 16K / 32K / 64K | 4,864 / 7,414 / 7,546 / 7,445 / 7,051 tok/s |
| Busy decode GPU | 48.8 W |

The 2K piece's first try ran at a P0 share of 0.75. Its second try, at 1.00, is the one kept.

**[a3b-table](a3b-table):** the README's A3B table row for 128 GB, `t128`.

| Measurement | Result |
| --- | --- |
| `basalt-bench` decode, conversation / structured / prose | 132 / 285 / 100 tok/s |
| `basalt-bench` prompt reads at 16K / 32K / 64K | 8,041 / 7,655 / 7,381 tok/s |
| Four code streams ([`code4.py`](code4.py): four different code prompts, 1,024 output tokens each, at temperature 0, against a fresh server) | 393.6, 409.8 and 405.6 tok/s; median 405.6 |
| Weights on the GPU | 19.1 GiB |

The `basalt-bench` settings were `-t conv,struct,prose -p 16384,32768,65536 --seed 42`, with the flags above.

**Smaller machines.** The 64 GB and 32 GB rows were tried by capping the GPU as on December 9 (`t64`, `t32`), with the flags `setup.cmd` writes for those sizes:
- In `t64` (`--vram-reserve-mib 65536 --ple-io ram`) the engine held the n-gram table in RAM, put 12.2 GiB of weights on the GPU instead of 19.1, and read 7 GiB of experts from the SSD for lack of free RAM (21 GiB available at start). Decode fell to 45 / 138 / 42 tok/s and four code streams to 92 tok/s.
- `t32` (`--vram-reserve-mib 81920 --resident-budget-gib 6`) did not start: no VRAM was left for the expert cache.

A capped GPU on this 96 / 32 laptop is not a real 64 or 32 GB machine: the integrated GPU reports 113 GB in all here, and the host side's free RAM differs. On December 9 the same caps ran at an 80 / 48 split with more free RAM. So the README keeps the December 9 rows for those sizes. Whether a real 64 GB machine on v0.8.0 places its weights as on December 9 is not tested.

[`a3b_chart.py`](a3b_chart.py) draws the README's A3B chart from `rel-a3b` and the December 6–8 reference runs.
