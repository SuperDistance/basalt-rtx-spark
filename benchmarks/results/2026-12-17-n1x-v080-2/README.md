# Basalt RTX Spark v0.8.0-rtx-spark.2 · December 17, 2026

These runs refresh the README's Flash-Next numbers with the refreshed v0.8.0-rtx-spark.2 ZIP, which fixes the short-prompt slowdown that [v0.8.0-rtx-spark.1](../2026-12-16-n1x-v080) still had.

**Setup:**
- One 128 GB RTX Spark N1X with a 96 GiB GPU / 32 GiB Windows split, on AC power with the laptop's performance profile.
- The engine is the release ZIP's `basalt.exe`, built from `7af7c8809`.
- BetterBench 0.6.1 with the shared preset, run in pieces by the same method as [December 16](../2026-12-16-n1x-v080): one BetterBench call per decode scenario, prompt depth and number of chats, kept when the GPU stayed in P0 for at least 90% of busy samples. [`merge_pieces.py`](../2026-12-16-n1x-v080/merge_pieces.py) merges each run's kept pieces into its `results.json` and `power.json`.
- **Cool-down:** each piece starts on an idle GPU under 56 °C, as on December 16, for the eight decode scenarios and the 2K read. After the 2K read the loaded server's idle GPU stayed at 58–62 °C for 20 minutes, so the full run was resumed on a fresh server for the remaining pieces with the limit at 62 °C, and the second decode run used 62 °C too. Every piece still started at 43–54 °C, and all kept pieces ran in P0 for 90–100% of busy samples.

## Qwen3.8-Flash-Next `UD-IQ3_XXS`

**Server flags:** `--kv int8 --max-context 262144 --max-running 4` (four 262,144-token slots, MTP 8), the n-gram table read from the SSD (the default, and what `setup.cmd` sets at this split). The exact command is in [rel-fn/server-command.txt](rel-fn/server-command.txt).

| Run | Weighted decode (tok/s) | 1 / 2 / 3 / 4 chats (tok/s) | Median first token | Prompt read at 2K / 8K / 16K / 32K / 64K (tok/s) | Busy decode GPU W |
| --- | ---: | ---: | ---: | ---: | ---: |
| [rel-fn](rel-fn) (full run) | 104.21 | 92.9 / 111.6 / 127.9 / 137.0 | 308 ms | 2,013 / 2,462 / 2,602 / 2,709 / 2,766 | 54.8 |
| [rel-fn-d2](rel-fn-d2) (decode only) | **104.50** | | | | 54.7 |

[fn-headline](fn-headline), rebuilt by its `combine.py`, is what the README's charts use. It takes the decode scenarios of the better of the two decode runs and the rest from the full run, the same method as December 16 (which took the best of three).

**Against v0.8.0-rtx-spark.1** (December 16, the same split, flags and preset):
- **Short prompts:** fixed. 2,013 against 1,201 tok/s at the 2K target, and a median first token of 308 against 582 ms.
- **Chats at once:** 137.0 against 124.8 tok/s at four chats, 92.9 against 87.9 at one.
- **Decode:** within 1%. The full runs gave 104.21 against 103.19; the best decode runs gave 104.50 against 103.32.
- **Long prompt reads:** unchanged from 8K tokens up (2,766 against 2,773 tok/s at 64K).

The scenario medians:

| Scenario | v0.8.0-rtx-spark.1 best run | v0.8.0-rtx-spark.2 rel-fn-d2 | v0.8.0-rtx-spark.2 rel-fn |
| --- | ---: | ---: | ---: |
| chat | 90.1 | 92.6 | 89.6 |
| code | 104.1 | 106.8 | 104.9 |
| file_edit | 115.9 | 124.3 | 118.4 |
| json | 125.0 | 125.1 | 125.4 |
| math | 116.5 | 115.4 | 113.4 |
| prose | 84.6 | 85.3 | 85.2 |
| reasoning | 91.0 | 89.6 | 91.0 |
| summarization | 108.5 | 105.7 | 111.1 |
| **weighted** | **103.32** | **104.50** | **104.21** |
