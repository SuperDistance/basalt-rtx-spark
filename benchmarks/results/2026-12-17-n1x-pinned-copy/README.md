# The pinned copy of experts, uncapped and capped (December 17)

RTX Spark N1X laptop, 128 GB, **96 GiB GPU / 32 GiB Windows** split. Engine and packs of `v0.8.0-rtx-spark.2`.
Each model ran with the settings `setup.cmd` writes for it, alternating uncapped / capped / uncapped / capped
(`--resident-budget-gib 1`), one server per run:

```
Qwen4-35B-A3B (NVFP4): basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-running 4 --max-context 262144 --gpu 0 --vision dynamic --ple-io vram
Flash-Next (UD-IQ3_XXS): basalt serve models/Qwen3.8-FN-UD-IQ3_XXS.basalt --kv int8 --max-running 4 --max-context 262144 --gpu 0 --vision dynamic --spec 8
```

In every run each model's experts were all on the GPU ("experts live in VRAM ... 100%"). Without a budget the engine
still page-locks a RAM copy of experts, bounded to 45% of total RAM: 8.9–9.2 GiB for Qwen4-35B-A3B and 8.8 GiB for
Flash-Next here. Capped, the copy is 1.0 GiB.

Per run: memory 10 s after the server reported loaded, three greedy prompts (code, chat, prose; 512 tokens, each twice),
then two cold prompt reads of about 16K and two of about 64K tokens.

| Model | Copy | Engine working set | RAM free | Decode code / chat / prose (tok/s) | 16K read | 64K read |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | uncapped | 14.2 / 14.5 GiB | 3.7 / 4.8 GiB | 194 / 98 / 94 | 7,688 | 7,116 |
| Qwen4-35B-A3B | **1 GiB** | **6.3 / 6.3 GiB** | **11.3 / 12.3 GiB** | 194 / 98 / 94 | 7,533 | 7,085 |
| Flash-Next | uncapped | 15.8 / 15.8 GiB | 4.0 / 3.4 GiB | 123 / 80 / 74 | 2,621 | 2,712 |
| Flash-Next | **1 GiB** | **8.3 / 8.3 GiB** | **10.8 / 10.6 GiB** | 123 / 79 / 73 | 2,589 | 2,697 |

Memory columns give both runs of each arm; speeds are means over both runs (tok/s, reads in prompt tokens per second).

- **Same text.** Each prompt's eight replies per model (four runs, two each) hashed the same (`results.json`, `reply_sha256_16`).
- **Decode within about 1%.** Qwen4-35B-A3B's means match to 0.2%; Flash-Next's chat is 1.1% lower capped (78.9
  against 79.7 tok/s), its code and prose under 0.7%.
- **Prompt reads 1–2% slower at 16K, under 1% at 64K** with the cap.
- **7–8 GiB more RAM for Windows**: the engine's working set falls by 7.5–7.9 GiB.

`setup.cmd` caps the copy where the GPU's share holds every expert with 16 GiB to spare (at 96 / 32 for both models;
at 80 / 48 and 64 / 64 for Qwen4-35B-A3B only). Elsewhere some experts run from that copy, so it stays uncapped.
