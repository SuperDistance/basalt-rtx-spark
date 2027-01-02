# How to read the measurements

The runs began on December 31, 2026 on one HP OmniBook X with an RTX Spark N1X. All results in this directory used
80 GiB for the GPU and 48 GiB for Windows out of 128 GB. Windows reported about 46 GiB of usable host memory.
All reported runs used AC power. Windows 11 build 28000 used its Balanced base scheme and Performance power mode.
SparkHelper reported the Performance profile, Active cooling and a Performance fan setting. Direct firmware
readback needed elevation, so the fan setting here is the configured profile. The firmware split and power
settings stayed unchanged. I unloaded the idle local model and ran the comparisons serially.

## Builds and inputs

| ID | Source | Identification |
| --- | --- | --- |
| A | [0.8.0-rtx-spark.2](https://github.com/SuperDistance/basalt-rtx-spark/releases/tag/v0.8.0-rtx-spark.2) | `7af7c88095330118791f6f29c315702a83b25f56` |
| U | [Basalt v0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | `09a63c28966a905ba28752d74fd99a7ce970c961` |
| P | Port before the serving and BF16 prefill changes | `f83d4316ac35b5911e470bb840f8027ff348af99` |
| Q | Port with earlier yielding and the BF16 prefill change | `3c90faa3880e03ae09945424fb85153bb0b44bcf` |
| T | 0.12.0-rtx-spark.1 benchmark build | `ef50968b3306ff24115d130b65165751512e9d62` |
| O | T with the explicit resident budget omitted | Same executable as T |

A came from the previous published ZIP. P, Q and T came from fresh ZIP extractions. The stock executable reports
`unknown` for its commit because it was built from an archive. [Source check](stock-archive.json) records the
comparison against the tag and the hashes of the resulting binaries. T adds shorter turns between MTP windows and checks the last
balanced chunk before letting a prompt give way. Its ZIP SHA-256 was
`9cbba079d63ff575d4023f05f5ff0549eec4943d18bbaefd4ceae0fa65f37b98`.
See the [release notes](https://github.com/SuperDistance/basalt-rtx-spark/releases/tag/v0.12.0-rtx-spark.1)
for the comparison between T and the ZIP built from the squash merge.
The per-run records include executable hashes, native or server commands, model file names, placement evidence and telemetry. Absolute paths are replaced by
placeholders. `<repo>` is the candidate checkout and `<engine>` is that run's build or extracted release.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen3.8-FN-UD-IQ3_XXS.basalt` | 87,602,085,467 | `b59b35000409e7a0f1ecaaae2d6c1cbbd4a933697183cffa4724f5dcf1dd9a11` |
| Flash Next `.ple` | 28,800,139,264 | `1e8d8b17fd80df941f202f36d37bd05c2181d36cbf3e2520a945d4b131bfa766` |
| `Qwen4-35B-A3B-NVFP4.basalt` | 34,384,266,513 | `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371` |
| A3B `.ple` | 11,520,258,048 | `cd720cc0146767267d846b745fe9f2b70387e768f77801dea57b92cdcf4c53da` |

The port targets Windows Arm64 and `sm_121`. The host used NVIDIA driver 621.24, CUDA 13.5 and MSVC 19.52.
GPU 0 was the only visible device. The shell left `CUDA_MODULE_LOADING` unset.
Get the packs from [Flash Next](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) and
[Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
On Windows, the [stock 0.12 reader](https://github.com/jesdga95/basalt/blob/09a63c28966a905ba28752d74fd99a7ce970c961/src/ngram/ple_reader.cpp#L544-L551)
opens the original pack through the Windows file cache for `--ple-io direct`. Both Spark releases use
a [separate file](../../../src/ngram/ple_reader.cpp) with unbuffered reads for the same option here.
First-run file creation is outside the comparison. The stock and port tests compare both implementations
with the same flags, including `--adapt-swaps 0`.

## Measurements

A four-run comparison starts a fresh process for each run, in baseline, candidate, candidate, baseline order.
The Flash Next [reverse-order repeat](native.md#flash-next-in-reverse-order) puts 0.12 first and last.
The change is the ratio of the two run means minus one. Each comparison uses the same pack on both sides.
For the resident budget test the order is T, O, O, T and changes are reported as specified in its table.
Conclusions are limited to this device and memory split. Clocks vary even on AC. Treat small differences
and runs with unequal power states cautiously. Individual timings and the slower runs are retained.

- **Native** runs use `basalt-bench` with the fixture order and warm-up built into the tool. Context is 67,584
  for the long-prompt sweep. Conversation and prose sample at temperature 0.6, top-p 0.95 and top-k 20.
  Structured output uses temperature zero. All runs use `--seed 1` for sampling and the prompt generator.
  The native prefill fixtures include an instruction and a suffix, so the prompt lengths exceed the targets.
  Decode windows measure verifier passes. An accepted draft can add multiple tokens to a pass.
- **Serving** runs use four 262,144-token slots with INT8 KV. The pinned comparison uses `--spec 8`,
  `--resident-budget-gib 1` and all experts on GPU 0. Flash Next uses `--expert-cache 24576 --ple-io direct`
  and A3B uses `--expert-cache 10240 --ple-io vram`. Flash Next drafts with MTP and A3B with DFlash2.
  The verification row budget stays automatic. Setup comparisons let each ZIP write its own configuration.
- **BetterBench 0.6.1** runs the [preset](../../betterbench-config.json) as 17 calls to the same loopback
  server per run. Each call selects one decode category, prompt depth or concurrency. That gives 160 measured
  single requests, 40 cold reads and 192 mixed requests across concurrency 1–4. The assembly section of
  `results.json` records the per-call settings, corpus hashes and sample-size warnings. The native request
  counters are snapshots after each call. Their rolling history overlaps and must not be summed.
  The preset adds a unique nonce and samples at temperature 0.7, top-p 0.95 and top-k 20 without a fixed
  seed. Prompt lengths and replies can vary. The native fixtures and greedy tests provide separate controls.
- **Single-stream decode** reports all eight scenario medians. The preset gives code 30%, reasoning 20%,
  prose 15%, JSON 15%, file editing 10% and summarization 10% in the weighted rate. Chat and math
  appear separately. The short TTFT includes all 160 single requests, including chat and math.
  TTFT values are medians unless marked p95. For p95, sort the times and interpolate at zero-based
  index 0.95 × (sample count − 1). Compute that percentile in each run before averaging the two runs.
- **Cold prompts** use the measured token count, which can be considerably below a BetterBench target.
  TTFT means wall time from submission to the first output token. At each depth the report takes separate
  medians for input rate, length and latency. Dividing one median by another need not reproduce the third.
  [report.py](report.py) checks the retained request counts and zero cached prefill tokens, then redraws the charts.

## Power and cooling

`nvidia-smi` returned `[N/A]` for the GPU power limit. Every wattage is measured draw. The driver was sampled
once per second. Per-process `busy` records use samples at or above 80% GPU utilization across the invocation.
For the cold fourth request, `while_joining` restricts that window to submission through its first token.
Separate rail records cover CPU cores, GPU and NPU. Combined samples require all three readings at that instant.
Missing readings are excluded. This sum omits the display, memory and other system loads.

A separate monitor sampled AC status once per second. The first Flash Next candidate attempt switched
to battery during the 32K target. The runner stopped and unloaded the model. I excluded the entire
interrupted attempt. After Windows restarted I repeated the whole four-run sequence to keep the builds
on one boot. All 31,339 power-source samples for the eight retained BetterBench runs reported AC.
Battery readings ranged from 96% to 100%. These counts cover setup and the pauses between calls.

The long A3B quality run also stayed on AC but the battery level changed from 91% to 85% on A and
from 97% to 74% on T. These runs compare output probabilities. Their elapsed times play no part
in the throughput comparison. See the [quality run records](a3-full/runs.json) for the power samples.

The completed [earlier baseline](preboot-fn/01-A1/results.json) is retained separately from the paired
comparison. It measured 98.95 weighted single-stream tok/s, 126.45 tok/s with four streams and 389 ms
median short TTFT. Those 392 requests are excluded from the 3,136 in the main tables.
[Earlier settings](preboot-fn/01-A1/run.json) · [Earlier power](preboot-fn/01-A1/power.json)

BetterBench follows the earlier comparison’s 30% busy threshold for the P0 check and the reported GPU watts
in `power.json`. The more restrictive telemetry in `run.json` uses the 80% threshold. The cooldown target
is 120 continuous seconds under 56 °C and 15 W, sampled about every five seconds with an eight-minute cap.
Keep the first successful attempt with at least 90% of busy readings in P0, otherwise the successful attempt
with the highest P0 share of up to three. Selection uses power state alone. Power for a group of calls is
weighted by its busy sample counts. The raw attempt records include cooling duration, clock state and draw.
