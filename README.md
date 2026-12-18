# Basalt RTX Spark

### A 120B-class model at 104 tokens/s on your RTX Spark laptop. Native Windows on Arm, no WSL.

Run **Qwen3.8-Flash-Next**, a ~120B-parameter mixture-of-experts model, entirely on an NVIDIA RTX Spark N1X laptop:
**104 tok/s** for one chat, **137 tok/s** across four, long prompts read at up to **2,766 tok/s**, at about **55 W**
of GPU power, and nothing leaves the machine.

**New: Qwen4-35B-A3B** (35B parameters, 3B active per token), the pick for RTX Spark machines with 48 to 64 GB. On
Basalt's `NVFP4` pack it decodes **132 tok/s** for one chat and **288 tok/s** across four, and reads a 64K-token prompt
at **7,381 tok/s**, with about 19 GiB of weights on the GPU. [Qwen4-35B-A3B](#qwen4-35b-a3b)

**The goal:** a customized engine that serves Qwen3.8-Flash-Next and Qwen4-35B-A3B at top speed on RTX Spark machines
running Windows on Arm: the fastest single-chat decode and prompt reads, up to four streams at once, and benchmarks and
guidance to pick the model and quant that fit your machine.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Windows on Arm64](https://img.shields.io/badge/Windows-Arm64-0078D4)
![RTX Spark N1X](https://img.shields.io/badge/NVIDIA-RTX%20Spark%20N1X-76B900)
![CUDA sm_121](https://img.shields.io/badge/CUDA-sm__121-426417)

**[⬇ Download for Windows Arm64](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest)** ·
[Quick start](#quick-start) · [Results](#results) · [Which quant?](#which-quant) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [How it gets its speed](#how-it-gets-its-speed) ·
[Share a benchmark](docs/community.md) · [Discussions](https://github.com/SuperDistance/basalt-rtx-spark/discussions)

<p>
  <a href="docs/showcase/realtime-chat"><img src="docs/showcase/realtime-chat/chat.webp" width="49%" alt="One chat streaming in real time on the laptop: 970 tokens in 9.29 s, 106 tok/s decode, first token 0.12 s."></a>
  <a href="docs/showcase/orbital-transfer"><img src="docs/showcase/orbital-transfer/preview.webp" width="49%" alt="The Long Way Up, an animated orbital transfer drawn by Flash-Next on RTX Spark."></a>
</p>

*Left: [one chat in real time](docs/showcase/realtime-chat), 106 tok/s. Right: an [animated orbital transfer](docs/showcase/orbital-transfer) Flash-Next wrote from one prompt in 123 s.*

![Single-chat decode: 104.50 output tok/s on IQ3 with v0.8.0-rtx-spark.2 (the better of two decode runs; the full run gave 104.21), and 94.26 on NVIDIA FP4-Local and 95.37 on NVFP4-DQ6_K from November 27. On the same laptop the Arm64 port (November 24, IQ3) reaches 84.05, TensorFold 60.82 and native vLLM 55.39 (both NVIDIA FP4-Local), and native llama.cpp 46.49 (UD-IQ3_XXS). The second column shows four-chat output: 137.0, 106.1 and 105.2 for this project against 85.2, 98.1, 105.6 and 68.6. The third shows cold prompt reads at the 64K target: 2,766 tok/s on IQ3, against 1,999 for the Arm64 port, 1,933 for TensorFold, 2,264 for vLLM and 767 for llama.cpp.](benchmarks/img/engines-v080-overview-64k.svg)

- **Faster than the other engines on this laptop, on the same quant.** One chat decodes 1.7× as fast as native vLLM
  and 1.55× as fast as TensorFold on NVIDIA FP4-Local (94.26 against 55.39 and 60.82 tok/s), and 2.2× as fast as
  llama.cpp on `UD-IQ3_XXS` (104.50 against 46.49). [Results](#results)
- **No frozen chats.** A 35K-token prompt joining three running chats starts answering in 17 s, and no chat pauses for
  more than 0.8 s. llama.cpp (on `UD-IQ4_XS`) paused the chats for 2.9 s and took 46 s. [Join test](benchmarks/results/2026-11-26-n1x-join-and-sparkdash)
- **A native Windows app.** No Linux, WSL or Docker: unzip, run `setup.cmd`, run `start.cmd`. Setup picks the model and quant for your memory.
- **Made for unified memory.** It places the model across the GPU's share and system RAM by itself, at whatever memory
  split your laptop uses, and leaves a share of the RAM free for your other apps.
- **Faster, same output.** Every engine change is checked to give the same greedy text as before, one request at a
  time and batched.
- **Drop-in API.** OpenAI- and Anthropic-compatible endpoints, so chat apps and coding agents connect unchanged.
  Image input is on: send images the way those APIs do.

### Qwen4-35B-A3B

![Qwen4-35B-A3B on this project, Basalt's NVFP4 pack with v0.8.0-rtx-spark.1 on the 128 GB laptop, against TensorFold and llama.cpp. Single-chat decode on the chat scenario: 132.3 output tok/s, against 67.8 for TensorFold c05d9ff3 with its unmerged Qwen4-35B-A3B commits on RadixArk's NVFP4, and 66.4 and 62.4 for native llama.cpp b13043 on UD-IQ3_XXS and UD-Q4_K_XL. Four-chat output, BetterBench's sampled chats: 287.7 against 162.9, 142.0 and 102.8. Cold prompt reads at the 16K target: 7,546 against 3,670, 1,970 and 2,038.](benchmarks/img/a3b-v080-overview-16k.svg)

| Machine | Pack | Decode, conv / struct / prose (tok/s) | 4 code streams (tok/s) | Prompt read, 16K / 32K / 64K (tok/s) | Weights on the GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 GB · 96 GiB for the GPU (v0.8.0, Dec 16) | Basalt `NVFP4` | 132 / 285 / 100 | 406 | 8,041 / 7,655 / 7,381 | 19.1 GiB |
| 64 GB · 32 GiB for the GPU (v0.7.2, Dec 9) | Basalt `NVFP4` | 131 / 292 / 95 | 344 | 7,448 / 7,381 / 7,197 | 19.1 GiB |
| 32 GB · 16 GiB for the GPU, 6 GiB of experts in RAM (v0.7.2, Dec 9) | Unsloth `UD-IQ3_XXS` | 114 / 241 / 90 | 156 | 2,961 / 3,362 / — | 13.6 GiB |

- **About 2× llama.cpp and TensorFold on this laptop.** One chat: 132.3 tok/s against 66.4 and 67.8. A cold 16K
  prompt: 7,546 tok/s against 2,038 and 3,670. Native vLLM for RTX Spark does not load this model yet.
- **Which pack.** `setup.cmd` downloads Basalt's `NVFP4`. On 32 GB, Unsloth's `UD-IQ3_XXS`, converted yourself, is faster.
  [Setup guide](docs/rtx-spark-setup.md#choose-a-model-and-memory-split) · [model guide](docs/models/qwen4-35b-a3b.md)
- **Same output with drafting on**, with the whole model on the GPU.

<details>
<summary>Comparisons, packs, the n-gram table in RAM, drafters and how it was measured</summary>

- **llama.cpp** (b13043, its fastest GGUF for each test): 2.0× the one-chat decode, 2.0× the four-chat output (287.7
  against 142.0), 3.7× a cold 16K read and 2.6× a cold 2K read (4,864 against 1,838 tok/s).
- **TensorFold** has no Qwen4-35B-A3B on its main branch, so it was built at c05d9ff3 with four unmerged commits that
  add the model and its DFlash 2 drafter, on RadixArk's [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  with four slots. This project is 1.95× on one chat, 1.8× on four (287.7 against 162.9) and 2.1× on a cold 16K read;
  TensorFold's first token comes sooner (108 / 155 ms on one / four chats, against 161 / 254 ms).
- **Packs.** Qwen publishes BF16 and FP8 only. `NVFP4` is Basalt's [pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
  from the BF16 weights (NVFP4 experts, int8 dense layers, both drafters). `UD-IQ3_XXS` is Unsloth's
  [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) converted with `convert.py`; its smaller experts keep
  more of the model on a 32 GB machine's GPU.
- **The n-gram table in RAM.** Each token reads 90-byte rows at scattered places in the pack's 10.7 GiB n-gram table,
  from the SSD by default. On 64 GB `setup.cmd` holds it in RAM (`--ple-io ram`) and the GPU reads the rows from
  there: 8% faster conversation, 10% prose, 11% on a 32K read. Where the GPU's share holds it beside every expert with
  24 GiB to spare (a 64 GiB share or more), `setup.cmd` puts it on the GPU instead (`--ple-io vram`): the same text,
  and the table takes no RAM. 2 MiB pages help the scattered reads: the table
  spans about 5,500 of them instead of 2.8 million 4 KB pages, which the GPU's address-translation cache cannot hold.
  To allow them, run `grant-lock-pages.ps1` once as administrator and sign in again; otherwise ordinary pages are used.
  (Measured as a whole against the SSD; the pages' own share was not measured apart.)
- **Greedy identity.** With the whole model on the GPU, greedy text is identical with DFlash 2, MTP or no drafting,
  one request or four, run to run. On 32 GB some experts run on the CPU and their placement moves, so text can differ
  between runs ([details](docs/precision/quality.md#greedy-identity)).
- **Against v0.7.2-rtx-spark.2** (same laptop and split, December 16). With the n-gram table on the SSD in both,
  v0.8.0 decodes chat / code / prose at 133.5 / 172.1 / 101.9 tok/s against 126.1 / 156.5 / 98.3, and four chats at
  273.6–277.1 against 253.4. As `setup.cmd` sets it, with the table on the GPU: 132.3 / 178.5 / 101.4 and 287.7.
- **Drafters.** DFlash 2 is the default. MTP (`--drafter mtp`) is faster on prose (109 against 96 tok/s) and slower on
  structured output, long reads and four streams; DMTP was slower everywhere.
- **How measured.** 128 GB laptop, INT8 KV, DFlash 2, one run per number on a cool GPU.
  - **128 GB row, chart and comparisons:** v0.8.0-rtx-spark.1 on December 16, 96 GiB GPU / 32 GiB host, the n-gram
    table on the GPU (`--ple-io vram`, as `setup.cmd` sets it here). The row: `basalt-bench` community fixtures (seed 42)
    and four greedy code streams, four different code prompts of 1,024 output tokens each at temperature 0
    ([`code4.py`](benchmarks/results/2026-12-16-n1x-v080/code4.py)). The chart: BetterBench pieces.
  - **64 and 32 GB rows:** v0.7.2-rtx-spark.1 on December 9 at 80 GiB GPU / 48 GiB host, the GPU capped with
    `--vram-reserve-mib` (and `--resident-budget-gib 6` on 32 GB), and four greedy code requests from an earlier client
    with other prompts, so their stream column is not comparable with the 128 GB row's. The same caps at the 96 / 32
    split do not stand in for those machines ([why](benchmarks/results/2026-12-16-n1x-v080#qwen4-35b-a3b-nvfp4)), so
    these rows are not refreshed.
  - **References:** TensorFold and llama.cpp ran December 6–8 at 64 / 64 GiB. The chart's four-chat 287.7 is below the
    table's 406 because it is 48 mixed requests sampled at temperature 0.7, where drafts land less often.

</details>

## Quick start

You need an RTX Spark machine with 32 GB or more, a current NVIDIA driver, the ARM64 Visual C++ runtime, Python 3.12+,
and free disk for the model: about 115 GB for Flash-Next, 48 GB for Qwen4-35B-A3B.

1. Download the Windows Arm64 ZIP from [Releases](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest) and
   extract it. The CUDA libraries are inside.
2. Run `setup.cmd`. It creates the Python environment, reads how much memory the machine has and how much of it the
   GPU gets, and recommends a model, quant and port: Qwen3.8-Flash-Next `UD-IQ3_XXS` on a 128 GB machine,
   Basalt's Qwen4-35B-A3B `NVFP4` on 32 to 64 GB. It writes `basalt_config.json` and offers to download the pack.
3. Run `start.cmd`. It prints the address and model name to use: the web UI at `http://127.0.0.1:8080/`, and the
   OpenAI- and Anthropic-compatible API at `http://127.0.0.1:8080/v1` (any API key) with the default port. To switch
   model, quant or port later, run `start.cmd --setup`.

The first start writes the model's n-gram table beside it, once (about 29 GB for Flash-Next, 11 GB for
Qwen4-35B-A3B). Each model gets four slots and an INT8 KV cache.
[Setup guide and building from source](docs/rtx-spark-setup.md) ·
[Engine changes](docs/rtx-spark-setup.md#what-changed-from-basalt) · [Quality measurements](docs/precision/)

### Uncensored serving, out of the box

Each model is served under two names from one loaded copy, so each request picks one:

| Model name | What it runs |
| --- | --- |
| `flash-next`, `qwen4-35b-a3b` | the model as released |
| `flash-next-uncensored`, `qwen4-35b-a3b-uncensored` | the same weights with a refusal vector: it answers what the model would refuse |

Check the names your server lists at `http://127.0.0.1:8080/v1/models` (`start.cmd` prints both), and pick one per
request, or per chat in the web UI. The vector is a per-layer refusal direction, removed by projection
(`data/control-vectors`): [Cudecnik's](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection) for Flash-Next (layers 4 to 44,
Qwen Community License) and [alesha-pro's](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) for
Qwen4-35B-A3B (layers 1 to 39, Apache 2.0). The plain name writes the same text as a server without the vector. The
vector is one switch for the whole engine, so requests for the two names take turns: requests for one name run
together, and a request for the other name starts when they finish. A request can also set
`"experimental_speed_projection": true` or `false` itself. To serve one name only, remove `uncensored-alias` and the
`control-vector` lines from `basalt_config.json`.

## Results

One 128 GB RTX Spark N1X with a 96 GB GPU allocation and physical cooling. Every row ran the same 392-request
[BetterBench](benchmarks) preset.

| | Engine | Quant | Decode, 1 chat | Decode, 4 chats | First token | Prompt read, 2K / 64K |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **This project** | **Basalt RTX Spark** · v0.8.0-rtx-spark.2 | `UD-IQ3_XXS` | 104.50 | **137.0** | 308 ms | **2,013** / **2,766** |
| **This project** | **Basalt RTX Spark** · source build, Nov 27 | `UD-IQ3_XXS` | **105.44** | 125.3 | 267 ms | 1,928 / 2,404 |
| **This project** | **Basalt RTX Spark** · source build | `NVIDIA FP4-Local` | 94.26 | 106.1 | 353 ms | 1,715 / 2,561 |
| **This project** | **Basalt RTX Spark** · source build | `NVFP4-DQ6_K` | 95.37 | 105.2 | 358 ms | 1,706 / 2,660 |
| Reference · Nov 24 | Basalt + Arm64 port | `UD-IQ3_XXS` | 84.05 | 85.2 | 619 ms | 967 / 1,999 |
| Reference | TensorFold 1.3.7 | `NVIDIA FP4-Local` | 60.82 | 98.1 | **224 ms** | 1,946 / 1,933 |
| Reference | Native vLLM for RTX Spark 0.2.0 | `NVIDIA FP4-Local` | 55.39 | 105.6 | 244 ms | 1,779 / 2,264 |
| Reference | Native llama.cpp b12359 | `UD-IQ3_XXS` | 46.49 | 68.6 | 442 ms | 844 / 767 |

Decode and prompt reads are in tokens per second, and first token is for a short prompt.

- **Decode** is BetterBench's weighted result over eight scenarios. For v0.8.0 it is the better of two decode runs
  (104.50; the full run gave 104.21), and for the IQ3 source build the best of five (median 104.17, range
  100.34–105.44); their other columns come from each one's full run.
- **Same laptop, same settings.** Each reference engine ran on this laptop with the quant of a Basalt row, at the same
  power settings, through the same cooled, P0-checked pieces. v0.8.0-rtx-spark.2 ran on December 17, the source
  builds on November 27, and TensorFold, vLLM and llama.cpp on November 28. The Arm64 port row is from November 24,
  when it drew 49 W and Basalt 46–48 W; Basalt still led it by 10%.
- **Prompt reads** are cold, at the 2K and 64K targets (about 1,550 and 47,100 actual tokens).
- **v0.8.0 against November 27.** Decode holds within 1%, four chats are 9% faster (137.0 against 125.3), and
  prompts of 8K tokens and more read faster (+15% at 64K). At the 2K target prompts read at 2,013 against 1,928 tok/s,
  with a median first token of 308 against 267 ms.
- **The short-prompt fix.** The first v0.8.0 ZIP (v0.8.0-rtx-spark.1, December 16) read a 2K prompt at 1,201 tok/s,
  with a median first token of 582 ms; four chats gave 124.8 tok/s. The cause came in with the 0.7.2 resync: a
  link-speed setting meant for discrete cards sent prompts of 64 to 2,047 tokens down a slower expert path on this
  GPU. The refreshed v0.8.0-rtx-spark.2 ZIP fixes it, at the same output quality: with alternating builds, a
  110-token prompt takes 299–303 ms against 529–530 ms, and a 1,202-token prompt 645–659 ms against 1,232–1,533 ms
  ([first-token runs](benchmarks/results/2026-12-16-n1x-v080#first-token)).

[December 17 runs](benchmarks/results/2026-12-17-n1x-v080-2) ·
[December 16 runs](benchmarks/results/2026-12-16-n1x-v080) ·
[November 27 runs](benchmarks/results/2026-11-27-n1x-main-rerun) ·
[November 25 runs](benchmarks/results/2026-11-25-n1x-rerun) ·
[Release ZIP run](benchmarks/results/2026-11-28-n1x-release-3) ·
[Reference engines](benchmarks/results/2026-11-28-n1x-reference-engines) ·
[November 24 runs](benchmarks/results/2026-11-24-n1x-cooled-release)

<details>
<summary>Charts by scenario, number of chats and prompt depth; power, settings and the Apple M5 Max</summary>

![Median cold input tokens per second at five target prompt depths. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 (December 17), and NVIDIA FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-v080-prefill.svg)

![Median output tokens per second in eight decode scenarios. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 (December 17, the better of two decode runs), and NVIDIA FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-v080-decode.svg)

![Aggregate output tokens per second at one through four chats. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 (December 17), and NVIDIA FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-v080-concurrency.svg)

- **Settings.** Basalt used four 262,144-token slots, INT8 KV and MTP 8. Native vLLM ran with FP8 target KV and MTP 7.
  TensorFold ran its defaults (MTP plus copy drafts) with four streams at a 196,608-token window, the most its memory
  budget allows for four. llama.cpp used four slots over a 262,144-token context, flash attention and MTP 3. The
  source builds are `main`; v0.8.0 is the release ZIP's engine with the same flags.
- **Power.** Busy decode averaged 55.2 W GPU in v0.8.0's best IQ3 decode run (54.4 W in its full run), 52.1 W on
  FP4-Local and 53.3 W on NVFP4-DQ6_K; TensorFold drew 46.3 W, vLLM 44.3 W and llama.cpp 47.1 W. These runs logged
  the GPU only; in the November 24 IQ3 decode, which logged both, the CPU cores added 3.8 W. Each piece of
  each run started on a cool GPU and was kept only if the GPU stayed in P0.
  [How the runs were assembled](benchmarks/results/2026-11-27-n1x-main-rerun#how-the-runs-were-assembled)
- **Memory (November 24).** Both FP4 quants kept all 24,576 GPU expert slots. Whole-GPU memory had nearly identical
  medians (72.62 GiB DQ6_K, 72.77 GiB FP4-Local) and peaks of 75.03 and 78.23 GiB.
  [Measured source](https://github.com/SuperDistance/basalt-rtx-spark/commit/1bc565f277a3fb02c6182ea5ba0e9086b3f637e0) ·
  [DQ6_K telemetry](benchmarks/results/2026-11-24-n1x-nvfp4-dq6-k) · [vLLM run](benchmarks/results/2026-11-24-n1x-verified-default/vllm)
- **Apple M5 Max.** Strata lists 108.9 and 97.0 tok/s for IQ3_XXS on a 128 GB M5 Max (greedy, 200 tokens, a short
  question and a story). The same test on this laptop gave 104.0 and 71.5, so the M5 Max is faster there, most of all on
  the story, where the drafts keep only 1.8 tokens per window.
  [Same test here](benchmarks/results/2026-11-27-n1x-main-rerun#the-m5-max-test-on-this-laptop) ·
  [Strata Mac results](https://github.com/Niko1221/Strata/blob/25e2319149dd2865afb6489e9bc8fb2c092a0aaa/docs/MAC.md#measured-m5-max-128-gb)

</details>

**Have an RTX Spark laptop?** Stop the server and double-click `bench.cmd` in your release folder. In about ten
minutes it measures the [community preset](docs/community.md) and opens a post in
[Discussions](https://github.com/SuperDistance/basalt-rtx-spark/discussions/categories/benchmarks) with the result filled
in. A bot checks the row, and it joins the [community table](docs/community.md#runs) beside the DGX Spark runs.
Questions and comments are welcome in [Discussions](https://github.com/SuperDistance/basalt-rtx-spark/discussions)
too. For the full serving comparison above, use [BetterBench](benchmarks#running-it) (35-45 minutes).

## Which quant?

| Quant | Made by | Pick it for | Top-token agreement with BF16 |
| --- | --- | --- | ---: |
| `UD-IQ3_XXS` | Unsloth | **speed**: the default, fastest decode in the [results](#results) | 88.67% |
| `NVFP4-DQ6_K` | Basalt | closest to BF16, ~10% slower decode | **91.65%** |
| `NVIDIA FP4-Local` | NVIDIA (NVFP4, quantization-aware distilled) | NVIDIA's own weights, as native vLLM and TensorFold serve them | not measured on the same test |

Agreement is the quant publisher's measurement on the same 100 WikiText-2 chunks.
[Publisher’s quality test](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/fc721830e519ab52012d372e89b90d9a7df30ff2/README.md#quality)
NVIDIA publishes its checkpoint as `Qwen3.8-Flash-Next-FP4-Local`; this project converts it to `.basalt`.

<details>
<summary>All supported quants and per-prompt-type speeds</summary>

Basalt documents these Flash-Next quants: `NVFP4-DQ6_K`, `NVFP4-DQ8`, `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XS`, `UD-IQ3_XXS`,
`UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q8_0`, plus NVIDIA FP4-Local converted to `.basalt`.
[Basalt quant catalog](docs/models/qwen38-flash-next.md#pack) ·
[vLLM release recipes](https://github.com/devjeonghwan/vllm-for-rtx-spark/blob/e9412963ff4619da5f97f8b5e3c2dd274967df87/README.md)

Earlier N1X single-request tests, output tokens per second by prompt type (ranges span two runs per quant):

| | Engine / model | Quant | Conversation | Structured output | Prose |
| --- | --- | --- | ---: | ---: | ---: |
| **This project** | Basalt RTX Spark / Flash-Next | `UD-IQ3_XXS` | 79.0–84.1 | 141.3–147.0 | 73.3–75.4 |
| **This project** | Basalt RTX Spark / Flash-Next | `NVIDIA FP4-Local` | 81.6–82.7 | 133.5–136.1 | 68.3–69.2 |
| **This project** | Basalt RTX Spark / Qwen3.8-27B | `QUASAR-NVFP4` | 48.6 | 143.7 | 33.1 |
| Reference | Basalt + Arm64 port / Flash-Next | `NVFP4-DQ6_K` | 80.8 | 140.3 | 67.8 |

The Flash-Next IQ3 and FP4-Local runs alternated, with INT8 KV, MTP 8 and fully GPU-resident experts; busy GPU draw
was 36.8–42.4 W and 38.4–41.4 W. The Arm64 port used FP16 KV for its NVFP4-DQ6_K test. The 27B run used INT8 KV and a
16-token block drafter. [Per-run measurements](benchmarks/results/2026-11-23-n1x-quantization) ·
[Arm64 port fixtures](docs/arm64.md#speed-on-the-rtx-spark-n1x)

</details>

## How it gets its speed

Every change is lossless: greedy text matches the code before it token for token, batched requests match solo ones,
and sampling keeps the model's own distribution. Each item names the published idea it builds on.

- **The model drafts its own next tokens.** Flash-Next's multi-token-prediction (MTP) head proposes up to seven tokens,
  and one verification pass keeps exactly the ones plain decoding would have produced
  ([Leviathan et al.](https://arxiv.org/abs/2211.17192), [Chen et al.](https://arxiv.org/abs/2302.01318); MTP as in
  [Gloeckle et al.](https://arxiv.org/abs/2404.19737) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437)).
  - Every active chat drafts in one GPU pass: **5.42 ms** per window for four structured replies, against **21.53 ms**
    on the Arm64 port.
  - Drafts are drawn at the request's own sampling settings, so a sampled reply keeps more of them (**+4.5%** at
    temperature 0.7).
  - A scheduler sizes each window from the time spent verifying and the tokens kept (**+8.1%** at four chats).

  [Release and port measurements](benchmarks/results/2026-11-24-n1x-cooled-release#serving-behavior-under-load) ·
  [Scheduler experiment](benchmarks/results/2026-11-24-n1x-four-stream-scheduler#scheduler-alone) ·
  [Drawn drafts](benchmarks/results/2026-11-27-n1x-main-rerun#drawn-drafts-versus-the-heads-top-draft)
- **New prompts are read beside running chats.** As in the chunked prefills of
  [Sarathi-Serve](https://arxiv.org/abs/2403.02310), a cold prompt is read in chunks on its own thread while the other
  chats keep decoding. It started as Strata's opt-in `STRATA_PIPED_CONCURRENT=1`, contributed by this project's author
  ([Strata #2326](https://github.com/Niko1221/Strata/pull/2326): the longest stall went from 11.9 s to 0.8 s). Here it
  is on by default for prompts over 2,048 tokens.
  [Strata design notes](https://github.com/Niko1221/Strata/blob/c234774038d1c9249cb33637d27b895d47b39786/docs/BATCHING.md#reading-a-prompt-beside-pipelined-groups-experimental-opt-in) ·
  [Join test](benchmarks/results/2026-11-26-n1x-join-and-sparkdash)
- **Experts are placed across unified memory.** MoE offloading usually copies experts to the GPU on demand
  ([Eliseev and Mazur](https://arxiv.org/abs/2312.17238)). The N1X's GPU reads pinned RAM directly, so the planner
  budgets GPU memory, pinned RAM and Windows commit together and serves RAM-resident experts in place. At the 96 GB
  split, all 24,576 of the IQ3 quant's experts fit in the GPU's share. [Placement design](docs/n1x-gpu-first.md)
- **The n-gram table is read from the fastest place with room for it.** Each token adds rows from the model's hashed
  n-gram embedding table, the conditional memory of [Engram](https://arxiv.org/abs/2601.07372): 90-byte rows at
  scattered places in 10.7 GiB for Qwen4-35B-A3B and 26.8 GiB for Flash-Next. By default (`--ple-io direct`) they
  are read from the SSD in 4 KiB pieces. `--ple-io ram` locks the table in RAM, where the GPU reads the rows in place:
  **8%** faster conversation, **10%** prose and **11%** faster on a 32K-token read (Qwen4-35B-A3B at the 80 GB split,
  [#53](https://github.com/SuperDistance/basalt-rtx-spark/pull/53)). `--ple-io vram` copies the table into the GPU's
  share and decodes its rows there: the same text and speed as `ram`, with the table's 10.7 GiB out of RAM. `setup.cmd`
  picks `vram` when the GPU's share holds the table beside every expert with 24 GiB to spare, else `ram` when 16 GiB of
  RAM is left beside it, else the SSD; at the 96 GB split, Flash-Next's table fits neither and is read from the SSD.
  [Pull request](https://github.com/SuperDistance/basalt-rtx-spark/pull/66)
- **No pinned copy of experts that are already on the GPU.** Without a budget the engine page-locks a RAM copy of
  experts of up to 45% of RAM, the tier it serves experts from when the GPU cannot hold them all. At the 96 GB split
  every expert of both models is on the GPU, yet the copy took 8.8–9.2 GiB of Windows' 32. Where the GPU's share holds
  every expert with 16 GiB to spare, `setup.cmd` caps it at 1 GiB (`--resident-budget-gib 1`): the engine's working set
  falls from 14–16 to 6–8 GiB and Windows keeps 7–8 GiB more free, with the same text and decode within about 1%;
  prompt reads are 1–2% slower at 16K and under 1% at 64K. [Runs](benchmarks/results/2026-12-17-n1x-pinned-copy)
- **FP4 prompts run on BF16 activations.** The kernel widens 4-bit weights in registers for BF16 tensor-core products,
  the W4A16 approach of [Marlin](https://arxiv.org/abs/2408.11743): a 716-token prompt's first token in **0.66 s**
  instead of **1.37 s**. A smaller staging ring also keeps long FP4 prompts in one chunk, with no expert reads from
  file: first token **27% sooner** on a 23,633-token prompt.
  [Kernel and quality](docs/n1x-gpu-first.md#nvfp4-prompts-on-bf16-activations-w4a16) ·
  [Controlled experiment](benchmarks/results/2026-11-24-n1x-fp4-prefill-chunks)
- **Faster prompt kernels.** FP16 copies of 300 dense projections stay resident, with faster kernels for the
  [Gated DeltaNet](https://arxiv.org/abs/2412.06464) recurrence, the long-context indexer scores and int8 sparse
  attention. A ~110-token prompt reads in 158–176 ms instead of 194–215 ms. [Prompt path](docs/n1x-prompt-path.md)
- **Conversations resume from what the engine holds.** As in the prefix reuse of
  [SGLang's RadixAttention](https://arxiv.org/abs/2312.07104), a follow-up request continues the engine's live state
  instead of reading the conversation again: a resumed thinking turn restores in 8–13 ms. When a reply reaches its
  thinking budget, the closing pass reads 4 tokens instead of 183–358 (**+2.9%** single-chat decode, **+4.8%** at four
  chats). [Pull request](https://github.com/SuperDistance/basalt-rtx-spark/pull/27)

**Where decode stands.** A single-chat verification window moves about 85% of the bytes per second the N1X's memory
can deliver, so faster kernels can buy little more. The remaining gains are in keeping more drafted tokens per window
and in removing serving stalls like the one above.

<details>
<summary>Tested and not shipped</summary>

- **Block verification** ([Sun et al.](https://arxiv.org/abs/2403.10444)) accepts a run of drafts jointly instead of
  one token at a time. It is exact, but on BetterBench at temperature 0.7 it kept 3.20 tokens per window, the same as
  token-by-token verification: the MTP head's kept drafts already agree with the model.
- **The N1X NPU.** Running experts on it cut serving throughput by 24.5%. It shares the GPU's memory bandwidth, runs an
  expert 6–8× slower and computes only in FP16, so its output would not match.
- **CPU expert workers.** The GPU already reads RAM-resident experts in place, so CPU workers would have nothing left
  to compute (0.00 ms per window).

</details>

## Credits

- [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo and contributors (MIT): the engine this fork builds on,
  currently its v0.7.2 release, including its control-vector support.
- [basalt-arm-sm121](https://github.com/yanmindi/basalt-arm-sm121) (MIT): the Arm64 and compute capability 12.1 port
  this fork started from.
- The projects and models Basalt credits in [README.basalt.md](README.basalt.md) and
  [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES): Qwen's model, Unsloth's UD-IQ3_XXS quantization, and more.
- [Cudecnik](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection): the Flash-Next refusal vector
  file behind its uncensored model name, shipped unchanged (Qwen Community License).
- [alesha-pro](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF): the Qwen4-35B-A3B refusal vector file
  behind its uncensored model name, shipped unchanged (Apache 2.0).

## License

MIT, see [LICENSE](LICENSE).
