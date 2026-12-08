# Basalt RTX Spark

### A 120B-class model at 105 tokens/s on your RTX Spark laptop. Native Windows on Arm, no WSL.

Run **Qwen3.8-Flash-Next**, a ~120B-parameter mixture-of-experts model, entirely on an NVIDIA RTX Spark N1X laptop:
**105 tok/s** for one chat, **125 tok/s** across four, a **0.27 s** first token, at about **58 W** for CPU and GPU
together, and nothing leaves the machine.

**New: Qwen4-35B-A3B** (35B parameters, 3B active per token), the pick for RTX Spark machines with 48 to 64 GB. On
its `NVFP4` pack it decodes **117 tok/s** for one chat and **240 tok/s** across four, and reads a cold prompt at
**5,049 tok/s**, in about 22 GiB of GPU memory. [Qwen4-35B-A3B](#qwen4-35b-a3b)

**The goal:** the fastest Qwen3.8-Flash-Next on RTX Spark devices running Windows on Arm, while keeping decent decode
speed with four concurrent requests, and no request freezing while a cold prompt joins.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Windows on Arm64](https://img.shields.io/badge/Windows-Arm64-0078D4)
![RTX Spark N1X](https://img.shields.io/badge/NVIDIA-RTX%20Spark%20N1X-76B900)
![CUDA sm_121](https://img.shields.io/badge/CUDA-sm__121-426417)

**[⬇ Download for Windows Arm64](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest)** ·
[Quick start](#quick-start) · [Results](#results) · [Which quant?](#which-quant) · [Qwen4-35B-A3B](#qwen4-35b-a3b-for-32-and-64-gb-machines) · [How it gets its speed](#how-it-gets-its-speed)

<p>
  <a href="docs/showcase/realtime-chat"><img src="docs/showcase/realtime-chat/chat.webp" width="49%" alt="One chat streaming in real time on the laptop: 970 tokens in 9.29 s, 106 tok/s decode, first token 0.12 s."></a>
  <a href="docs/showcase/orbital-transfer"><img src="docs/showcase/orbital-transfer/preview.webp" width="49%" alt="The Long Way Up, an animated orbital transfer drawn by Flash-Next on RTX Spark."></a>
</p>

*Left: [one chat in real time](docs/showcase/realtime-chat), 106 tok/s. Right: an [animated orbital transfer](docs/showcase/orbital-transfer) Flash-Next wrote from one prompt in 123 s.*

![Single-chat decode: 105.44 output tok/s on IQ3 (the best of five decode runs; their median is 104.17), 94.26 on NVIDIA FP4-Local and 95.37 on NVFP4-DQ6_K. On the same laptop the Arm64 port (November 24, IQ3) reaches 84.05, TensorFold 60.82 and native vLLM 55.39 (both NVIDIA FP4-Local), and native llama.cpp 46.49 (UD-IQ3_XXS). The second column shows four-chat output: 125.3, 106.1 and 105.2 for this project against 85.2, 98.1, 105.6 and 68.6. The third shows cold prompt reads at the 2K target.](benchmarks/img/engines-overview.svg)

- **Faster than the other engines on this laptop, on the same quant.** One chat decodes 1.7× as fast as native vLLM
  and 1.55× as fast as TensorFold on NVIDIA FP4-Local (94.26 against 55.39 and 60.82 tok/s), and 2.3× as fast as
  llama.cpp on `UD-IQ3_XXS` (105.44 against 46.49). [Results](#results)
- **No frozen chats.** A 35K-token prompt joining three running chats starts answering in 17 s, and no chat pauses for
  more than 0.8 s. llama.cpp (on `UD-IQ4_XS`) paused the chats for 2.9 s and took 46 s. [Join test](benchmarks/results/2026-11-26-n1x-join-and-sparkdash)
- **A native Windows app.** No Linux, WSL or Docker: unzip, run `setup.cmd`, run `start.cmd`.
- **Made for unified memory.** It places the model across the GPU's share and system RAM by itself, at whatever memory
  split your laptop uses, and leaves a share of the RAM free for your other apps.
- **Faster, same output.** Every engine change is checked to give the same greedy text as before, one request at a
  time and batched.
- **Drop-in API.** OpenAI- and Anthropic-compatible endpoints, so chat apps and coding agents connect unchanged.
  Image input is on: send images the way those APIs do.

### Qwen4-35B-A3B

![Qwen4-35B-A3B on this project, by pack and machine size. Single-chat decode on the chat scenario: NVFP4 117.0 output tok/s (128 GB laptop) and 112.9 (32 GiB GPU budget, a 64 GB machine); UD-IQ3_XXS 120.9 (128 GB) and 94.8 (16 GiB GPU and 6 GiB of experts in RAM, a 32 GB machine). Native llama.cpp b13043 on the 128 GB laptop: 66.4 on UD-IQ3_XXS and 62.4 on UD-Q4_K_XL. Four-chat output: 239.7, 231.4, 187.2 and 130.4 against 142.0 and 102.8. Cold prompt reads at the 2K target: 5,049, 5,046, 2,791 and 2,709 against 1,757 and 1,838.](benchmarks/img/a3b-overview.svg)

- **1.8× llama.cpp's single-chat decode on the same quant.** On `UD-IQ3_XXS` one chat decodes at 120.9 against
  66.4 tok/s, four chats give 187.2 against 142.0, and a cold 2K prompt reads at 2,791 against 1,757 tok/s. The
  `NVFP4` pack adds the fastest four-chat output (239.7 tok/s) and prompt read (5,049 tok/s, 2.9× llama.cpp).
  Native vLLM for RTX Spark (0.2.1, on vLLM 0.32) does not load Qwen4-35B-A3B yet, so it has no column here.
- **Sized for 48 and 64 GB machines.** Capped at a 32 GiB GPU budget, as on a 64 GB machine, `NVFP4` keeps 96% of its
  single-chat and four-chat speed. A 32 GB machine runs `UD-IQ3_XXS` on 16 GiB of GPU memory and 6 GiB of RAM at
  94.8 tok/s for one chat. Flags for each size are in the [setup guide](docs/rtx-spark-setup.md#choose-a-model-and-memory-split).
- **Same output with drafting on.** With the whole model on the GPU, greedy text is identical with the DFlash 2
  drafter on and off. [All quants, budgets and how they were measured](#qwen4-35b-a3b-for-32-and-64-gb-machines)

## Quick start

You need an RTX Spark N1X laptop (128 GB measured; [smaller machines](docs/rtx-spark-setup.md#choose-a-model-and-memory-split)),
a current NVIDIA driver, the ARM64 Visual C++ runtime, Python 3.12+, and about 120 GB of free disk.

1. Download the Windows Arm64 ZIP from [Releases](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest) and
   extract it. The CUDA libraries are inside.
2. Run `setup.cmd`. It creates the Python environment and offers to download the default quant, `UD-IQ3_XXS` (about
   82 GiB).
3. Run `start.cmd`, then open `http://127.0.0.1:8080/` for the web UI, or point any OpenAI client at
   `http://127.0.0.1:8080/v1` (model `flash-next`, any API key).

The first start writes the model's n-gram table beside it (about 29 GB, once). Flash-Next gets four slots of up to
262,144 tokens each and an INT8 KV cache that grows on demand.
[Setup guide and building from source](docs/rtx-spark-setup.md) ·
[Engine changes](docs/rtx-spark-setup.md#what-changed-from-basalt) · [Quality measurements](docs/precision/)

## Results

One 128 GB RTX Spark N1X with a 96 GB GPU allocation and physical cooling. Every row ran the same 392-request
[BetterBench](benchmarks) preset.

| | Engine | Quant | Decode, 1 chat | Decode, 4 chats | First token | Prompt read, 2K / 64K |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **This project** | **Basalt RTX Spark** · source build | `UD-IQ3_XXS` | **105.44** | **125.3** | 267 ms | 1,928 / 2,404 |
| **This project** | **Basalt RTX Spark** · release ZIP | `UD-IQ3_XXS` | 103.53 | 121.5 | 311 ms | 1,828 / 2,433 |
| **This project** | **Basalt RTX Spark** · source build | `NVIDIA FP4-Local` | 94.26 | 106.1 | 353 ms | 1,715 / 2,561 |
| **This project** | **Basalt RTX Spark** · source build | `NVFP4-DQ6_K` | 95.37 | 105.2 | 358 ms | 1,706 / **2,660** |
| Reference · Nov 24 | Basalt + Arm64 port | `UD-IQ3_XXS` | 84.05 | 85.2 | 619 ms | 967 / 1,999 |
| Reference | TensorFold 1.3.7 | `NVIDIA FP4-Local` | 60.82 | 98.1 | **224 ms** | **1,946** / 1,933 |
| Reference | Native vLLM for RTX Spark 0.2.0 | `NVIDIA FP4-Local` | 55.39 | 105.6 | 244 ms | 1,779 / 2,264 |
| Reference | Native llama.cpp b12359 | `UD-IQ3_XXS` | 46.49 | 68.6 | 442 ms | 844 / 767 |

Decode and prompt reads are in tokens per second, and first token is for a short prompt.

- **Decode** is BetterBench's weighted result over eight scenarios. For the IQ3 source build it is the best of five
  decode runs (median 104.17, range 100.34–105.44); its other columns come from the one full run.
- **Same laptop, same settings.** Each reference engine ran on this laptop with the quant of a Basalt row, at the same
  power settings, through the same cooled, P0-checked pieces. The source builds ran on November 27, and the release
  ZIP (v0.4.1-rtx-spark.3), TensorFold, vLLM and llama.cpp on November 28. The Arm64 port row is from November 24,
  when it drew 49 W and Basalt 46–48 W; Basalt still led it by 10%.
- **Prompt reads** are cold, at the 2K and 64K targets (about 1,550 and 47,100 actual tokens).

[November 27 runs](benchmarks/results/2026-11-27-n1x-main-rerun) ·
[November 25 runs](benchmarks/results/2026-11-25-n1x-rerun) ·
[Release ZIP run](benchmarks/results/2026-11-28-n1x-release-3) ·
[Reference engines](benchmarks/results/2026-11-28-n1x-reference-engines) ·
[November 24 runs](benchmarks/results/2026-11-24-n1x-cooled-release)

<details>
<summary>Charts by scenario, number of chats and prompt depth; power, settings and the Apple M5 Max</summary>

![Median cold input tokens per second at five target prompt depths. This project has three columns, IQ3, NVIDIA FP4-Local and NVFP4-DQ6_K, from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-prefill.svg)

![Median output tokens per second in eight decode scenarios. This project has three columns, IQ3 (the best of five decode runs), NVIDIA FP4-Local and NVFP4-DQ6_K, from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-decode.svg)

![Aggregate output tokens per second at one through four chats. This project has three columns, IQ3, NVIDIA FP4-Local and NVFP4-DQ6_K, from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](benchmarks/img/engines-concurrency.svg)

- **Settings.** Basalt used four 262,144-token slots, INT8 KV and MTP 8. Native vLLM ran with FP8 target KV and MTP 7.
  TensorFold ran its defaults (MTP plus copy drafts) with four streams at a 196,608-token window, the most its memory
  budget allows for four. llama.cpp used four slots over a 262,144-token context, flash attention and MTP 3. The
  source build is `main`.
- **Power.** Busy decode averaged 53.9 W GPU in the best IQ3 decode run, 51.8 W in the full IQ3 run, 52.1 W on
  FP4-Local, 53.3 W on NVFP4-DQ6_K and 53.9 W for the ZIP; TensorFold drew 46.3 W, vLLM 44.3 W and llama.cpp 47.1 W. These runs logged the GPU only. The
  headline's 58 W CPU+GPU adds the CPU cores' 3.8 W from the November 24 IQ3 decode, which logged both. Each piece of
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

**Have an RTX Spark laptop or desktop?** Run the [benchmark](benchmarks) and send your numbers.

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

## Qwen4-35B-A3B for 32 and 64 GB machines

Qwen4-35B-A3B (35B parameters, 3B active per token) runs on this project from v0.7.1-rtx-spark.1, with the DFlash 2
block drafter. Its weights are about a third of Flash-Next's, so it fits machines with less memory.

These runs are on the 128 GB laptop at a 64 GiB GPU / 64 GiB host split, December 6–8. The 32 and 16 GiB budgets cap
the GPU with `--vram-reserve-mib` to stand in for smaller machines. The 32 GB rows also hold at most 6 GiB of experts
in RAM (`--resident-budget-gib 6`) and read the rest from the model file.

| Quant (pack) | GPU budget | Decode, chat / code / prose (tok/s) | 4 chats (tok/s) | First token | Prompt read, 2K (tok/s) | GPU memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `NVFP4` (published pack) | full | **117.0** / 137.2 / **109.9** | **239.7** | **169 ms** | **5,049** | 22.0 GiB |
| `NVFP4` (published pack) | 32 GiB | 112.9 / 133.1 / 103.3 | 231.4 | 169 ms | 5,046 | 22.2 GiB |
| `NVFP4` (published pack) | 16 GiB | 94.7 / 127.3 / 95.7 | 157.7 | 181 ms | 4,846 | 11.0 GiB |
| `UD-IQ3_XXS` (Unsloth GGUF) | full | 120.9 / **156.9** / 96.4 | 187.2 | 251 ms | 2,791 | 21.0 GiB |
| `UD-IQ3_XXS` (Unsloth GGUF) | 32 GiB | 117.7 / 154.8 / – | 189.6 | 251 ms | 2,816 | 18.3 GiB |
| `UD-IQ3_XXS` (Unsloth GGUF) | 16 GiB | 103.3 / 137.8 / 90.7 | 128.9 | 269 ms | 2,692 | 13.6 GiB |
| `UD-Q4_K_XL` (Unsloth GGUF) | full | 112.4 / 141.9 / 87.1 | 168.7 | 298 ms | 2,289 | 27.8 GiB |
| `UD-Q4_K_XL` (Unsloth GGUF) | 32 GiB | 111.1 / 150.7 / – | 172.9 | 300 ms | 2,482 | 25.2 GiB |
| `UD-Q4_K_XL` (Unsloth GGUF) | 16 GiB | 84.5 / 101.2 / 78.4 | 104.7 | 324 ms | 2,423 | 10.6 GiB |
| 32 GB machine · `UD-IQ3_XXS` | 16 GiB, 6 GiB RAM | **94.8 / 134.4 / 90.1** | **130.4** | **264 ms** | 2,709 | 13.8 GiB |
| 32 GB machine · `NVFP4` | 16 GiB, 6 GiB RAM | 65.6 / 79.1 / 65.6 | 106.5 | 496 ms | **3,027** | 10.7 GiB |
| 32 GB machine · `UD-Q4_K_XL` | 16 GiB, 6 GiB RAM | 62.2 / 94.0 / 56.8 | 88.8 | 774 ms | 1,683 | 9.7 GiB |
| Reference: llama.cpp b13043 · `UD-IQ3_XXS` | full | 66.4 / 66.4 / 68.4 | 142.0 | 246 ms | 1,757 | 23.6 GiB |
| Reference: llama.cpp b13043 · `UD-Q4_K_XL` | full | 62.4 / 64.3 / 64.8 | 102.8 | 253 ms | 1,838 | 30.4 GiB |

- **Which quant.** With 32 GiB or more for the GPU, the published `NVFP4` pack serves four chats fastest and reads
  prompts 1.8–2.2× as fast as the GGUF quants; `UD-IQ3_XXS` decodes one chat fastest on chat and code. On a 32 GB machine
  pick `UD-IQ3_XXS`: its smaller experts keep more of the model in the 16 GiB GPU budget and 6 GiB of RAM, so it
  decodes 1.4–1.7× as fast as `NVFP4` there.
- **Against llama.cpp**, on the same laptop and quant: 1.8–2.4× the single-chat decode on chat and code and
  1.3–1.4× on prose (`UD-IQ3_XXS` and `UD-Q4_K_XL`), and 1.3–1.6× four-chat output, with less GPU memory.
- **Same output with drafting on.** At the full and 32 GiB budgets the greedy text is identical with DFlash 2 on and
  off and from run to run. At 16 GiB some experts are computed by the CPU and their placement moves between runs, so
  the text can differ between runs; upstream documents this ([greedy identity](docs/precision/quality.md#greedy-identity)).
- **How measured.** BetterBench pieces (decode by prompt type, four chats, a 2K cold prompt), each started on a cool
  GPU, INT8 KV, DFlash 2 drafting, one card. Decode is the median output rate of each scenario. The 32 GB rows ran
  on this 128 GB laptop with the caps above, not on a 32 GB machine; Windows counted 14.4 GiB (IQ3) and 24.3 GiB
  (NVFP4) of engine working set, including model-file pages it can drop. GPU memory is the whole device after load.
  Packs: [NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ·
  [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), converted with `convert.py` ·
  [model guide](docs/models/qwen4-35b-a3b.md)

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
  currently its v0.7.1 release.
- [basalt-arm-sm121](https://github.com/yanmindi/basalt-arm-sm121) (MIT): the Arm64 and compute capability 12.1 port it
  builds on.
- The projects and models Basalt credits in [README.basalt.md](README.basalt.md) and
  [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES): Qwen's model, Unsloth's UD-IQ3_XXS quantization, and more.
- NVIDIA's `Qwen3.8-Flash-Next-FP4-Local` checkpoint (NVIDIA Open Model Agreement), converted here to `.basalt`.

## License

MIT, see [LICENSE](LICENSE).
