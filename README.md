# Basalt RTX Spark

Run Qwen3.8-Flash-Next or Qwen4-35B-A3B locally on an NVIDIA RTX Spark N1X laptop.
This Windows Arm64 build targets `sm_121` and includes a chat UI, OpenAI and Anthropic APIs, vision,
structured output and up to four simultaneous chats in the default setup. It builds on
[Basalt v0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0).

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Windows on Arm64](https://img.shields.io/badge/Windows-Arm64-0078D4)
![RTX Spark N1X](https://img.shields.io/badge/NVIDIA-RTX%20Spark%20N1X-76B900)
![CUDA sm_121](https://img.shields.io/badge/CUDA-sm__121-426417)

**[Download 0.12.0 for Windows Arm64](https://github.com/SuperDistance/basalt-rtx-spark/releases/tag/v0.12.0-rtx-spark.1)** ·
[Quick start](#quick-start) · [Results](#results) · [Qwen4-35B-A3B](#qwen4-35b-a3b) ·
[Which quant?](#which-quant) · [Setup and upgrades](docs/rtx-spark-setup.md) ·
[Discussions](https://github.com/SuperDistance/basalt-rtx-spark/discussions)

<p>
  <a href="docs/showcase/realtime-chat"><img src="docs/showcase/realtime-chat/chat.webp" width="49%" alt="One chat streaming in real time on the laptop: 970 tokens in 9.29 s, 106 tok/s decode, first token 0.12 s."></a>
  <a href="docs/showcase/orbital-transfer"><img src="docs/showcase/orbital-transfer/preview.webp" width="49%" alt="The Long Way Up, an animated orbital transfer drawn by Flash-Next on RTX Spark."></a>
</p>

*Earlier Flash Next demos show [a streaming chat](docs/showcase/realtime-chat) on the left and
[an orbital transfer written from one prompt](docs/showcase/orbital-transfer) on the right.*

## Quick start

You need an RTX Spark laptop with at least 32 GB of memory, a current NVIDIA driver, the Arm64 VC++ runtime
and Python 3.12–3.14. Allow **121 GB free for Flash Next** or **51 GB for Qwen4-35B-A3B** for a fresh install
with the optional direct-read side file.

1. Extract the [release ZIP](https://github.com/SuperDistance/basalt-rtx-spark/releases/tag/v0.12.0-rtx-spark.1) into its own folder.
   The CUDA libraries are included. For an upgrade, keep the old folder intact and run setup in the new one.
2. Run `setup.cmd`. It checks the memory split, sets up Python, suggests a free port and offers to download the model.
   Start with Flash Next `UD-IQ3_XXS` on a 128 GB machine or A3B `NVFP4` on a 32–64 GB machine.
   [Choosing a memory split](docs/rtx-spark-setup.md#choose-a-model-and-memory-split)
3. Run `start.cmd`. Use the address and model name it prints. For port 8080 the UI is at
   `http://127.0.0.1:8080/`, the OpenAI base URL is `http://127.0.0.1:8080/v1` and the Anthropic
   base URL is `http://127.0.0.1:8080`. Run `start.cmd --setup` to change the configuration.

The first launch can write a separate n-gram table next to the pack. On a direct read this file uses about
29 GB for Flash Next or 11.5 GB for A3B. Setup offers to share an earlier installation's model files through
hard links on the same volume. Check [the upgrade options](docs/rtx-spark-setup.md#upgrade-an-existing-installation) before moving packs.

### Model names and adapters

Use `flash-next` or `qwen4-35b-a3b` for the base model. The optional names `flash-next-uncensored` and
`qwen4-35b-a3b-uncensored` apply a projection that reduces refusals. Both names use one loaded model.
List them at `/v1/models`. On the 32 GB profile, setup leaves vision off to save memory.

Version 0.12 uses [named adapters](docs/configuration/adapters.md). The upgrade tool converts older
two-name configurations and carries `parallel` over to `max-running`. It saves changed configurations
as `basalt_config.json.previous` before writing the new settings.
[Configuration](docs/rtx-spark-setup.md#model-names-in-basalt-012) ·
[Connecting clients](docs/rtx-spark-setup.md#use-it-from-your-tools) · [Building from source](docs/arm64.md)

## Results

All rows below come from the same 128 GB N1X laptop. For this release, BetterBench 0.6.1 ran with **80 GiB for
the GPU, 48 GiB for Windows**, AC power, Performance mode and active cooling. Each Basalt row averages two
complete runs. The reference rows are earlier measurements with different memory splits, packs and settings.
Use them to compare those configurations. The [paired runs](benchmarks/results/2026-12-31-n1x-v012) hold the split and pack fixed.

### Changes from the 0.8.0 Spark.2 ZIP

| Model | Weighted single stream | Four streams | Median first token for short requests |
| --- | ---: | ---: | ---: |
| Flash Next | 99.22 → 97.41 tok/s | 128.28 → 122.74 tok/s | 383 → 385 ms |
| Qwen4-35B-A3B | 151.59 → 184.43 tok/s | 274.38 → 280.10 tok/s | 151 → 216 ms |

A3B gained 21.7% on the weighted single-stream test. Its first token took about 65 ms longer.
Flash Next lost 1.8% on one stream and 4.3% on four. With four clients, the median first-token wait
rose from 244 to 293 ms on A3B and from 523 to 526 ms on Flash Next. The Flash Next 95th percentile
rose from 1.10 to 1.36 s, with only 48 requests per run. Mean GPU draw during busy samples with four
clients fell from 52.0 to 50.1 W for A3B and from 52.5 to 52.0 W for Flash Next.

![One to four clients on both releases](benchmarks/img/paired-v012-clients.svg)

### Cold prompts

BetterBench sets an input target before tokenization. The measured length below is the average of the two
0.12 run medians, rounded to the nearest token. Each arrow compares 0.8 with 0.12.

| Model | Target | Measured tokens | Input tok/s | Time to first token |
| --- | ---: | ---: | ---: | ---: |
| Flash Next | 8K | 5,954 | 2,392 → 2,425 | 2.504 → 2.461 s |
| Flash Next | 16K | 11,830 | 2,515 → 2,539 | 4.721 → 4.653 s |
| Qwen4-35B-A3B | 8K | 5,930 | 7,156 → 7,221 | 0.835 → 0.822 s |
| Qwen4-35B-A3B | 16K | 11,818 | 7,250 → 7,785 | 1.629 → 1.524 s |

At the shortest target (2K), [A3B input throughput](benchmarks/results/2026-12-31-n1x-v012/a3b-bb.md) fell 19.5%.
One run spent only three of its four busy samples in the GPU's P0 performance state.

Four long replies behave differently from the mixed requests above. After a two-minute cooldown
with the setup defaults, four simultaneous 768-token replies went from 229.11 to 225.05 tok/s on
Flash Next and from 522.63 to 661.54 tok/s on A3B. [All six comparisons](benchmarks/results/2026-12-31-n1x-v012/cooled.md)

[Fixed prompts](benchmarks/results/2026-12-31-n1x-v012/solo.md) · [Native timings](benchmarks/results/2026-12-31-n1x-v012/native.md) · [Output quality](benchmarks/results/2026-12-31-n1x-v012/quality.md)

### Qwen3.8-Flash-Next

![Weighted single-chat decode, four concurrent chats and cold input rate at the 64K target](benchmarks/img/engines-v012-overview-64k.svg)

| Engine | Pack · GPU GiB | Single tok/s | Four tok/s | TTFT ms | 64K input tok/s | GPU W range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Basalt RTX Spark 0.12** | UD-IQ3_XXS · 80 | 97.41 | 122.74 | 385 | 2,658 | 49.7–60.5 |
| llama.cpp b12359 | UD-IQ3_XXS · 96 | 46.49 | 68.64 | 442 | 767 | 39.2–60.0 |
| TensorFold 1.3.7 | FP4-Local · 96 | 60.82 | 98.13 | 224 | 1,933 | 44.6–65.9 |
| vLLM Spark 0.2.0 | FP4-Local · 96 | 55.39 | 105.62 | 244 | 2,264 | 43.5–54.2 |

Single-chat speed uses the [preset weights](benchmarks/results/2026-12-31-n1x-v012/method.md#measurements) for six of the eight scenarios.
Chat and math are reported separately. Four-chat speed is aggregate output under
a mixed workload. The last depth is a target. The median Basalt prompt there contained 47,135 tokens.
TTFT is the median time to first token for single requests. The GPU range spans the mean busy draw across the measured workloads.
The driver exposed no power limit on this laptop.

[Breakdown by workload, depth and concurrency](benchmarks#engine-comparison) ·
[Flash Next timings](benchmarks/results/2026-12-31-n1x-v012/fn-bb.md) ·
[Reference runs](benchmarks/results/2026-11-28-n1x-reference-engines) · [Power method](benchmarks/results/2026-12-31-n1x-v012/method.md)

<details>
<summary>Flash Next by task, concurrent clients and input length</summary>

![Output rate by task](benchmarks/img/engines-v012-decode.svg)

![Mixed requests from one to four clients](benchmarks/img/engines-v012-concurrency.svg)

![Cold input rate at five target lengths](benchmarks/img/engines-v012-prefill.svg)

</details>

### Qwen4-35B-A3B

![Single-chat scenario, four concurrent chats and cold input rate at the 16K target](benchmarks/img/a3b-v012-overview-16k.svg)

| Engine | Pack · GPU GiB | Chat tok/s | Chat W | 16K input tok/s | Four tok/s | Four TTFT ms | Four W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Basalt RTX Spark 0.12** | Basalt NVFP4 · 80 | 156.7 | 47.7 | 7,785 | 280.1 | 293 | 50.1 |
| TensorFold c05d9ff3 + A3B | RadixArk NVFP4 · 64 | 67.8 | 39.9 | 3,670 | 162.9 | 155 | 45.3 |
| llama.cpp b13043 | UD-IQ3_XXS · 64 | 66.4 | 52.6 | 1,970 | 142.0 | 464 | 52.8 |
| llama.cpp b13043 | UD-Q4_K_XL · 64 | 62.4 | 50.5 | 2,038 | 102.8 | 481 | 44.8 |

Here the single-chat column uses only the chat scenario. The last three columns measure four concurrent requests.
TensorFold used the listed revision with the additional A3B commits. The December 6–8 comparisons are available
as [summaries](benchmarks/results/2026-12-31-n1x-v012/reference-a3b.json). [A3B timings](benchmarks/results/2026-12-31-n1x-v012/a3b-bb.md) · [Model guide](docs/models/qwen4-35b-a3b.md)

### What happens when another request arrives?

With Flash Next and MTP enabled, a fourth chat submitted 16,672 cold tokens while three others
were generating. From 0.8 to 0.12 the average longest pause in those three chats fell from
**3.54 to 1.83 s**. The new chat waited longer for its first token, from **10.52 to 11.08 s**.

In the reverse test a short chat arrived during an 83,260-token read. With `--prefill 4096`, its
average wait fell from **33.07 to 1.94 s**. The short chat finished first and the long one resumed
from the saved prefix. With automatic chunk sizing, the short chat waited **6.45 s** on 0.12.
[Per-run timings and power](benchmarks/results/2026-12-31-n1x-v012/arrivals.md)

[Serving tests and output checks](benchmarks/results/2026-12-31-n1x-v012/serving.md) · [Run the same workloads](benchmarks/feature-coverage.md)

## Which quant?

- For Flash Next, `UD-IQ3_XXS` is the setup default. On this build, it matched the BF16 reference's first
  choice at 88.64% of 25,500 scored positions. The [full quality checks](benchmarks/results/2026-12-31-n1x-v012/quality.md) include uncertainty,
  perplexity, model file hashes and earlier-release comparisons.
- For closer agreement with BF16, see the publisher's [NVFP4-DQ6_K measurements](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/fc721830e519ab52012d372e89b90d9a7df30ff2/README.md#quality)
  and the [earlier N1X comparison](benchmarks/results/2026-11-23-n1x-quantization).
- Setup downloads Basalt's `NVFP4` pack for A3B. It matched the BF16 reference's first
  choice at 93.66% of 205,459 assistant positions. On a 32 GB machine, the [setup guide](docs/rtx-spark-setup.md#choose-a-model-and-memory-split)
  also covers a smaller `UD-IQ3_XXS` conversion.

## How it gets its speed

- **Drafting.** Flash Next predicts several tokens with MTP. A3B uses DFlash2. The verifier checks proposals
  together. The number of accepted tokens depends on the prompt, so code and prose can have very different rates.
- **Placement.** The engine considers free GPU memory and the Windows commit limit when placing experts,
  the n-gram table and the KV cache. A smaller pinned copy leaves more room for applications if the experts fit
  on the GPU. The [placement tests](benchmarks/results/2026-12-31-n1x-v012/serving.md) include both setup defaults and fixed expert budgets.
- **Cold prompts.** When even the smallest BF16 projection slice would exceed the integrated GPU's cache
  budget, the engine processes the allocated chunk in one pass. A long text request can also yield to a short one
  at eligible chunk boundaries. The scheduler keeps the existing boundaries for restored prefixes and images.
- **Reusing memory.** The server retains prompt state between turns. To let another application use GPU
  memory, put the server to sleep and wake it later. [API and measured behavior](benchmarks/results/2026-12-31-n1x-v012/serving.md)

To share a result, stop the server and run `bench.cmd` in the release folder. Review the prepared post before
submitting it to [Discussions](https://github.com/SuperDistance/basalt-rtx-spark/discussions/categories/benchmarks).
[Community preset](docs/community.md) · [Full serving comparison](benchmarks#running-it)

## Credits

- [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo and contributors (MIT): the engine this fork builds on,
  currently its v0.12.0 release, including named adapters.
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
