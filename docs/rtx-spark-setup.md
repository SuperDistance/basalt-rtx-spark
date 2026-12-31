# Set up Basalt on an RTX Spark N1X laptop

The Windows release runs natively on Arm64 and targets the N1X integrated GPU at CUDA compute capability 12.1 (`sm_121`).

## Install

With a source checkout, serving Flash-Next on one RTX Spark N1X automatically configures four full-context slots, 262,144 tokens per slot and INT8 KV. A long cold prompt can join an active decode. Use `--max-running 1` for single-request serving or pass your own slot settings.

**Windows Arm64 release.** With an up-to-date NVIDIA driver, the ARM64 Visual C++ runtime and Python 3.12 to 3.14 installed, download the Windows Arm64 ZIP and extract it. Run `setup.cmd` to create the Python environment; it reads the machine's memory and GPU share, recommends a model, quant and port from the table below, writes `basalt_config.json` and offers the download. Then run `start.cmd` to serve it, or `start.cmd --setup` to choose again. The ZIP includes the CUDA runtime libraries. [Latest release](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest)

**From source.** You need the hardware and software in [Hardware](#hardware). Then, from a Developer PowerShell for
Visual Studio:

**1. Get the CUDA toolkit and the source**

```powershell
git clone https://github.com/SuperDistance/basalt-rtx-spark
cd basalt-rtx-spark
python tools\port\fetch_cuda.py windows-arm64 C:\cuda-13.5
```

`fetch_cuda.py` assembles CUDA 13.5 from NVIDIA's redistributable archives (checked against NVIDIA's SHA-256), with no
installer and no driver change.

**2. Build**

```powershell
tools\port\build-win-arm64.cmd build C:\cuda-13.5
uv sync                                  # .venv with the packages uv.lock pins; the build makes it too when uv is on PATH
```

**3. Download the model** (about 82 GiB)

```powershell
pip install -U huggingface_hub
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ3_XXS.basalt --local-dir models
```

**Run it.** Save this as `config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-UD-IQ3_XXS.basalt", "alias": "flash-next", "kv": "int8", "max-running": 4,
               "max-context": 262144, "gpu": "0" }],
  "engine": { "spec": 8 },
  "server": { "port": 8080 }
}
```

```powershell
$env:PATH = "C:\cuda-13.5\bin\arm64;C:\cuda-13.5\bin;$env:PATH"
bin\basalt.exe serve --config config.json
```

In setup, `auto` lets the engine choose between RAM and SSD reads at load time. Choose `direct` to
write `"ple-io": "direct"` and request SSD reads even when the table would fit in RAM.

With direct reads and enough disk space, the first start writes the n-gram table beside the pack (about 29 GB for Flash-Next). The server is ready when it
prints `weights loaded`; open `http://127.0.0.1:8080/` for its web UI and live stats. Build details and tests:
[Arm64 build guide](arm64.md#building).

Qwen4-35B-A3B can keep its n-gram table on the GPU instead of in RAM: `"ple-io": "vram"` in the config. The release's
`setup.cmd` sets it when the GPU's share holds the table beside every expert with 24 GiB to spare (a 64 GiB or larger
share), and `ram` otherwise when RAM has room. On this laptop (80 GiB GPU share) `vram` left 10.7 GiB more RAM free,
with the same replies and speed as `ram`. The table goes to the GPU only when every expert still fits there; otherwise
it is held in RAM as before, with a warning.

To upgrade a release, run `update.cmd` in the install: it lists the latest release and pre-release, downloads the
one you pick, checks its SHA-256, unpacks it beside the current folder and runs its `setup.cmd`. A ZIP extracted by
hand works the same way through its `setup.cmd`, which finds the earlier install (beside the new folder, in
Downloads, Desktop or Documents) and offers to move its packs, n-gram tables and settings in without copying them and
then delete or keep the old folder, to share the packs through hard links and leave the old install working, or to
leave it alone. Extract versions side by side. Setup skips nested installs. After a move, check any scheduled
task or launcher that still points to the old folder. The packs may already have moved.

## Model names in Basalt 0.12

Setup writes one model entry plus an optional named adapter. For instance,
`flash-next-uncensored` has `base` set to `flash-next`. The request selects the adapter by model name.
The engine loads one copy of the weights. See [adapters](configuration/adapters.md) for the format and
the rules for retaining a conversation when the model name changes.

The upgrade tool converts earlier two-name configurations to named adapters. It carries the slot count
from `parallel` to `max-running` in each model and in the shared `engine` settings. An explicit
`max-running` in the same section takes precedence. If it changes the settings, it keeps a copy of the
original file as `basalt_config.json.previous`. Check hand-edited configurations with
`bin\basalt.exe config check basalt_config.json` before starting the server.

## Use it from your tools

| Client speaks | Point it at |
| --- | --- |
| OpenAI API (`/v1/chat/completions`, `/v1/responses`) | base URL `http://127.0.0.1:8080/v1`, model `flash-next`, any API key |
| Anthropic API (`/v1/messages`) | base URL `http://127.0.0.1:8080`, model `flash-next` |

That covers most chat front ends, IDE assistants and coding agents that let you set a base URL. Thinking, tool calls
and structured output (JSON schema) work as in Basalt. Image input is on: the release config sets `"vision": "dynamic"`,
which encodes images inside the engine and borrows expert-cache slots only while it reads one (about 0.9 GiB of RAM for
the encoder; [running](running.md)). Set it to `"off"` to give that RAM back.

## Hardware

| | Tested | Notes |
| --- | --- | --- |
| Machine | HP OmniBook X with RTX Spark N1X, 128 GB | other N1X laptops should work; results welcome in [benchmarks](../benchmarks) |
| GPU memory split | 96 GB | automatic expert placement adapts to the available GPU memory |
| OS | Windows 11 on Arm64 (build 28000) | native Arm64 build and release |
| Driver | NVIDIA 621.24 | |
| Disk | ~120 GB free | the pack (88 GB) plus its n-gram table copy (29 GB) |
| Build tools | Visual Studio 2026 (or Build Tools) with ARM64 C++, Python 3.12 to 3.14 | CMake and Ninja come with Visual Studio |

GPU clocks and power vary during sustained workloads. The [benchmark comparison](../README.md#results) gives the observed draw for each run. [GPU power measurements](n1x-gpu-power.md)

## What changed from Basalt

- **Memory:** expert placement budgets the GPU, pinned RAM and Windows commit together (counting the page file's room
  to grow), so every routed expert of the IQ3 pack gets a GPU home at the 96 GB split; RAM-pinned experts are read in
  place in prompts and in decode.
- **Decode:** batch slots draft in one pass and draw their MTP drafts from the draft head at every concurrency; a
  slot's GDN state rows are committed by its next window; the CPU pool sleeps when idle.
- **Prompts:** the n-gram table read from its own unbuffered copy; FP16 copies of the dense projections in VRAM;
  faster long-context indexer scores, int8 sparse attention and GDN recurrence kernels; cold prompts read beside
  decoding requests; the prompt's memory loan sized to what it uses.
- **Requests:** commands answered within a millisecond; conversation checkpoints copied in 4 ms instead of 30, so a
  resumed thinking turn restores in 8-13 ms; batch admission moves checkpoints instead of copying them.

The measurements behind each: [performance notes](n1x-performance.md), [GPU-first placement](n1x-gpu-first.md),
[prompt path](n1x-prompt-path.md).

## Choose a model and memory split

These are starting points for text inference on Windows Arm64. Choose the nearest available split on your device. The Windows column is the nominal amount left for the OS and apps. Microsoft offers N1X laptops in all five sizes below. The ASUS ProArt GR1X mini PC comes in 64 and 128 GB configurations. [Surface specifications](https://www.microsoft.com/en-us/surface/devices/surface-laptop-ultra) · [ASUS GR1X configurations](https://press.asus.com/news/press-releases/asus-announces-availability-proart-gr1x-rtx-spark-mini-pc)

| Total memory | GPU / Windows | Model and engine | When to use it |
| --- | --- | --- | --- |
| 24 GB | 8 / 16 GB | Qwen3.5-4B `Q4_K_M` · llama.cpp | Everyday chat alongside Windows apps. The text weights are 2.74 GB. [4B pack](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) |
| 32 GB | 16 / 16 GB | Qwen4-35B-A3B `UD-IQ3_XXS` · Basalt | Add `--resident-budget-gib 6`: at most 6 GiB of experts stay in RAM and the rest are read from the model file. Measured with those caps on the 128 GB laptop: 90–241 tok/s for one chat (prose to structured output), 156 tok/s across four code streams. For lighter use alongside Windows apps, Qwen3.5-9B `Q4_K_M` on llama.cpp at 12/20. [A3B results](../README.md#qwen4-35b-a3b) · [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| 48 GB | 24 / 24 GB | Qwen4-35B-A3B `NVFP4` · Basalt | Basalt's `NVFP4` pack (made from Qwen's BF16 weights) takes about 22 GiB of GPU memory, so it fits the 24 GiB share with the whole model on the GPU. Qwen3.8-27B `QUASAR-NVFP4` is the dense alternative: start with one slot, 8K context and INT8 KV. [A3B results](../README.md#qwen4-35b-a3b) · [pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) |
| 64 GB | 32 / 32 GB | Qwen4-35B-A3B `NVFP4` · Basalt | Basalt's `NVFP4` pack fits the 32 GiB budget (19 GiB of weights on the GPU): 95–292 tok/s for one chat (prose to structured output), 344 tok/s across four code streams, and a 32K prompt read at 7,381 tok/s. Qwen3.8-27B `QUASAR-NVFP4` is the dense alternative. [A3B results](../README.md#qwen4-35b-a3b) · [pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) |
| 128 GB | 80 / 48 GB daily · 96 / 32 GB for dedicated inference | Qwen3.8-Flash-Next · Basalt | Use `UD-IQ3_XXS` for speed or `NVFP4-DQ6_K` for closer agreement with BF16. [Speed, memory and quality comparison](../benchmarks/results/2026-11-23-n1x-quantization/#how-the-nvfp4-dq6_k-pack-compares) |

The project measured Flash-Next on a **128 GB laptop**. Its earlier 64 GiB GPU run still left roughly 64 GiB for Windows. The 32 and 64 GB Qwen4-35B-A3B rows were measured on that laptop with the GPU budget and the RAM experts capped to match; the 24 and 48 GB rows are sizing estimates for whole machines. NVIDIA also places 27B on 48 and 64 GB RTX Spark systems in its Windows llama.cpp recipes. [NVIDIA recipe catalog](https://github.com/NVIDIA/local-ai-inference-recipes/blob/main/recommended_catalog.json)

### Choosing a memory split on the 128 GiB laptop

For mixed Windows and inference use, try **80 GiB GPU / 48 GiB host** if your laptop offers it. With 96 GiB assigned to the GPU, device-wide usage peaked at **68.0 GiB for IQ3**. FP4-Local peaked at **79.3 GiB** on the release and **78.2 GiB** on the newer build. An 80 GiB split leaves about 12 GiB above the IQ3 peak and only 0.7–1.8 GiB above those FP4 peaks. Throughput at 80 GiB and four near-full contexts at that split still need measurement. Choose 96/32 for FP4 benchmark runs or 64/64 when Windows needs more than 48 GiB. [IQ3 telemetry](../benchmarks/results/2026-11-24-n1x-cooled-release/release/gpu.csv) · [FP4 release](../benchmarks/results/2026-11-24-n1x-fp4-local/gpu.csv) · [FP4 source build](../benchmarks/results/2026-11-24-n1x-fp4-resident-ring/gpu.csv)

On the same earlier IQ3 build, 64 vs 96 GiB for the GPU delivered **74.0 vs 91.9 tok/s** single-stream decode and **697 vs 1,218 input tok/s** at the 2K cold-prefill target. Power varied between the runs. Windows manages dedicated and shared memory as separate budgets even though the CPU and GPU share physical memory. [Split measurements](n1x-vs-vllm.md) · [NVIDIA UMA guide](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)

DQ6_K reached **75.03 GiB** peak GPU use in its 96 GiB run. Typical use was close to FP4-Local at **72.62 vs 72.77 GiB** median, and both packs held all 24,576 routed experts on the GPU. These peaks include the whole device and vary with prompt scratch and available memory. [DQ6_K comparison](../benchmarks/results/2026-11-24-n1x-nvfp4-dq6-k)

## Documentation

[Contributing to Basalt RTX Spark](../CONTRIBUTING.md) · [Optional Linux container](docker.md)

- **This fork:** [Arm64 build guide](arm64.md), [benchmarks](../benchmarks), [GPU power](n1x-gpu-power.md),
  [against vLLM](n1x-vs-vllm.md), [performance notes](n1x-performance.md).
- **Upstream Basalt:** [README](../README.basalt.md), [running](running.md), [configuration](configuration/index.md),
  [Flash-Next](models/qwen38-flash-next.md), [precision](precision/index.md), [the `.basalt` file](model-file.md).
