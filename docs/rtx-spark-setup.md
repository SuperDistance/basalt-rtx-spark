# Set up Basalt on an RTX Spark N1X laptop

The Windows release runs natively on Arm64 and targets the N1X integrated GPU at CUDA compute capability 12.1 (`sm_121`).

## Install

**Windows Arm64 release.** Install the NVIDIA driver, Visual C++ Arm64 runtime and an Arm64 version of
Python 3.12 to 3.14. Download the [latest Windows ZIP](https://github.com/SuperDistance/basalt-rtx-spark/releases/latest)
and extract the whole folder. The archive includes the CUDA runtime libraries. Run `setup.cmd` to create the Python
environment and choose the model, port and settings. Run `start.cmd` to serve it or `start.cmd --setup` to choose again.
Use `--max-running 1` for a single request at a time.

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
uv sync --locked
```

The build script uses CMake's model selection. To match the prebuilt archive, use the
[Windows Arm64 build commands](arm64.md#windows-on-arm) with `"-DBASALT_MODELS=qwen4exp;qwen35"`.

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

On Qwen4-35B-A3B, setup chooses `"ple-io": "vram"` when the GPU can hold the weights and table with
24 GiB to spare. This moves a 10.7 GiB table out of host RAM. If keeping the table there would displace experts,
the engine warns and falls back to RAM or direct reads according to the current memory and commit budgets.

### Upgrade an existing installation

Run `update.cmd` in the install and choose a release, or extract the new ZIP into its own folder and run
`setup.cmd`. The updater in this ZIP downloads into a temporary folder, checks the SHA-256 and starts
setup in the new folder beside the current one. Your own ZIP files stay in place. If the destination
already exists, check its contents before starting `setup.cmd` there. Earlier releases use their own updater.

Run `update.cmd --check` to check for updates. It returns 0 for an available release, 1 for no update and
2 if GitHub is unavailable. `--yes` downloads the latest stable version without asking. Add `--pre` to
include pre-releases in a check or unattended upgrade.

Setup looks beside the new folder and in Downloads, Desktop and Documents for an earlier install. It
offers to move your packs, n-gram tables and settings, share packs through hard links, or leave the old
install alone. After a move you can keep or delete the old folder. Check any scheduled task or launcher
that still points to it. The packs may already have moved. Setup skips nested installs.

Absolute paths to moved packs and adapters follow the files. If a different file already occupies the
destination, the importer keeps the original and points the settings to it. A custom pack or adapter
outside the earlier models folder can also keep the earlier folder in use. Check the paths in the
imported settings before removing it.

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

Use `qwen4-35b-a3b` for the smaller pack. The server also supports JSON schemas and message token counts.
Setup enables `"vision": "dynamic"` on the larger memory configurations. This loads the image encoder as needed.
Set `"vision": "off"` to disable it. [Media and API options](running.md)

### Free GPU memory between sessions

On the single-GPU configurations here, run these commands from the release folder. Substitute your port.
The first command waits up to 60 seconds for work to finish and rejects incoming requests while draining.
The last command reloads weights from the pack, so keep it accessible.

```powershell
.\bin\basalt.exe park --port 8080 --wait 60 --reject
.\bin\basalt.exe status --port 8080 --json
.\bin\basalt.exe unpark --port 8080
```

The HTTP equivalents are `POST /sleep` with `{"wait_s":60}` and `POST /wake` with `{}`. A timeout returns
`409`. During the hold, inference returns `503`. Parking releases the expert cache and any prompt projection
copies while retaining the process and conversations. Unload the model to free its remaining allocations.

## Hardware

| | Tested | Notes |
| --- | --- | --- |
| Machine | HP OmniBook X with RTX Spark N1X, 128 GB | other N1X laptops should work; results welcome in [benchmarks](../benchmarks) |
| GPU memory split | 80 GiB GPU / 48 GiB Windows | Both 0.12 packs were measured at this split |
| OS | Windows 11 on Arm64 (build 28000) | native Arm64 build and release |
| Driver | NVIDIA 621.24 | |
| Disk | 121 GB for Flash Next or 51 GB for A3B | Includes a direct-read side file and setup headroom |
| Build tools | Visual Studio 2026 (or Build Tools) with ARM64 C++, Python 3.12 to 3.14 | CMake and Ninja come with Visual Studio |

GPU clocks and power vary during sustained workloads. The [benchmark comparison](../README.md#results) gives the observed draw for each run. [GPU power measurements](n1x-gpu-power.md)

## What changed from Basalt

- **Placement.** The loader accounts for GPU memory, host RAM and Windows commit. When all experts stay
  on an integrated GPU, the automatic budget can skip the duplicate host copy. An explicit
  `resident-budget-gib` keeps its own limit.
- **Prompts.** Flash Next uses a wider BF16 prefill when even the smallest projection slice exceeds its
  cache budget. Eligible cold text reads can pause at a whole chunk so a short request can finish first.
  Running chats get turns between chunks with MTP. With drafting off, a supported read can run concurrently.
- **Memory release.** On one card with a segmented expert cache, parking drops the mappings and keeps the
  addresses reserved. Waking restores them from the pack.

See [0.12 measurements](https://github.com/SuperDistance/basalt-rtx-spark/tree/main/benchmarks/results/2026-12-31-n1x-v012), [placement](n1x-gpu-first.md) and
[the prompt path](n1x-prompt-path.md).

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

For mixed Windows and inference use, start with **80 GiB GPU / 48 GiB host**. The 0.12 runs held every
routed expert of both setup packs in the GPU allocation. Each of four slots could address 262,144 tokens.
A context limit is a ceiling. The measurements do not cover four simultaneous prompts at that length.

Consider 96/32 for dedicated inference with a larger pack, or 64/64 for more host memory. At 96 GiB,
earlier device-wide peaks were [68.0 GiB with IQ3](../benchmarks/results/2026-11-24-n1x-cooled-release/release/gpu.csv)
and [79.3 GiB with FP4-Local](../benchmarks/results/2026-11-24-n1x-fp4-local/gpu.csv).

On the same earlier IQ3 build, 64 vs 96 GiB for the GPU delivered **74.0 vs 91.9 tok/s** single-stream decode and **697 vs 1,218 input tok/s** at the 2K cold-prefill target. Power varied between the runs. Windows manages dedicated and shared memory as separate budgets even though the CPU and GPU share physical memory. [Split measurements](n1x-vs-vllm.md) · [NVIDIA UMA guide](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)

DQ6_K reached **75.03 GiB** peak GPU use in its 96 GiB run. Typical use was close to FP4-Local at **72.62 vs 72.77 GiB** median, and both packs held all 24,576 routed experts on the GPU. These peaks include the whole device and vary with prompt scratch and available memory. [DQ6_K comparison](../benchmarks/results/2026-11-24-n1x-nvfp4-dq6-k)

## Documentation

[Contributing to Basalt RTX Spark](../CONTRIBUTING.md) · [Optional Linux container](docker.md)

- **This fork:** [Arm64 build guide](arm64.md), [benchmarks](../benchmarks), [GPU power](n1x-gpu-power.md),
  [against vLLM](n1x-vs-vllm.md), [performance notes](n1x-performance.md).
- **Upstream Basalt:** [README](../README.basalt.md), [running](running.md), [configuration](configuration/index.md),
  [Flash-Next](models/qwen38-flash-next.md), [precision](precision/index.md), [the `.basalt` file](model-file.md).
