# Arm64 and the integrated Blackwell GPU

The N1X pairs an Arm64 CPU with an integrated Blackwell GPU of CUDA compute capability 12.1 (`sm_121`). This port was tested on a 128 GB RTX Spark laptop with a 96 GB GPU allocation, natively on Windows 11 on Arm and in Ubuntu under WSL2 on the same laptop. DGX Spark’s GB10 also has compute capability 12.1. The tests recorded here ran on N1X hardware. [Setup guide](rtx-spark-setup.md) · [Current N1X benchmark results](../benchmarks)

Upstream Basalt builds for Arm64 Linux with the same capability: the GB10 of the DGX Spark and the machines built on it. Its
release carries a `linux-arm64` archive built for 12.1 ([release archives](platforms.md#release-archives)); this fork's release
carries the native Windows Arm64 ZIP.

A build is for one CPU architecture and one compute capability. x86-64 with 12.0 is unchanged. Arm64 defaults to 12.1;
`-DCMAKE_CUDA_ARCHITECTURES=120` builds Arm64 for a 12.0 card instead (not tested). `BASALT_CUDA_CC` (120 or 121) follows the
architecture you build for and is what the start checks the GPU against. A binary holds the code of one capability and refuses a
card of another at start.

| | Native Windows Arm64 | Linux Arm64 in WSL2 |
| --- | --- | --- |
| Tested on | Windows 11 on Arm, MSVC 19.52 (Visual Studio 2026 Build Tools) | Ubuntu 26.04 aarch64, GCC 15.2 |
| CPU | Armv8.2 with dot product (NEON CPU kernels) | Same N1X CPU |
| CUDA | 13.5 | 13.5 |
| Original port tests | 213 of 219 (below) | 224 of 225 (below) |

## Building

### The CUDA toolkit

CUDA 13.5 was used on Windows Arm64 and in WSL2. `tools/port/fetch_cuda.py` assembles one from NVIDIA's redistributable archives, without
the installer and without a driver component (the machine's own driver runs the binaries); each archive is checked against NVIDIA's
SHA-256. On Windows the runtime DLLs land in `bin\arm64`. On Linux the helper links `lib64` to `lib` so nvcc can find `libcudadevrt`.

### Windows on Arm64

Visual Studio 2026 or its Build Tools with the ARM64 C++ tools; the CMake and Ninja that come with it are enough.

```bat
python tools\port\fetch_cuda.py windows-arm64 C:\cuda-13.5
tools\port\build-win-arm64.cmd build C:\cuda-13.5
call tools\port\env-win-arm64.cmd C:\cuda-13.5
ctest --test-dir build -j 4
```

`env-win-arm64.cmd` finds Visual Studio with `vswhere`, enters its Arm64 environment and puts the toolkit's `bin` and `bin\arm64` on
`PATH`. Keep `bin\arm64` on `PATH` whenever the engine or a test runs: without it Windows stops each program that links cuBLAS with
a "cublas64_13.dll was not found" dialog, which waits for a click while ctest waits for the program.

### Linux Arm64

Linux needs CUDA 13, GCC 13+, CMake 3.24+ and Ninja, as on x86.

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

`-DBASALT_MODELS="inkling2;qwen4exp"` builds only the models named, which is much quicker for a first build; `all` builds every model.

`CUDACXX` names the toolkit's own `nvcc`: the `nvcc` of a distribution's CUDA package can stop on an SVE declaration in
`math-vector.h` from the system's glibc. CMake picks Arm64 from the machine and defaults the architecture to 121 there, so
`-DCMAKE_CUDA_ARCHITECTURES=121` only says it. A toolkit from `tools/port/fetch_cuda.py linux-sbsa ~/cuda-13.5` works the same way
with `~/cuda-13.5/bin` on `PATH` and `LD_LIBRARY_PATH=~/cuda-13.5/lib` for ctest. Under WSL2, add `/usr/lib/wsl/lib` (the driver)
to `LD_LIBRARY_PATH`, and keep the build out of `/tmp`, which WSL empties.

The tests that need a GPU run on the machine as they do on x86. The AVX tests and benches of the x86 kernels are not built on Arm64.

### Windows on Arm

Needs CUDA 13.4 or newer (CUDA's support for Windows on Arm begins with 13.4, its `windows-arm64` packages with 13.4.1; 13.5 and
MSVC 19.52 are tested) and an MSVC toolchain with the Arm64 compilers. From an Arm64 developer prompt, or after
`vcvarsarm64.bat`, as in [building on Windows](platforms.md#building-on-windows):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

The prompt is what chooses the architecture on Windows: an x64 prompt builds an x86-64 binary, which then refuses this GPU at
start. The NEON kernels are the same sources under MSVC as under GCC, and CMake finds the toolkit's `lib/arm64` import libraries
itself. Serve it with an Arm64 Python.

## What an Arm64 build changes

- **CPU kernels are NEON.** The x86 kernels (AVX2, AVX-512, F16C) are replaced by NEON ones (`cmake/arm64.cmake`). The dot
  products and activation quantizers of every format a pack uses are generated from llama.cpp's Arm code
  (`tools/port/extract_ggml_neon.py`, MIT), NVFP4, MXFP4, MXFP8 and Q2_0 rows are Basalt's own, and the vision encoder's CPU product
  folds its lanes in the AVX2 file's order. They need the Armv8.2 dot product (`-march=armv8.2-a+dotprod`; MSVC needs no switch).
  On a CPU with I8MM, `--exp n1x_i8mm=1` computes NVFP4 expert rows two tokens and two rows at a time (`nvfp4_i8mm.cpp`, opt-in).
- **No fused multiply-add the source did not ask for.** GCC and Clang build with `-ffp-contract=off`, so a scalar reference rounds
  as it does on x86 and as MSVC's Arm64 output does; the kernels ask for the FMAs they want.
- **Memory ordering.** x86 keeps loads and stores in order; Arm64 does not. The platform layer (`compiler.hpp`) has `store_fence`,
  `load_fence`, `prefetch` and `cpu_relax` (`isb`); a host thread that polls a word the GPU or another thread wrote takes a load
  fence before it reads what the word covers, and one that publishes takes a store fence first.
- **Synchronous copies.** On an integrated GPU a `cudaMemcpy` from pageable memory can return before the bytes reach the device
  (seen on Linux and Windows), so every synchronous copy of the engine goes through `core/device_copy.hpp`, which synchronizes the
  default stream after it. On a discrete card it is `cudaMemcpy`.

## Memory

The CPU and the GPU share one pool of memory.

**Linux (GB10).** The driver reports the system's free memory (MemFree) as the GPU's free memory, so the page cache counts as
used: right after a large download or file read it can report a small fraction of what the system has available. Its allocations
take the page cache back on demand, so the planners read an integrated GPU's free memory as the host's MemAvailable
(`core/gpu_mem_info.hpp`), at most the pool's total. At start Basalt logs one line per integrated card with the driver's own figure
beside the host's:

```
basalt: gpu 0 is integrated: cudaMemGetInfo <free> MiB free of <total> MiB; host RAM <avail> MiB available of <total> MiB; --vram-reserve-mib <n>
```

The planner sizes the weights and caches from what is available and keeps the reserve clear of it. Anything the RAM tiers hold
comes out of the same pool, so `--vram-reserve-mib` and `--ram-reserve-mib` together are the room left for the rest of the system.
The reserve has no integrated-GPU default: set it to what the OS and anything else on the machine need (a few GiB).

**Windows (N1X).** Firmware establishes a dedicated GPU segment, and Windows reports the actual segment size. Basalt reads the
available GPU memory and system commit budget at startup.

- **Free memory.** `cudaMemGetInfo` reports the carve-out plus a shared segment (110.5 GiB on the N1X), and its free figure misses
  memory mapped through the virtual-memory API, which is how the expert cache and the KV arena are made. Every sizing decision
  reads `core::device_mem_info`: on a discrete card exactly `cudaMemGetInfo`; on an integrated GPU the carve-out as the total, and
  as used the larger of what every process has written (NVML) and what the others held at the first reading plus what this process
  holds now (DXGI on Windows).
- **The Windows commit limit.** Integrated GPU allocations draw from the system commit budget. Basalt keeps headroom for
  serving buffers and the OS. When commit is the tighter limit, Flash-Next's automatic single-GPU placement sizes the GPU
  cache first. It keeps the hottest remaining experts that fit the RAM and commit budgets and reads the rest through the
  model's file mapping. The GPU reservation can stay at its current setting. Available commit can vary with the
  system-managed pagefile and other programs, so the amount of model data kept resident can change between launches.
- **Page-locked memory.** The pin budget comes from the adapter's local segment group (DXGI), since an integrated GPU has no
  non-local one.
- **The NPU.** NVML lists the laptop's NPU as a device with no compute capability; GPU selection skips it.
- **Modern Standby.** Such machines may move GPU memory out in standby, and a running engine stalls until the wake. The engine holds
  a power request while it runs (no idle sleep, `powercfg /requests` shows it); `SLEEP` withdraws it and `WAKE` or a request asks
  again. It changes no setting and does not keep the display on. Entering standby with the engine loaded has not been tested.

## Running

On Windows the launcher checks `.venv\Scripts\python.exe` beside the installation's `bin` directory, then falls back to `python` on the path. Pass `--python` to select a different interpreter with the server requirements installed. The release’s `setup.cmd` creates the virtual environment. [Install and run](rtx-spark-setup.md#install)

`tools/serve_speed.py` times a running server: `long` sends one long chat prompt (a text file, or a filler of N tokens) and
reports the prompt read and the decode; `fixtures` sends basalt-bench's requests as token ids to another engine's
`/v1/completions` (vLLM, llama.cpp) for a like-for-like comparison. `tools/serve_soak.py ... topics` measures several streams at once.

## Benchmarks

NVML reads little of an integrated GPU: on Linux its name only, no memory size, power limit or PCIe link.
`basalt-bench --hardware` shows such a card as `integrated`, and an Arm CPU is named by its core types from `/proc/cpuinfo`
(`10x Cortex-A725 + 10x Cortex-X925`); Windows names it from the registry instead (`NVIDIA RTX Spark N1X, 20 cores`). A
`--community` row records the machine's memory as the GPU's and takes its power from `--power-label W`, which it requires on an
integrated GPU (the SoC's limit is the system's, not the GPU's) and refuses beside a discrete card. On Windows NVML reports the
firmware's GPU share as the N1X's memory, so the engine tells the bench which of its cards are integrated
(`cudaDevAttrIntegrated`); the row records that share as the GPU's memory and the system's RAM plus the share as `ram_gib`. `bench.cmd` in the release records the 95th percentile of the GPU's busy power draw on that laptop's
first run, rounded to 5 W, as `power_w`, and keeps that figure for later runs so they update the same row.

## Quality

The GPU kernels are the discrete card's, compiled for 12.1, and give the same output as on that card. The NEON expert kernels sum
in a different order from the AVX-512 ones, so CPU experts are not bit-identical to an x86 build.

## Tests

| | Linux Arm64 (WSL2) | Windows on Arm64 |
| --- | --- | --- |
| Pass | 224 of 225 | 213 of 219 |
| Disabled | the x86 kernels' own tests (`iq_avx2_test`, `iq_avx512_test`, `nvfp4_cpu_rows_test`, `router_dot_parity`) | the same |

What does not pass:

- `video_test` (Linux): the decoded frames' channel sums are about 3% under the reference. Not investigated.
- `ds41_router_parity`, `ds41_dspark_parity`, `gqa_attn_parity` (Windows): they compare against hashes frozen from inputs made by
  libstdc++'s `std::normal_distribution`, which MSVC's draws differently. A limit of the tests, not of the kernels.
- `gdn_head_split_parity` (Windows): every bitwise check passes; the maximum relative error on MSVC's inputs is slightly over the bound.
- `ds41_attn_index_parity` (Windows): not investigated.
- `kv_arena_test` can fail when other GPU tests run beside it (`ctest -j`): it reads free memory while they allocate. Alone it passes.

## Limits

- The GPU kernels are the ones of the discrete card, compiled for 12.1; nothing is tuned for the integrated GPU's memory.
- Output of the NEON kernels is not bit-identical to the x86 kernels: greedy tokens can differ from an x86 build of the same pack
  when experts run on the CPU.
- No NEON EXL3 kernels: an EXL3 pack is refused on Arm64.

## Speed on the RTX Spark N1X

These are the original Arm64 port measurements. For current engine comparisons, see the [N1X BetterBench results](../benchmarks).

Windows 11 on Arm, native build, one process, the page file above. vLLM is a community build for the RTX Spark (vLLM 0.32.0) with
NVIDIA's NVFP4 checkpoint of the same model, MTP with two drafts, FP8 KV and one sequence; it read the same requests through
`tools/serve_speed.py fixtures`.

Qwen3.8-Flash-Next, `NVFP4-DQ6_K` pack, basalt-bench (fp16 KV):

| | Basalt | accepted, tokens per window | vLLM |
| --- | ---: | --- | ---: |
| decode conv | 80.8 tok/s | 65.9%, 2.55 | 49.1 tok/s |
| decode struct | 140.3 tok/s | 98.4%, 6.91 | 57.9 tok/s |
| decode prose | 67.8 tok/s | 64.3%, 1.88 | 45.6 tok/s |
| decode, token-weighted | about 116 tok/s | | about 55 tok/s |
| prompt read 16k / 64k | 2,558 / 2,638 tok/s | | 1,753 / 1,780 tok/s |

Every expert fits the GPU (24,576 slots, 63.3 GiB). The server, `--kv int8`, one long Chinese text as one user message, thinking
off, temperature 0, 512 tokens out:

| Prompt | Read | Decode |
| --- | --- | --- |
| 4,128 tokens | 1,473 tok/s | 63.6 tok/s |
| 191,231 tokens | 2,387 tok/s (80 s) | 55.1 tok/s |
| 260,124 tokens | 2,224 tok/s (117 s) | 54.3 tok/s |

`--max-running 4 --max-context 262144` (four slots of 262,144): one stream 63.7 tok/s, two 78.4 together, four 80.1 together. A
mixture of experts routes each request to its own experts, so batching saves few weight reads, and the memory bandwidth (LPDDR5X)
sets the ceiling.

Qwen3.8-27B, `QUASAR-NVFP4` pack, basalt-bench (fp16 KV): decode conv 50 tok/s (44.8% accepted, 6.20 per window), struct 157
(87.0%, 14.38), prose 36 (34.3%, 4.83); `--spec 0` 16.5 tok/s, about the memory bandwidth for 16 GB of weights a token; prompt read
2,757 tok/s at 16k and 1,632 at 64k. The server (`--kv int8`, four slots): a 4,125-token prompt reads at 2,773 tok/s and decodes at
27.2; a 260,130-token one at 1,036 and 14.3 (each token reads 8.6 GB of K/V besides the weights); one, two and four streams decode at
28.6, 52.4 and 72.3 tok/s together.
