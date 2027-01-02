# Contributing to Basalt RTX Spark

This fork runs Qwen3.8-Flash-Next and Qwen3.8-27B natively on RTX Spark N1X laptops with Windows 11 on Arm. Start with the [Windows Arm64 setup](docs/rtx-spark-setup.md) and [N1X benchmark instructions](benchmarks/README.md).

## Scope

- **Target the N1X.** The Arm64 build compiles its main CUDA kernels for the integrated GPU's compute capability 12.1 (`sm_121`). CPU expert kernels use Arm NEON. Weight and KV placement must account for the GPU memory split, available RAM, and the Windows commit limit.
- **Preserve the inherited builds.** Linux Arm64 and the upstream x64 build for discrete Blackwell (`sm_120`) share engine code. Keep architecture selection in the build and platform layers. The available GPU backends and CPU fallback paths stay within Basalt's existing CUDA design.
- **No other backends.** No ROCm/HIP, no AMD, no Intel/SYCL/oneAPI, no Apple/Metal, no CPU-only main path. On x64 the main card is sm_120, and split and tensor need every card sm_120; an older NVIDIA card (Ada, Ampere, Hopper and earlier) is accepted only in a role that computes no model layers, which is the peer card holding experts or the `--vision` sidecar encoder. Each of those roles is a build option off by default that adds its own cubins and leaves the Blackwell path unchanged (`-DPEER_ADA=ON` is the shipped example). No compatibility layers or `#if` branches for anything else, and pull requests adding a non-CUDA backend will be closed.
- **Engine code is platform-neutral.** No OS or compiler names and no raw OS calls outside the platform layer; a missing seam is added there with a Linux and a Windows body. See [platforms](docs/platforms.md).
- **Engine log lines carry their level.** A line to stderr goes through `include/basalt/log.hpp` (`basalt::log::info`, `warn` or `error`), which writes `basalt <area>: [warning: |error: ]<text>`; the server and the terminal read the level from that marker and never from the words. A warning is a fallback or a lost function, an error is a failure or a refusal, everything else is info. `tools/check_stderr_logging.sh` fails when engine code names stderr anywhere else. Lines are terse facts (what was decided, its value, at most the flag to change it), and the text of lines the server parses does not change.
- **Keep runtime behavior in the engine and server.** The Windows distribution's setup and start scripts handle environment setup and launch. Implement serving, benchmarking and conversion through their existing entry points.
- **Check kernel stack frames.** Run `python tools/check_spills.py build` to compare the kernels in your build with `tools/spill_baseline.txt`. Explain any growth and refresh the affected entries with `--update` in the same commit.
- The Windows Arm64 archive includes launchers under `tools/release/windows-arm64/`. Keep engine work in Basalt and test the setup and upgrade paths when changing the archive.
- **One fast path.** No per-user tuning flags or alternative kernels selected at run time. A change that wins replaces the old path; a change that doesn't win isn't merged. A/B and diagnostic flags are off by default and are not documented as settings. User-facing settings are limited to model, context, multi-GPU and serving options.
- **No shims and no dead code.** A removed or renamed flag, option, field or code path is simply gone: no alias, no fallback, no "was retired" message. The normal unknown-flag error covers it. Code nothing uses is deleted in its own commit.
- **Defaults are measured.** A default, or an automatic pick that replaces one, changes only after a measured run on hardware where it is picked.
- **No environment-variable knobs.** Everything the engine reads is a command-line flag or a config entry; diagnostics (profiling, timing, logs) are flags too, off by default.
- **Decode comes first.** A prefill gain never costs decode speed; every prefill change shows a decode number too.

## Code structure

- **Shared code is model-agnostic.** It sees a model only through the adapter, a model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed as they were. See [adding a model](docs/architecture/adding-a-model.md).
- **Logic exists once.** What two models need lives in shared code and takes each model's numbers as parameters. Follow the existing pattern before adding a new one.
- **One serving loop** runs every request of every model; a model plugs into it and never forks it. See [persistent serving](docs/architecture/serving.md).
- **The engine does the work, the server serves.** Tokenizing and per-request work run in C++. `serve/` parses, routes and streams, names no model, and never repairs model output; constrained decoding (grammar) handles structure.
- **Build structure: no slow TU.** A clean Release build must finish in under 10 minutes on 32 threads, and nvcc compiles a translation unit on one core, so the build takes as long as its slowest `.cu`. Keep every `.cu` to about a minute or two alone: a kernel that is instantiated in several variants (like `dm_peer_kernel`) gets one `.cu` per variant, behind a getter that returns its address (no relocatable device code), and shared device code goes in a header with no kernel in it. A `.cu` does not include another `.cu` (`tools/check_cu_includes.sh` fails on a new one; `tools/cu_includes.allow` lists the few that must inline). Time a new or changed `.cu` alone (`nvcc --time`) and report it with the change.
- **Headers stay lean.** A header is compiled once per file that reaches it, and by nvcc three times per `.cu`. A shared header holds declarations, small hot functions and templates; every other body goes into a `.cpp`, because GCC instantiates the templates of each inline body it parses, used or not. `tools/check_heavy_headers.py` names the standard and CUDA headers that cost more than the code around them, and what to use instead. `src/platform/std_pch.hpp` is a precompiled header for the rest of the standard library: it only makes a build faster, so a file still includes what it uses (CI builds without it).

## What every change must include

1. **A parity test** for every new or changed kernel: random inputs plus the real model geometry, compared against (a) the current Basalt kernel it replaces and (b) the plain CPU reference for that operation (dequantize, then accumulate in double precision). Report the max absolute and relative error against both. A kernel meant to be bitwise-neutral must match the frozen output hashes of the current kernels. The output for a token must not depend on the batch/window width or the token's position in it; the test must check that.
2. **A profile.** Give a microbench line for the kernel: µs per call and achieved GB/s (or TFLOP/s) against the bytes or FLOPs it must move. Give an end-to-end number from `basalt-bench`: ms per decode window and passes/s, not only tok/s, which drafting luck moves.
3. **A quality check:**
   - Bitwise-identical output: show the greedy-identity check against the previous build. Pin the expert tiers, since changes in GPU module size move the auto-sized tiers and change rounding. A change on the decode path also shows `greedy_identity.py --slots`: solo, every slot alone and slots permuted give the same tokens.
   - Changed numerics (new reduction order, precision, quantization): run the [quality suite](docs/precision/quality-suite.md) against the model's BF16 reference through the decode path, in its paired mode against the previous build, and report mean KLD, top-1 agreement and the PPL ratio with their error bars; or the perplexity/KLD gate against the BF16 reference ([docs/precision/quality.md](docs/precision/quality.md#the-bf16-reference)), reporting PPL, mean KLD and top-1 agreement next to the previous build's. Large changes need the full run (the suite's full set, or 100 chunks), not just the quick one. The `docs/precision/` page that covers the change is updated in the same change, with fresh numbers where it quotes them.
   - The bar: a default path is lossless only when mean KLD and top-1 are the same or better than the previous build's (within the suite's paired error bar). A change that costs quality is opt-in (a flag, as `--kv fp8` is) and its precision page states the measured cost.
   - Activation precision: decode never runs 4-bit activations (W4A4); a change that does is not accepted. Prefill may run W4A4. MoE decode experts run 8-bit (q8_1) or 16-bit activations; a new NVFP4 model uses the 16-bit tensor-core tiles where an ABBA shows they are at least as fast, and keeps q8_1 where they are not.
   - Quantize once. Weights go to their kernel format straight from the BF16 (or float) checkpoint, either stored that way in the pack or converted from stored BF16 at load. Converting an already quantized format into another one (for example Q8_0 to int8 rows) adds a second rounding and is not accepted.
4. **Benchmark hygiene:**
   - Report the N1X memory split, pack, placement, KV and draft settings, concurrency, Windows power mode and cooling profile. Record GPU power, clocks and temperature during the measured phase. Include the driver’s power limit when available. If it is unavailable, label the measured rails and averaging window. [Power methodology](benchmarks/results/2026-11-24-n1x-verified-default/power-method.md)
   - Exercise the applicable shipped defaults. Run BetterBench and the feature coverage workloads, including a cold fourth request arriving during three active decodes. Record join time to first token and the longest incumbent stall. [Feature coverage](benchmarks/feature-coverage.md)
   - A/B comparisons alternate the two builds in the same session (ABBA), with the expert tiers pinned to the same placement in both. Numbers taken in different sessions drift and aren't comparable.
   - A PR making a performance claim includes verifiable ABBA evidence: the exact candidate and baseline revisions, command and configuration, the four measurements in run order, and the GPU power limit and expert placement. Include the raw output or a durable artifact link so reviewers can check the comparison without requesting it later.
   - Numbers are cold first runs of the real engine, at a placement real users get. A gain that only exists with experts spilled to the SSD is not a headline.
   - A claim that something can't get faster comes with a per-step breakdown against the measured hardware limit.
   - Keep warm-up and fixture order as `basalt-bench` defines them.

## Code style

- Kernels are `__device__` stage functions that take their block/warp index as an argument, with thin `__global__` wrappers, so they can be fused into persistent kernels. Never use `cp.async.bulk.shared::cluster`; use `cp.async.bulk.tensor.*.shared::cta` for TMA.
- Comments are brief and stateless: what the code does and why. No hardware names, measured numbers, dates or history in comments. Those belong in the commit message or the PR.
- Keep adapted third-party code's license headers intact (ggml/llama.cpp is MIT).

## Commits and pull requests

- Small, logical commits with the message style `area: what it does`. Each commit must build. A small change across areas is one commit.
- No personal names or serving configurations in commit messages, comments or docs.
- Ported or adapted work keeps its original authors as `Co-Authored-By` lines.
- Never amend or force-push shared branches; add new commits.
- Before opening a PR, search open PRs and issues for the same change. If one already covers it, contribute there or coordinate before opening another.
- The [fork's CI](.github/workflows/ci.yml) selects native checks from the changed paths. The native builds target Arm64 on Windows and Linux. For changes sent upstream, follow [upstream's current contribution rules](https://github.com/jesdga95/basalt/blob/main/CONTRIBUTING.md), including the open PR limit and the evidence and rebase deadlines.
- No notes, scratch files or generated reports in the repo.
- Docs: no file over 300 lines; split a longer topic into a folder of files; keep docs short, stateless and free of duplication. Web UI text uses proper casing ("Basalt") and no em dashes.
- **An agent-written PR uses the template, in full.** An AI agent that writes a PR description reads `.github/PULL_REQUEST_TEMPLATE.md` and fills every section in order. Write "n/a" and the reason in a section the change does not touch; do not delete it and do not replace the template with a summary of your own.
- A PR description lists: what changed, the parity results, the microbench and `basalt-bench` before/after (with the power limit), and the quality-check result. Link or attach the underlying evidence; summary claims alone are not sufficient.
- Performance evidence includes the candidate and baseline revisions, command and configuration, the ABBA measurements in run order, power limit and expert placement, plus raw output or a durable artifact link.
- For changed numerics, include the full quality-suite results (not only `--smoke`): exact command, candidate and baseline revisions, reference name and checksum, mean KLD, top-1 agreement and PPL ratio with error bars, and raw output or a durable artifact link. The [Basalt quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main) and [KLD bases dataset](https://huggingface.co/datasets/jesdga/basalt-kld-bases) hold the published quality data and reference bases.

## Other ways to help

A BetterBench run on another RTX Spark laptop helps show how memory split, driver, and cooling affect this engine. Start with the [benchmark instructions](benchmarks/README.md#running-it). Submit the result, effective settings and sensor samples with the [hardware report template](benchmarks/TEMPLATE.md). For a competing engine, use the same laptop and requests and document the quantization and cache differences.

## License

Basalt is MIT licensed and includes code from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). By contributing you agree your contribution is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
