# Reference engines on this laptop · November 28, 2026

These runs put other engines through the same test as Basalt RTX Spark, on the same laptop, so the reference rows of
the [results table](../../README.md) compare like with like. Each engine ran the quant of a Basalt row:

- **TensorFold and vLLM** ran NVIDIA's
  [`Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) weights (revision
  `b9ce18a6` here), the NVIDIA quant that Basalt's [FP4-Local row](../2026-11-27-n1x-main-rerun/main-fp4-local) runs
  after conversion to `.basalt`.
- **llama.cpp** ran Unsloth's [`UD-IQ3_XXS` GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ3_XXS),
  the quant Basalt's [IQ3 rows](../2026-11-27-n1x-main-rerun) run as `.basalt`. It replaces the November 25 llama.cpp
  row, which ran `UD-IQ4_XS`.

What is held the same:

- **Laptop and power.** HP OmniBook X with the RTX Spark N1X, 128 GiB memory with a 96 GiB GPU split, on AC power,
  Windows Balanced power scheme. Nothing else ran during a piece.
- **Test.** BetterBench 0.6.1 with the preset of the Basalt rows: eight decode scenarios, prompt reads at five depths
  and one to four concurrent chats. Every engine got the same requests, with temperature 0.7, top-p 0.95, top-k 20 and
  thinking on as the chat template's default.
- **Method.** Seventeen cooled pieces against one server process, each kept when the GPU was in P0 for at least 90% of
  busy samples, otherwise the best of three tries, as in the
  [November 25 runs](../2026-11-25-n1x-rerun#how-the-runs-were-assembled). `pieces.json` and `power.json` in each
  folder list every try.
- **Four chats at once.** Every server was started for four concurrent requests.

### NVIDIA FP4-Local

| Run | Engine | Weighted decode (tok/s) | 1 / 2 / 3 / 4 chats (tok/s) | Median first token | Prompt read at 2K / 8K / 16K / 32K / 64K (tok/s) | Busy decode GPU W |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [main-fp4-local](../2026-11-27-n1x-main-rerun/main-fp4-local) (Nov 27) | Basalt RTX Spark `main` | **94.26** | **84.9** / **95.0** / **103.3** / **106.1** | 353 ms | 1,715 / **2,206** / **2,429** / **2,556** / **2,561** | 52.1 |
| [tensorfold-fp4-local](tensorfold-fp4-local) | TensorFold 1.3.7 | 60.82 | 57.8 / 74.3 / 88.3 / 98.1 | **224 ms** | **1,946** / 2,031 / 1,993 / 1,993 / 1,933 | 46.3 |
| [vllm-fp4-local](vllm-fp4-local) | vLLM for RTX Spark 0.2.0 | 55.39 | 53.4 / 81.4 / 95.8 / 105.6 | 244 ms | 1,779 / 2,190 / 2,232 / 2,287 / 2,264 | 44.3 |

On the same weights, Basalt decodes one chat 1.55× as fast as TensorFold and 1.70× as fast as vLLM. At four chats the
three are closer: Basalt leads TensorFold by 1.08× and vLLM by 1.005×. Both reference engines return the first token
sooner, and TensorFold reads 2K prompts faster; from 8K up Basalt reads faster than both, by 1.13× over vLLM at 64K.

### UD-IQ3_XXS

| Run | Engine | Weighted decode (tok/s) | 1 / 2 / 3 / 4 chats (tok/s) | Median first token | Prompt read at 2K / 8K / 16K / 32K / 64K (tok/s) | Busy decode GPU W |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [main-iq3-headline](../2026-11-27-n1x-main-rerun/main-iq3-headline) (Nov 27) | Basalt RTX Spark `main` | **105.44** | **92.9** / **108.7** / **120.8** / **125.3** | **267 ms** | **1,928** / **2,281** / **2,410** / **2,444** / **2,404** | 53.9 |
| [llama-cpp-iq3](llama-cpp-iq3) | llama.cpp b12359 | 46.49 | 43.3 / 33.5 / 39.4 / 68.6 | 442 ms | 844 / 899 / 901 / 850 / 767 | 47.1 |

On the same quant, Basalt decodes one chat 2.27× as fast as llama.cpp and four chats 1.83× as fast, and reads prompts
2.3–3.1× as fast. The Basalt row is the README headline: decode from the best of five decode runs (the median is
104.17), the other columns from the full run.

## TensorFold 1.3.7

[TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0) supports Windows on Arm with the RTX Spark from
source. It was built from the `v1.3.7` tag (`b336654`) with Zig 0.17.0 and CUDA 13.5 for `sm_121`:
`zig build native install -Dsm=121 -Dstrip=true`. Two build changes were needed on this toolchain; neither changes a
kernel:

- nvcc ran with `--use-local-env` (through `NVCC_PREPEND_FLAGS`), because the MSVC build tools here are a portable copy
  without the `vcvarsarm64.bat` nvcc looks for.
- nvcc 13.5 with MSVC as the host compiler rejected the explicit template instantiations in
  `zig/kernels/cuda/fn_int4.cu` ("no instance of function template matches the specified type"). The three
  instantiation macros there were changed to instantiate each kernel by taking its address instead
  (`static void* const x = (void*) &kernel<...>;`).

The server ran with its defaults (MTP plus copy drafts, its `stable` profile) and four streams:
[`server-command.txt`](tensorfold-fp4-local/server-command.txt). One setting differs from the Basalt rows: the context
window. Four streams at 262,144 tokens need 31.58 GiB of state and TensorFold's memory budget leaves 24.66 GiB after the
weights (73.28 GiB) and its reserve, so it refuses to start. It ran at 196,608 tokens per stream instead, which every
BetterBench prompt fits. TensorFold reports that structured output needs `tfgrammar.dll`, which a source build does
not include; BetterBench sends no structured-output or tool requests, so no request was affected.

All decode pieces ran at a P0 share of 0.98 or more. TensorFold drew less power in decode than Basalt (46.3 W against
52.1 W) on the same power settings; that is the engine's own load, not a limit. Its 64K prompt read stayed below 90%
P0 in all three tries (0.73, 0.72, 0.68) at about 60 W, the P-state label seen in heavy prefill on this GPU, and the
first try is kept.

## vLLM for RTX Spark 0.2.0

The native Windows Arm64 vLLM port (vLLM 0.32.0) ran its own recipe for this model and memory split,
`configs/qwen3.8-flash-next/gpu-96gb-draft-kv-bf16.yaml`: FP8 target KV, BF16 draft KV, MTP with 7 draft tokens and
block verification, prefix caching and up to 16 sequences
([`server-command.txt`](vllm-fp4-local/server-command.txt)). Python ran in UTF-8 mode (`PYTHONUTF8=1`): with the
Chinese locale on this laptop, the port's kernel loader otherwise reads one of its own source files in the GBK
codepage and stops at startup. The setting changes no computation.

Every piece was kept on its first try, at a P0 share of 0.91 or more. vLLM drew 44.3 W in busy decode on the same power
settings as Basalt's 52.1 W; as with TensorFold, that is the engine's own load. The November 24 vLLM row on this
laptop scored 54.19 weighted at 35.0 W, within 2.2% of this run.

## llama.cpp b12359

The Windows Arm64 CUDA build of llama.cpp b12359 ran with the settings of the
[November 25 llama.cpp run](../2026-11-25-n1x-llama-cpp), on `UD-IQ3_XXS` instead of `UD-IQ4_XS`: four slots over a
262,144-token context, flash attention, MTP with 3 draft tokens from Unsloth's Q8_0 MTP head
(`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`), batch 2048 and micro-batch 512
([`server-command.txt`](llama-cpp-iq3/server-command.txt)).

Every piece was kept on its first try, at a P0 share of 0.95 or more, and busy decode drew 47.1 W. Two and three
concurrent chats gave less total output than one (33.5 and 39.4 against 43.3 tok/s) at about 39 W with the GPU in P0;
on `UD-IQ4_XS` on November 25 they gave 45.9 and 60.7. Single-chat decode was within 3.1% of that run (45.08).
