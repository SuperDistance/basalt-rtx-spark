# N1X performance results

Run the [production feature coverage workloads](feature-coverage.md) alongside each BetterBench comparison. The cold-join check submits an uncached fourth prompt after three streams are producing output and verifies their progress during prefill.

Measure native Windows Arm64 serving on the RTX Spark N1X with the [shared BetterBench preset](betterbench-config.json). [Run it on your laptop](#running-it) · [Contribute a result](#contributing-a-result)

**Just want to share your laptop's numbers?** `bench.cmd` in the release folder runs the ten-minute [community preset](../docs/community.md) and opens a post with the result filled in; no install, no pull request. BetterBench, below, is the full serving comparison (35-45 minutes).

## Engine comparison

Every row ran Qwen3.8-Flash-Next on the same RTX Spark N1X laptop with 128 GB of unified memory and a 96 GB GPU allocation. BetterBench 0.6.1 used the same 392-request workload in each run.

| Group | Engine | Quant | Weighted single-stream decode (tok/s) | Short-prompt time to first token (ms) | Four-stream mixed throughput (tok/s) |
| --- | --- | --- | ---: | ---: | ---: |
| **This project** | Basalt RTX Spark · v0.8.0-rtx-spark.2 | `UD-IQ3_XXS` | 104.50 | 308 | **137.0** |
| **This project** | Basalt RTX Spark · source build, Nov 27 | `UD-IQ3_XXS` | **105.44** | 267 | 125.3 |
| **This project** | Basalt RTX Spark · source build | `FP4-Local` | 94.26 | 353 | 106.1 |
| **This project** | Basalt RTX Spark · source build | `NVFP4-DQ6_K` | 95.37 | 358 | 105.2 |
| **Reference** · Nov 24 | Basalt + Arm64 port | `UD-IQ3_XXS` | 84.05 | 619 | 85.2 |
| **Reference** | TensorFold 1.3.7 | `FP4-Local` | 60.82 | **224** | 98.1 |
| **Reference** | Native vLLM for RTX Spark 0.2.0 | `FP4-Local` (NVFP4 / MXFP8) | 55.39 | 244 | 105.6 |
| **Reference** | Native llama.cpp b12359 | `UD-IQ3_XXS` | 46.49 | 442 | 68.6 |

The v0.8.0-rtx-spark.2 row ran on December 17 with the refreshed release ZIP's engine; its decode is the better of two decode runs (the full run gave 104.21), and it reads prompts of 8K tokens and more faster than November 27 (2,766 against 2,404 tok/s at 64K) ([December 17 runs](results/2026-12-17-n1x-v080-2)). The first v0.8.0 ZIP, v0.8.0-rtx-spark.1, read short prompts slower (582 ms to the first token, 124.8 tok/s across four streams; [December 16 runs](results/2026-12-16-n1x-v080)). The source-build rows ran on November 27 (`main` with the capped first thinking pass). TensorFold, vLLM and llama.cpp ran on November 28, each reference engine with the quant of a Basalt row: NVIDIA FP4-Local for TensorFold and vLLM, `UD-IQ3_XXS` for llama.cpp. All ran in cooled pieces that were kept only when the GPU stayed in P0, on the same power settings. Busy decode drew 52–55 W GPU for Basalt, 46.3 W for TensorFold, 44.3 W for vLLM and 47.1 W for llama.cpp; the lower draws are the engines' own load. The IQ3 source-build decode is the best of five decode runs (median 104.17, range 100.34 to 105.44); its other columns are from the one full run. These runs logged the GPU only; in the November 24 IQ3 decode, which logged both rails, the CPU cores added 3.8 W to the GPU's 47.5 W. The Arm64 port row is from November 24 and was not rerun; that day's busy decode drew 49.2 W for the port, and Basalt scored 92.76 (release ZIP, IQ3) under the same conditions. Basalt used four 262,144-token slots, INT8 KV and MTP 8. TensorFold used its defaults with four streams at a 196,608-token window, the most its memory budget allows for four. Native vLLM ran its recipe with FP8 target KV and MTP 7. llama.cpp used four slots, flash attention and MTP 3. [November 27 runs](results/2026-11-27-n1x-main-rerun) · [Release ZIP](results/2026-11-28-n1x-release-3) · [Reference engines](results/2026-11-28-n1x-reference-engines) · [November 24 runs](results/2026-11-24-n1x-cooled-release)

**November 24 memory and power, FP4 quants.** Both FP4 quants used the same native source build with all 24,576 GPU expert slots and Windows file caching for the n-gram table. Whole-GPU memory sampled each second during BetterBench had nearly identical medians (72.62 GiB DQ6_K, 72.77 GiB FP4-Local). The sampled peaks were **75.03 GiB** and **78.23 GiB**, respectively. DQ6_K started with 4.38 GiB of host expert backing versus 3.26 GiB for FP4-Local. During busy decode, their GPU means were 48.39 W at 73.77°C and 46.00 W at 73.11°C. A smaller GPU allocation needs a separate placement test. [Measured source](https://github.com/SuperDistance/basalt-rtx-spark/commit/1bc565f277a3fb02c6182ea5ba0e9086b3f637e0) · [DQ6_K telemetry](results/2026-11-24-n1x-nvfp4-dq6-k) · [FP4-Local telemetry](results/2026-11-24-n1x-fp4-resident-ring)

**Cold prompt reading on IQ3 (November 24).** At the 2K target the release reached 1,767 input tok/s versus 967 on the Arm64 port (+82.7%). Median time to first token fell from 1.59 to 0.88 seconds (−44.8%). Each engine processed eight prompts in this group, spanning 1,522–1,593 actual tokens across both runs. At the 64K target, around 47,100 actual tokens, throughput rose from 1,999 to 2,288 tok/s (+14.5%). Across the five tested depths the throughput gain ranged from 7.2% to 82.7%. [Per-depth samples](results/2026-11-24-n1x-cooled-release)

On November 24, on FP4-Local, Basalt read prompts faster than native vLLM at four of five depths. At the 32K target, Basalt processed **1,951 input tok/s** versus **2,123** for vLLM. At that depth Basalt still loaded some expert weights from file. vLLM led in four-stream mixed throughput. Busy decode averaged 46.00 W GPU for Basalt and 35.02 W for vLLM. The engines used different KV formats. [FP4-Local measurements](results/2026-11-24-n1x-fp4-resident-ring)

![Median cold input tokens per second at five target prompt depths. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 on December 17 (decode from the better of two decode runs), and FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](img/engines-v080-prefill.svg)

![Median output tokens per second in eight decode scenarios. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 on December 17 (decode from the better of two decode runs), and FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](img/engines-v080-decode.svg)

![Aggregate output tokens per second at one through four streams. This project has three columns: IQ3 from v0.8.0-rtx-spark.2 on December 17 (decode from the better of two decode runs), and FP4-Local and NVFP4-DQ6_K from November 27. Reference columns are the Arm64 port with IQ3 from November 24, TensorFold and native vLLM with NVIDIA FP4-Local, and native llama.cpp with UD-IQ3_XXS, all on this laptop.](img/engines-v080-concurrency.svg)

**FP4 prefill under memory pressure.** With a 2,560 MiB GPU reserve, the new 64-slot staging ring saved about 844 MiB versus the 384-slot ring. The same 23,633-token prompt stayed in one chunk and staged zero expert blobs from file, down from 1,586. Across two runs per configuration, mean time to first token fell **26.7%** (14.20 and 14.16 s to 10.41 and 10.38 s). On a fresh engine with the default 700 MiB reserve, the full ring fit. At 3,072 MiB neither ring fit outside the expert cache. [Controlled measurements and output checks](results/2026-11-24-n1x-fp4-prefill-chunks)

### Supported quantizations and single-stream decode rates

The documented Flash-Next quants for both Basalt engines include `NVFP4-DQ6_K`, `NVFP4-DQ8`, `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XS`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q8_0`. Basalt RTX Spark also completed BetterBench with NVIDIA `FP4-Local` converted to `.basalt`. The vLLM for RTX Spark 0.2.0 recipe for Flash-Next uses `FP4-Local`. The table above gives BetterBench throughput for the packs tested. [Basalt pack catalog](../docs/models/qwen38-flash-next.md#pack) · [vLLM release recipes](https://github.com/devjeonghwan/vllm-for-rtx-spark/blob/e9412963ff4619da5f97f8b5e3c2dd274967df87/README.md)

On November 27, NVFP4-DQ6_K led FP4-Local by **1.1 tok/s** for weighted decode (95.37 vs 94.26). On November 25 FP4-Local had led by 3.9 tok/s, and on November 24 they finished within 0.1 tok/s of each other, so the two packs are about even. Of these three packs, **UD-IQ3_XXS** had the highest weighted decode rate on this laptop. For closer agreement with BF16, the pack publisher measured **91.65%** top-token agreement for DQ6_K versus **88.67%** for IQ3 on the same 100 WikiText-2 chunks. [Publisher’s quality test](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/fc721830e519ab52012d372e89b90d9a7df30ff2/README.md#quality)

Earlier N1X single-request tests measured output tokens per second for three prompt types. The ranges span two runs per quant.

| Group | Engine / model | Quant | Conversation | Structured output | Prose |
| --- | --- | --- | ---: | ---: | ---: |
| **This project** | Basalt RTX Spark / Flash-Next | `UD-IQ3_XXS` | 79.0–84.1 | 141.3–147.0 | 73.3–75.4 |
| **This project** | Basalt RTX Spark / Flash-Next | `FP4-Local` | 81.6–82.7 | 133.5–136.1 | 68.3–69.2 |
| **This project** | Basalt RTX Spark / Qwen3.8-27B | `QUASAR-NVFP4` | 48.6 | 143.7 | 33.1 |
| **Reference** | Basalt + Arm64 port / Flash-Next | `NVFP4-DQ6_K` | 80.8 | 140.3 | 67.8 |

The alternating Flash-Next IQ3 and FP4-Local runs used INT8 KV, MTP 8 and fully GPU-resident experts. Busy GPU draw was 36.8–42.4 W for IQ3 and 38.4–41.4 W for FP4-Local. The Arm64 port used FP16 KV for its NVFP4-DQ6_K test. The 27B run used INT8 KV and a 16-token block drafter. The other listed packs have no comparable N1X throughput measurement in these runs. [Per-run measurements](results/2026-11-23-n1x-quantization) · [Arm64 port fixtures](../docs/arm64.md#speed-on-the-rtx-spark-n1x)

The [benchmark archive](results) contains the individual runs and scheduler experiments.

From the repository root, regenerate the charts with PowerShell.

```powershell
$new = 'benchmarks/results/2026-12-17-n1x-v080-2'
$old = 'benchmarks/results/2026-11-27-n1x-main-rerun'
$run = 'benchmarks/results/2026-11-24-n1x-cooled-release'
$ref = 'benchmarks/results/2026-11-28-n1x-reference-engines'
python benchmarks/plot.py --out benchmarks/img --prefix engines-v080 --overview-depth 64000 --overview-title "Qwen3.8-Flash-Next" `
  "$new/fn-headline/results.json" 'Basalt RTX Spark (UD-IQ3_XXS · v0.8.0)' `
  "$old/main-fp4-local/results.json" 'Basalt RTX Spark (NVIDIA FP4-Local · Nov 27)' `
  "$old/main-dq6k/results.json" 'Basalt RTX Spark (NVFP4-DQ6_K · Nov 27)' `
  "$run/arm-port/results.json" 'Basalt + Arm64 port, Nov 24 (UD-IQ3_XXS)' `
  "$ref/tensorfold-fp4-local/results.json" 'TensorFold (NVIDIA FP4-Local)' `
  "$ref/vllm-fp4-local/results.json" 'Native vLLM for RTX Spark (NVIDIA FP4-Local)' `
  "$ref/llama-cpp-iq3/results.json" 'Native llama.cpp (UD-IQ3_XXS)'
python benchmarks/results/2026-12-16-n1x-v080/a3b_chart.py
```

## Running it

1. Install BetterBench 0.6.1 (`pip install -e .` in a clone of its repository; Python 3.10+).
2. Start the server with the config you are measuring (the one these runs used is in the [setup guide](../docs/rtx-spark-setup.md)).
3. From this repository’s root, run BetterBench in PowerShell. Set the quant and memory split to match the server you started. The build ID should identify its binary or source revision.

   ```powershell
   $build = git rev-parse --short HEAD
   python -m betterbench.cli run --no-update-check --endpoint http://127.0.0.1:8080/v1 --model flash-next `
     --config benchmarks/betterbench-config.json --max-model-len 262144 `
     --note "engine=$build" --note quant=UD-IQ3_XXS --note 'hardware=RTX Spark N1X, 96 GB GPU split' `
     --name n1x --out n1x.json
   ```

   The config is BetterBench's community settings: temperature 0.7, top-p 0.95, top-k 20, a cold prefix cache, 3 warm-up
   and 20 measured passes per category, the 2K-64K prefill sweep, and 48 requests at each concurrency from 1 to 4. A run
   takes 35-45 minutes.

4. Log the GPU's power and clock beside it, for example
   `nvidia-smi --query-gpu=timestamp,pstate,power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv -l 1 > n1x.gpu.csv`.

### The power state matters

On the N1X the GPU boosts to about 55-60 W, and on some laptops it then settles at a sustained floor of 22-28 W about
eight minutes into a load, which takes 20-40% off the later phases of a run. Holding the budget up (for example by
re-applying the laptop's performance thermal profile when it starts to decline) keeps it around 40-55 W. Say which
state your run was in and include the GPU log; compare runs only when they ran in the same state, ideally back to back.
See [the GPU power measurements](results/2026-11-24-n1x-verified-default/power-method.md).

## Contributing a result

Add `results/<date>-<maker>-<model>-<chip>-<ram>/` with:

- the BetterBench JSON (`<engine>.json`), and the HTML report if you like;
- the GPU log (`<engine>.gpu.csv`);
- a `README.md` filled in from [TEMPLATE.md](TEMPLATE.md): the machine, the GPU memory split, driver, OS build, power
  source and mode, fan and thermal profile, anything holding the power budget up, the engine commit and server config,
  the model pack, and anything else that ran during the run.

Then add a row to the table above and open a pull request. Results from other engines on the same machine are
welcome too, run with the same config. If a pull request is more than you want to do, post the BetterBench JSON and the
GPU log in the [Benchmarks discussion](https://github.com/SuperDistance/basalt-rtx-spark/discussions/categories/benchmarks)
with the facts from [TEMPLATE.md](TEMPLATE.md) instead.

Archived BetterBench files identify the test machine by model in the `env.host` field. System hostnames and user profile paths can be omitted from contributed runs.
