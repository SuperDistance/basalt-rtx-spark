# N1X performance results

Use the [BetterBench preset](betterbench-config.json) for the Windows Arm64 serving comparison. Run
[the feature checks](feature-coverage.md) alongside it to see how an incumbent chat behaves when a
long prompt arrives. For a shorter test, `bench.cmd` in the ZIP runs the [community preset](../docs/community.md).
Use `bench.cmd --no-open` to keep the result local.

## Comparing the two ZIPs

![One to four clients on the two releases with each pack](img/paired-v012-clients.svg)

The [paired runs](results/2026-12-31-n1x-v012) give the throughput, time to first token and
power draw for every run. See the [fixed-prompt check](results/2026-12-31-n1x-v012/solo.md)
for temperature-zero requests and [cold arrivals](results/2026-12-31-n1x-v012/arrivals.md)
for the pauses in three ongoing chats when the fourth sends a long message.

## Engine comparison

The [0.12 measurement record](results/2026-12-31-n1x-v012) covers two packs, two releases and
3,136 measured requests. Each pack ran in the same order, with the previous ZIP first and last and this
release in the middle twice. For each rate in the charts, both runs of this release count equally.
The [reference engines](results/2026-11-28-n1x-reference-engines) ran earlier on the same HP OmniBook X.
They had 96 GiB allocated to the GPU, compared with 80 GiB here, and used their own KV formats and draft settings.
See the [tables and power measurements](../README.md#results) for the differences.

![One request at a time on Qwen3.8-Flash-Next, by decode scenario](img/engines-v012-decode.svg)

Each bar shows the median output rate of 20 requests in that scenario, averaged over the two runs for this release.
The overview in the [README](../README.md#results) uses the preset weights for code, reasoning,
prose, JSON, file editing and summarization. Chat and math are shown individually.

![Aggregate Flash Next output rate at concurrency 1, 2, 3 and 4](img/engines-v012-concurrency.svg)

Each level uses 48 mixed requests. The concurrency-one workload has a different prompt mix and statistic
from the weighted single-stream measurement.

![Cold Flash Next input throughput at the five target depths](img/engines-v012-prefill.svg)

Read the [actual prompt lengths](results/2026-12-31-n1x-v012/fn-bb.md) before comparing target depths with
native tests. Each depth has eight cold prompts. The [A3B measurements](results/2026-12-31-n1x-v012/a3b-bb.md)
use the same preset. The [A3B chart](img/a3b-v012-overview-16k.svg) uses the chat scenario and the 16K target
for comparison with the surviving reference summaries.

Run the following from the checkout to check request counts and cache hits and rebuild all six SVGs.

```powershell
python benchmarks/results/2026-12-31-n1x-v012/report.py
```

[Measurement method](results/2026-12-31-n1x-v012/method.md) ·
[Earlier quantization results](results/2026-11-23-n1x-quantization) ·
[Previous release](results/2026-12-17-n1x-v080-2) · [Archive](results)

## Running it

1. Install BetterBench 0.6.1 with `pip install -e .` in a clone of its repository.
2. Start the server using the [setup guide](../docs/rtx-spark-setup.md). Stop other inference jobs.
3. From the project root, set the model, quant, build and memory split to match that process.
   For a source build at the current revision, run the following PowerShell commands.

   ```powershell
   $build = git rev-parse --short HEAD
   python -m betterbench.cli run --no-update-check --endpoint http://127.0.0.1:8080/v1 --model flash-next `
     --config benchmarks/betterbench-config.json --max-model-len 262144 `
     --note "engine=$build" --note quant=UD-IQ3_XXS --note 'hardware=RTX Spark N1X, 80 GiB GPU split' `
     --name n1x --out n1x.json
   ```

   This runs the suite continuously. The published comparison split the same workloads across 17 calls with
   cool-downs between them. Use the per-call commands and [thermal criteria](results/2026-12-31-n1x-v012/method.md)
   to repeat that protocol.
4. Measure the GPU during the test. In a separate terminal, start logging before the requests and stop with Ctrl+C.

   ```powershell
   nvidia-smi --query-gpu=timestamp,pstate,power.draw,power.limit,clocks.sm,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 -f n1x.gpu.csv
   ```

### The power state matters

Record the Windows power mode, cooling profile, GPU allocation and whether the laptop is on AC.
Even with identical settings, GPU clocks can fall partway through a long run. Report clock and P0 residency
alongside the rate and Watts. If the driver omits the power limit, say so.
[Earlier power measurements](results/2026-11-24-n1x-verified-default/power-method.md)

## Contributing a result

Add a directory under `results/` with the test date, machine, chip and installed memory in its name.
Include the BetterBench JSON, a GPU log and a [hardware report](TEMPLATE.md). Omit system hostnames and
user profile paths. Open a pull request or post the files in
[Benchmarks](https://github.com/SuperDistance/basalt-rtx-spark/discussions/categories/benchmarks).
