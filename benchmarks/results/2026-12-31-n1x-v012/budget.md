# How much RAM goes to a second copy of the experts?

These [four-run comparisons](method.md) use the same T binary on both sides. T1 and T2 pass
`--resident-budget-gib 1`. O1 and O2 omit the option, letting the engine size the copy on its own.
Change is automatic relative to the explicit 1 GiB budget. A smaller host copy can leave more room for
other applications. All GPU expert slots are occupied and no experts spill. One request runs at a time
with four slots provisioned. The HTTP trials with four active requests are [separate](serving.md).

The common command is below. Append the optional budget after `--kv int8` and then the pack's flags.

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8
```

## Flash Next

[Settings, measurements and power](budget-fn/runs.json). The command ends in `--max-context 262144 --max-running 4 --expert-cache 24576 --ple-io direct`.

| Metric | T1 | O1 | O2 | T2 | 1 GiB | Automatic | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host expert copy (MiB) | 1,023 | 0 | 0 | 1,023 | 1,023 | 0 | -100.0% |
| Free GPU memory (MiB) | 18,013 | 18,013 | 18,013 | 18,011 | 18,012 | 18,013 | +0.0% |
| conv output tok/s | 89.29 | 89.65 | 90.27 | 89.72 | 89.51 | 89.96 | +0.5% |
| conv ms/window | 31.852 | 31.725 | 31.507 | 31.700 | 31.776 | 31.616 | -0.5% |
| conv passes/s | 31.39 | 31.52 | 31.74 | 31.55 | 31.47 | 31.63 | +0.5% |
| struct output tok/s | 215.13 | 214.53 | 217.36 | 215.54 | 215.33 | 215.94 | +0.3% |
| struct ms/window | 80.019 | 80.243 | 79.196 | 79.867 | 79.943 | 79.720 | -0.3% |
| struct passes/s | 12.50 | 12.46 | 12.63 | 12.52 | 12.51 | 12.54 | +0.3% |
| prose output tok/s | 74.05 | 74.30 | 74.32 | 74.38 | 74.22 | 74.31 | +0.1% |
| prose ms/window | 28.954 | 28.858 | 28.849 | 28.828 | 28.891 | 28.854 | -0.1% |
| prose passes/s | 34.54 | 34.65 | 34.66 | 34.69 | 34.61 | 34.66 | +0.1% |
| 8,353 tokens, input tok/s | 2,411.4 | 2,388.6 | 2,375.7 | 2,417.0 | 2,414.2 | 2,382.2 | -1.3% |
| 8,353 tokens, first token (s) | 3.507 | 3.551 | 3.574 | 3.511 | 3.509 | 3.562 | +1.5% |
| 16,676 tokens, input tok/s | 2,588.6 | 2,569.5 | 2,604.0 | 2,595.1 | 2,591.9 | 2,586.7 | -0.2% |
| 16,676 tokens, first token (s) | 6.510 | 6.561 | 6.457 | 6.486 | 6.498 | 6.509 | +0.2% |
| 66,617 tokens, input tok/s | 2,641.5 | 2,669.8 | 2,683.1 | 2,676.6 | 2,659.1 | 2,676.5 | +0.7% |
| 66,617 tokens, first token (s) | 25.401 | 25.132 | 25.022 | 25.081 | 25.241 | 25.077 | -0.6% |
| GPU W | 54.02 | 55.17 | 55.50 | 55.64 | 54.83 | 55.34 | +0.9% |
| GPU MHz | 2,268 | 2,258 | 2,307 | 2,275 | 2,272 | 2,283 | +0.5% |
| Peak GPU °C | 83.8 | 84.7 | 80.5 | 82.4 | 83.1 | 82.6 | -0.6% |
| Busy P0 % | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | +0.0% |

## Qwen4-35B-A3B

[Settings, measurements and power](budget-a3b/runs.json). The command ends in `--max-context 262144 --max-running 4 --expert-cache 10240 --ple-io vram`.

| Metric | T1 | O1 | O2 | T2 | 1 GiB | Automatic | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host expert copy (MiB) | 1,023 | 0 | 0 | 1,023 | 1,023 | 0 | -100.0% |
| Free GPU memory (MiB) | 47,587 | 46,869 | 47,331 | 47,201 | 47,394 | 47,100 | -0.6% |
| conv output tok/s | 149.29 | 149.44 | 148.87 | 149.74 | 149.52 | 149.16 | -0.2% |
| conv ms/window | 17.742 | 17.726 | 17.793 | 17.690 | 17.716 | 17.759 | +0.2% |
| conv passes/s | 56.36 | 56.42 | 56.20 | 56.53 | 56.45 | 56.31 | -0.2% |
| struct output tok/s | 320.28 | 316.78 | 318.54 | 317.81 | 319.05 | 317.66 | -0.4% |
| struct ms/window | 22.988 | 23.242 | 23.113 | 23.166 | 23.077 | 23.178 | +0.4% |
| struct passes/s | 43.50 | 43.03 | 43.26 | 43.17 | 43.33 | 43.15 | -0.4% |
| prose output tok/s | 116.32 | 115.02 | 116.71 | 114.79 | 115.55 | 115.86 | +0.3% |
| prose ms/window | 16.424 | 16.610 | 16.369 | 16.644 | 16.534 | 16.490 | -0.3% |
| prose passes/s | 60.89 | 60.20 | 61.09 | 60.08 | 60.48 | 60.65 | +0.3% |
| 8,353 tokens, input tok/s | 7,642.3 | 7,684.4 | 7,843.2 | 7,712.8 | 7,677.6 | 7,763.8 | +1.1% |
| 8,353 tokens, first token (s) | 1.161 | 1.169 | 1.135 | 1.146 | 1.154 | 1.152 | -0.1% |
| 16,676 tokens, input tok/s | 7,929.6 | 7,829.1 | 7,866.0 | 7,888.4 | 7,909.0 | 7,847.6 | -0.8% |
| 16,676 tokens, first token (s) | 2.170 | 2.207 | 2.189 | 2.188 | 2.179 | 2.198 | +0.9% |
| 66,617 tokens, input tok/s | 7,567.5 | 7,580.4 | 7,590.8 | 7,544.4 | 7,556.0 | 7,585.6 | +0.4% |
| 66,617 tokens, first token (s) | 8.989 | 8.987 | 8.960 | 9.016 | 9.002 | 8.974 | -0.3% |
| GPU W | 51.40 | 52.54 | 52.13 | 53.10 | 52.25 | 52.33 | +0.2% |
| GPU MHz | 2,275 | 2,262 | 2,268 | 2,268 | 2,272 | 2,265 | -0.3% |
| Peak GPU °C | 83.3 | 83.0 | 83.0 | 83.5 | 83.4 | 83.0 | -0.5% |
| Busy P0 % | 100.00 | 98.04 | 100.00 | 100.00 | 100.00 | 99.02 | -1.0% |
