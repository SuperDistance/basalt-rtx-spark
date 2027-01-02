# Native throughput and latency

[Builds and fixed settings](method.md) · [HTTP results](serving.md) · [Window timings](windows.md)

Values appear in run order. The last column compares the two means. Lower first-token times and
shorter verifier windows are better. A window can produce multiple tokens. Use tokens per second
alongside passes per second and the accepted draft counts. Power covers busy samples for the full process.

## Flash Next against the previous ZIP

[Raw output, settings and power](native-fn-T/runs.json) for `Qwen3.8-FN-UD-IQ3_XXS.basalt`. 24,576 GPU expert slots, zero spill, 1 GiB resident budget, `--ple-io direct`.

| Measurement | 0.8 1 | New 1 | New 2 | 0.8 2 | 0.8 mean | New mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation tok/s | 89.22 | 78.43 | 79.90 | 88.74 | 88.98 | 79.17 | -11.0% |
| Conversation ms/window | 31.877 | 36.264 | 35.594 | 32.051 | 31.964 | 35.929 | +12.4% |
| Conversation passes/s | 31.37 | 27.58 | 28.09 | 31.20 | 31.29 | 27.84 | -11.0% |
| Conversation tokens/window | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | +0.0% |
| Structured tok/s | 153.94 | 151.24 | 148.90 | 153.38 | 153.66 | 150.07 | -2.3% |
| Structured ms/window | 48.368 | 49.182 | 49.954 | 48.545 | 48.457 | 49.568 | +2.3% |
| Structured passes/s | 20.67 | 20.33 | 20.02 | 20.60 | 20.64 | 20.18 | -2.2% |
| Structured tokens/window | 7.446 | 7.442 | 7.442 | 7.446 | 7.446 | 7.442 | -0.0% |
| Prose tok/s | 73.84 | 70.17 | 71.29 | 73.95 | 73.89 | 70.73 | -4.3% |
| Prose ms/window | 29.037 | 30.555 | 30.075 | 28.997 | 29.017 | 30.315 | +4.5% |
| Prose passes/s | 34.44 | 32.73 | 33.25 | 34.49 | 34.46 | 32.99 | -4.3% |
| Prose tokens/window | 2.151 | 2.151 | 2.151 | 2.151 | 2.151 | 2.151 | +0.0% |
| 8,353 input tok/s | 2,303.0 | 2,354.9 | 2,359.6 | 2,246.6 | 2,274.8 | 2,357.3 | +3.6% |
| 8,353 first token (s) | 3.670 | 3.593 | 3.584 | 3.772 | 3.721 | 3.589 | -3.6% |
| 16,676 input tok/s | 2,544.8 | 2,536.7 | 2,511.4 | 2,515.2 | 2,530.0 | 2,524.1 | -0.2% |
| 16,676 first token (s) | 6.596 | 6.636 | 6.690 | 6.689 | 6.642 | 6.663 | +0.3% |
| 66,617 input tok/s | 2,621.7 | 2,631.1 | 2,599.2 | 2,621.8 | 2,621.7 | 2,615.1 | -0.3% |
| 66,617 first token (s) | 25.532 | 25.494 | 25.779 | 25.533 | 25.533 | 25.636 | +0.4% |
| Busy GPU W | 54.65 | 50.97 | 50.96 | 53.01 | 53.83 | 50.96 | -5.3% |
| Busy clock MHz | 2,346 | 2,301 | 2,249 | 2,307 | 2,326 | 2,275 | -2.2% |
| Core, GPU and NPU W | 60.00 | 60.32 | 58.83 | 58.27 | 59.13 | 59.58 | +0.7% |
| Peak GPU °C | 81.8 | 77.9 | 87.3 | 80.5 | 81.2 | 82.6 | +1.8% |
| Busy CPU core W | 3.74 | 7.33 | 6.45 | 3.62 | 3.68 | 6.89 | +87.3% |
| Busy P0 share (%) | 100.0 | 100.0 | 91.9 | 99.2 | 99.6 | 95.9 | -3.7% |
| Peak GPU MiB | 64,887 | 64,732 | 64,723 | 64,888 | 64,888 | 64,728 | -0.2% |

| Output | 0.8 1 | New 1 | New 2 | 0.8 2 |
| --- | ---: | ---: | ---: | ---: |
| conv tokens / windows | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 |
| conv accepted / offered | 769 / 1,105 | 769 / 1,100 | 769 / 1,100 | 769 / 1,105 |
| struct tokens / windows | 7,230 / 971 | 7,230 / 972 | 7,230 / 972 | 7,230 / 971 |
| struct accepted / offered | 6,259 / 6,466 | 6,262 / 6,645 | 6,262 / 6,645 | 6,259 / 6,466 |
| prose tokens / windows | 1,175 / 548 | 1,175 / 548 | 1,175 / 548 | 1,175 / 548 |
| prose accepted / offered | 631 / 1,021 | 631 / 1,009 | 631 / 1,009 | 631 / 1,021 |

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8 --max-context 67584 --expert-cache 24576 --resident-budget-gib 1 --ple-io direct
```

## A3B against the previous ZIP

[Raw output, settings and power](native-a3b-T/runs.json) for `Qwen4-35B-A3B-NVFP4.basalt`. 10,240 GPU expert slots, zero spill, 1 GiB resident budget, `--ple-io vram`.

| Measurement | 0.8 1 | New 1 | New 2 | 0.8 2 | 0.8 mean | New mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation tok/s | 125.66 | 149.04 | 150.05 | 124.38 | 125.02 | 149.55 | +19.6% |
| Conversation ms/window | 21.188 | 17.773 | 17.653 | 21.405 | 21.296 | 17.713 | -16.8% |
| Conversation passes/s | 47.20 | 56.27 | 56.65 | 46.72 | 46.96 | 56.46 | +20.2% |
| Conversation tokens/window | 2.668 | 2.654 | 2.654 | 2.668 | 2.668 | 2.654 | -0.5% |
| Structured tok/s | 281.52 | 318.24 | 317.22 | 284.71 | 283.11 | 317.73 | +12.2% |
| Structured ms/window | 25.889 | 23.135 | 23.210 | 25.599 | 25.744 | 23.172 | -10.0% |
| Structured passes/s | 38.63 | 43.22 | 43.09 | 39.06 | 38.84 | 43.15 | +11.1% |
| Structured tokens/window | 7.290 | 7.365 | 7.365 | 7.290 | 7.290 | 7.365 | +1.0% |
| Prose tok/s | 93.99 | 115.48 | 115.25 | 94.36 | 94.17 | 115.37 | +22.5% |
| Prose ms/window | 20.282 | 16.543 | 16.577 | 20.203 | 20.242 | 16.560 | -18.2% |
| Prose passes/s | 49.30 | 60.45 | 60.33 | 49.50 | 49.40 | 60.39 | +22.2% |
| Prose tokens/window | 1.911 | 1.915 | 1.915 | 1.911 | 1.911 | 1.915 | +0.2% |
| 8,353 input tok/s | 7,263.5 | 7,727.1 | 7,857.9 | 7,484.8 | 7,374.1 | 7,792.5 | +5.7% |
| 8,353 first token (s) | 1.218 | 1.168 | 1.134 | 1.192 | 1.205 | 1.151 | -4.4% |
| 16,676 input tok/s | 7,339.8 | 7,907.1 | 7,929.6 | 7,382.0 | 7,360.9 | 7,918.3 | +7.6% |
| 16,676 first token (s) | 2.345 | 2.177 | 2.167 | 2.325 | 2.335 | 2.172 | -7.0% |
| 66,617 input tok/s | 6,850.8 | 7,582.2 | 7,560.7 | 6,939.3 | 6,895.0 | 7,571.4 | +9.8% |
| 66,617 first token (s) | 9.881 | 8.957 | 8.976 | 9.746 | 9.813 | 8.967 | -8.6% |
| Busy GPU W | 49.46 | 51.20 | 52.30 | 47.97 | 48.71 | 51.75 | +6.2% |
| Busy clock MHz | 2,320 | 2,262 | 2,262 | 2,320 | 2,320 | 2,262 | -2.5% |
| Core, GPU and NPU W | 57.51 | 58.43 | 59.49 | 60.61 | 59.06 | 58.96 | -0.2% |
| Peak GPU °C | 84.6 | 80.0 | 81.2 | 79.6 | 82.1 | 80.6 | -1.8% |
| Busy CPU core W | 5.49 | 5.28 | 4.75 | 10.46 | 7.97 | 5.02 | -37.1% |
| Busy P0 share (%) | 98.4 | 98.1 | 100.0 | 98.2 | 98.3 | 99.1 | +0.7% |
| Peak GPU MiB | 35,491 | 35,313 | 35,322 | 35,498 | 35,494 | 35,318 | -0.5% |

| Output | 0.8 1 | New 1 | New 2 | 0.8 2 |
| --- | ---: | ---: | ---: | ---: |
| conv tokens / windows | 1,041 / 391 | 1,041 / 393 | 1,041 / 393 | 1,041 / 391 |
| conv accepted / offered | 652 / 1,095 | 650 / 1,096 | 650 / 1,096 | 652 / 1,095 |
| struct tokens / windows | 7,230 / 992 | 7,230 / 982 | 7,230 / 982 | 7,230 / 992 |
| struct accepted / offered | 6,240 / 6,784 | 6,250 / 6,731 | 6,250 / 6,731 | 6,240 / 6,784 |
| prose tokens / windows | 875 / 459 | 875 / 458 | 875 / 458 | 875 / 459 |
| prose accepted / offered | 418 / 853 | 419 / 855 | 419 / 855 | 418 / 853 |

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8 --max-context 67584 --expert-cache 10240 --resident-budget-gib 1 --ple-io vram
```

## Flash Next against the upstream tag

[Raw output, settings and power](tag-fn-T/runs.json) for `Qwen3.8-FN-UD-IQ3_XXS.basalt`. 24,576 GPU expert slots, zero spill, 1 GiB resident budget, `--ple-io direct`.

| Measurement | Stock 1 | New 1 | New 2 | Stock 2 | Stock mean | New mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation tok/s | 88.20 | 89.56 | 89.53 | 89.35 | 88.78 | 89.54 | +0.9% |
| Conversation ms/window | 32.245 | 31.757 | 31.769 | 31.832 | 32.038 | 31.763 | -0.9% |
| Conversation passes/s | 31.01 | 31.49 | 31.48 | 31.41 | 31.21 | 31.48 | +0.9% |
| Conversation tokens/window | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | +0.0% |
| Structured tok/s | 151.30 | 152.78 | 153.59 | 152.33 | 151.81 | 153.18 | +0.9% |
| Structured ms/window | 49.113 | 48.686 | 48.431 | 48.781 | 48.947 | 48.559 | -0.8% |
| Structured passes/s | 20.36 | 20.54 | 20.65 | 20.50 | 20.43 | 20.59 | +0.8% |
| Structured tokens/window | 7.435 | 7.442 | 7.442 | 7.435 | 7.435 | 7.442 | +0.1% |
| Prose tok/s | 73.77 | 74.30 | 74.25 | 74.16 | 73.96 | 74.28 | +0.4% |
| Prose ms/window | 29.013 | 28.857 | 28.877 | 28.860 | 28.937 | 28.867 | -0.2% |
| Prose passes/s | 34.47 | 34.65 | 34.63 | 34.65 | 34.56 | 34.64 | +0.2% |
| Prose tokens/window | 2.148 | 2.151 | 2.151 | 2.148 | 2.148 | 2.151 | +0.2% |
| 8,353 input tok/s | 1,897.1 | 2,314.5 | 2,364.3 | 2,070.1 | 1,983.6 | 2,339.4 | +17.9% |
| 8,353 first token (s) | 4.443 | 3.649 | 3.573 | 4.078 | 4.261 | 3.611 | -15.2% |
| 16,676 input tok/s | 2,291.6 | 2,541.3 | 2,585.8 | 2,295.1 | 2,293.3 | 2,563.6 | +11.8% |
| 16,676 first token (s) | 7.333 | 6.610 | 6.517 | 7.333 | 7.333 | 6.563 | -10.5% |
| 66,617 input tok/s | 2,355.0 | 2,660.5 | 2,667.8 | 2,368.7 | 2,361.8 | 2,664.2 | +12.8% |
| 66,617 first token (s) | 28.451 | 25.196 | 25.142 | 28.300 | 28.375 | 25.169 | -11.3% |
| Busy GPU W | 46.74 | 52.88 | 54.27 | 54.04 | 50.39 | 53.58 | +6.3% |
| Busy clock MHz | 2,187 | 2,278 | 2,340 | 2,307 | 2,247 | 2,309 | +2.8% |
| Core, GPU and NPU W | 52.56 | 57.57 | 59.69 | 58.41 | 55.49 | 58.63 | +5.7% |
| Peak GPU °C | 78.4 | 81.0 | 81.4 | 85.0 | 81.7 | 81.2 | -0.7% |
| Busy CPU core W | 3.72 | 3.38 | 3.26 | 3.69 | 3.71 | 3.32 | -10.5% |
| Busy P0 share (%) | 99.2 | 100.0 | 100.0 | 100.0 | 99.6 | 100.0 | +0.4% |
| Peak GPU MiB | 59,313 | 64,737 | 64,729 | 59,318 | 59,316 | 64,733 | +9.1% |

| Output | Stock 1 | New 1 | New 2 | Stock 2 |
| --- | ---: | ---: | ---: | ---: |
| conv tokens / windows | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 |
| conv accepted / offered | 769 / 1,100 | 769 / 1,100 | 769 / 1,100 | 769 / 1,100 |
| struct tokens / windows | 7,230 / 973 | 7,230 / 972 | 7,230 / 972 | 7,230 / 973 |
| struct accepted / offered | 6,261 / 6,686 | 6,262 / 6,645 | 6,262 / 6,645 | 6,261 / 6,686 |
| prose tokens / windows | 1,175 / 549 | 1,175 / 548 | 1,175 / 548 | 1,175 / 549 |
| prose accepted / offered | 630 / 1,011 | 631 / 1,009 | 631 / 1,009 | 630 / 1,011 |

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8 --max-context 67584 --expert-cache 24576 --resident-budget-gib 1 --ple-io direct --adapt-swaps 0
```

## A3B against the upstream tag

[Raw output, settings and power](tag-a3b-T/runs.json) for `Qwen4-35B-A3B-NVFP4.basalt`. 10,240 GPU expert slots, zero spill, 1 GiB resident budget, `--ple-io direct`.

| Measurement | Stock 1 | New 1 | New 2 | Stock 2 | Stock mean | New mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation tok/s | 148.73 | 149.23 | 148.02 | 148.38 | 148.56 | 148.62 | +0.0% |
| Conversation ms/window | 17.810 | 17.750 | 17.895 | 17.851 | 17.831 | 17.823 | -0.0% |
| Conversation passes/s | 56.15 | 56.34 | 55.88 | 56.02 | 56.08 | 56.11 | +0.0% |
| Conversation tokens/window | 2.654 | 2.654 | 2.654 | 2.654 | 2.654 | 2.654 | +0.0% |
| Structured tok/s | 323.36 | 318.88 | 317.63 | 319.84 | 321.60 | 318.26 | -1.0% |
| Structured ms/window | 22.769 | 23.089 | 23.179 | 23.020 | 22.894 | 23.134 | +1.0% |
| Structured passes/s | 43.92 | 43.31 | 43.14 | 43.44 | 43.68 | 43.23 | -1.0% |
| Structured tokens/window | 7.365 | 7.365 | 7.365 | 7.365 | 7.365 | 7.365 | +0.0% |
| Prose tok/s | 116.52 | 116.81 | 114.32 | 113.49 | 115.00 | 115.56 | +0.5% |
| Prose ms/window | 16.396 | 16.355 | 16.712 | 16.834 | 16.615 | 16.534 | -0.5% |
| Prose passes/s | 60.99 | 61.14 | 59.84 | 59.40 | 60.20 | 60.49 | +0.5% |
| Prose tokens/window | 1.915 | 1.915 | 1.915 | 1.915 | 1.915 | 1.915 | +0.0% |
| 8,353 input tok/s | 5,756.7 | 6,551.4 | 6,178.2 | 5,330.6 | 5,543.6 | 6,364.8 | +14.8% |
| 8,353 first token (s) | 1.513 | 1.354 | 1.411 | 1.637 | 1.575 | 1.382 | -12.3% |
| 16,676 input tok/s | 7,825.4 | 7,770.7 | 8,166.5 | 8,005.8 | 7,915.6 | 7,968.6 | +0.7% |
| 16,676 first token (s) | 2.194 | 2.238 | 2.105 | 2.157 | 2.175 | 2.171 | -0.2% |
| 66,617 input tok/s | 7,623.8 | 7,528.2 | 7,654.5 | 7,543.5 | 7,583.7 | 7,591.3 | +0.1% |
| 66,617 first token (s) | 8.890 | 9.026 | 8.865 | 9.010 | 8.950 | 8.946 | -0.0% |
| Busy GPU W | 50.19 | 52.19 | 52.69 | 52.60 | 51.39 | 52.44 | +2.0% |
| Busy clock MHz | 2,346 | 2,262 | 2,275 | 2,281 | 2,314 | 2,268 | -1.9% |
| Core, GPU and NPU W | 57.22 | 58.52 | 59.45 | 60.28 | 58.75 | 58.98 | +0.4% |
| Peak GPU °C | 77.4 | 85.8 | 79.2 | 83.7 | 80.5 | 82.5 | +2.4% |
| Busy CPU core W | 5.38 | 5.18 | 5.58 | 5.60 | 5.49 | 5.38 | -2.0% |
| Busy P0 share (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0% |
| Peak GPU MiB | 24,270 | 24,258 | 24,251 | 24,264 | 24,267 | 24,254 | -0.1% |

| Output | Stock 1 | New 1 | New 2 | Stock 2 |
| --- | ---: | ---: | ---: | ---: |
| conv tokens / windows | 1,041 / 393 | 1,041 / 393 | 1,041 / 393 | 1,041 / 393 |
| conv accepted / offered | 650 / 1,096 | 650 / 1,096 | 650 / 1,096 | 650 / 1,096 |
| struct tokens / windows | 7,230 / 982 | 7,230 / 982 | 7,230 / 982 | 7,230 / 982 |
| struct accepted / offered | 6,250 / 6,747 | 6,250 / 6,731 | 6,250 / 6,731 | 6,250 / 6,747 |
| prose tokens / windows | 875 / 458 | 875 / 458 | 875 / 458 | 875 / 458 |
| prose accepted / offered | 419 / 853 | 419 / 855 | 419 / 855 | 419 / 853 |

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8 --max-context 67584 --expert-cache 10240 --resident-budget-gib 1 --ple-io direct --adapt-swaps 0
```

## Flash Next in reverse order

The two new runs in the original test drew more CPU power than either baseline run.
To check how much the result varies, we repeated all six tests with the same pack and settings,
with 0.12 first and last. The last column still compares 0.12 with 0.8. The first run of this
repeat spent 83% of the busy samples in P0. Both of its 0.8 runs and the other 0.12 run reached 100%.
The [window timings](windows.md) show why a single four-run result can be misleading here.

[Raw output, settings and power](repeat-fn-T/runs.json) for `Qwen3.8-FN-UD-IQ3_XXS.basalt`. 24,576 GPU expert slots, zero spill, 1 GiB resident budget, `--ple-io direct`.

| Measurement | New 1 | 0.8 1 | 0.8 2 | New 2 | 0.8 mean | New mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation tok/s | 85.66 | 86.91 | 89.38 | 90.08 | 88.15 | 87.87 | -0.3% |
| Conversation ms/window | 33.203 | 32.725 | 31.819 | 31.575 | 32.272 | 32.389 | +0.4% |
| Conversation passes/s | 30.12 | 30.56 | 31.43 | 31.67 | 30.99 | 30.89 | -0.3% |
| Conversation tokens/window | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | 2.844 | +0.0% |
| Structured tok/s | 148.41 | 150.62 | 152.95 | 153.62 | 151.79 | 151.02 | -0.5% |
| Structured ms/window | 50.120 | 49.435 | 48.682 | 48.419 | 49.059 | 49.269 | +0.4% |
| Structured passes/s | 19.95 | 20.23 | 20.54 | 20.65 | 20.38 | 20.30 | -0.4% |
| Structured tokens/window | 7.442 | 7.446 | 7.446 | 7.442 | 7.446 | 7.442 | -0.0% |
| Prose tok/s | 72.58 | 73.73 | 74.02 | 74.55 | 73.88 | 73.57 | -0.4% |
| Prose ms/window | 29.542 | 29.081 | 28.967 | 28.761 | 29.024 | 29.151 | +0.4% |
| Prose passes/s | 33.85 | 34.39 | 34.52 | 34.77 | 34.45 | 34.31 | -0.4% |
| Prose tokens/window | 2.151 | 2.151 | 2.151 | 2.151 | 2.151 | 2.151 | +0.0% |
| 8,353 input tok/s | 2,286.0 | 2,303.6 | 2,297.3 | 2,386.6 | 2,300.5 | 2,336.3 | +1.6% |
| 8,353 first token (s) | 3.699 | 3.681 | 3.688 | 3.554 | 3.685 | 3.626 | -1.6% |
| 16,676 input tok/s | 2,471.2 | 2,556.9 | 2,548.7 | 2,562.4 | 2,552.8 | 2,516.8 | -1.4% |
| 16,676 first token (s) | 6.809 | 6.573 | 6.586 | 6.567 | 6.579 | 6.688 | +1.7% |
| 66,617 input tok/s | 2,503.1 | 2,630.1 | 2,622.0 | 2,669.9 | 2,626.0 | 2,586.5 | -1.5% |
| 66,617 first token (s) | 26.783 | 25.458 | 25.525 | 25.123 | 25.491 | 25.953 | +1.8% |
| Busy GPU W | 42.55 | 50.73 | 52.99 | 53.58 | 51.86 | 48.07 | -7.3% |
| Busy clock MHz | 2,132 | 2,242 | 2,284 | 2,307 | 2,263 | 2,220 | -1.9% |
| Core, GPU and NPU W | 48.13 | 56.01 | 58.62 | 59.70 | 57.31 | 53.92 | -5.9% |
| Peak GPU °C | 76.4 | 80.7 | 85.2 | 80.0 | 83.0 | 78.2 | -5.8% |
| Busy CPU core W | 4.43 | 4.33 | 4.01 | 4.07 | 4.17 | 4.25 | +1.9% |
| Busy P0 share (%) | 83.3 | 100.0 | 100.0 | 100.0 | 100.0 | 91.7 | -8.3% |
| Peak GPU MiB | 64,739 | 64,883 | 64,889 | 64,734 | 64,886 | 64,736 | -0.2% |

| Output | New 1 | 0.8 1 | 0.8 2 | New 2 |
| --- | ---: | ---: | ---: | ---: |
| conv tokens / windows | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 | 1,186 / 417 |
| conv accepted / offered | 769 / 1,100 | 769 / 1,105 | 769 / 1,105 | 769 / 1,100 |
| struct tokens / windows | 7,230 / 972 | 7,230 / 971 | 7,230 / 971 | 7,230 / 972 |
| struct accepted / offered | 6,262 / 6,645 | 6,259 / 6,466 | 6,259 / 6,466 | 6,262 / 6,645 |
| prose tokens / windows | 1,175 / 548 | 1,175 / 548 | 1,175 / 548 | 1,175 / 548 |
| prose accepted / offered | 631 / 1,009 | 631 / 1,021 | 631 / 1,021 | 631 / 1,009 |

```text
basalt-bench --model PACK --engine ENGINE --gpu 0 --fixtures data/bench --logs RUN -o json -t conv,struct,prose -p 8192,16384,65536 --seed 1 --spec 8 -- --kv int8 --max-context 67584 --expert-cache 24576 --resident-budget-gib 1 --ple-io direct
```
