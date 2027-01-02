## Flash Next UD-IQ3_XXS

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted output tok/s | 99.10 | 97.05 | 97.77 | 99.34 | 99.22 | 97.41 | -1.8% |
| Short TTFT (ms) | 383.3 | 385.2 | 385.7 | 382.5 | 382.9 | 385.4 | +0.7% |
| C1 mixed tok/s | 89.33 | 86.93 | 86.59 | 89.02 | 89.17 | 86.76 | -2.7% |
| C1 TTFT (ms) | 383.2 | 380.2 | 380.6 | 382.1 | 382.6 | 380.4 | -0.6% |
| C2 mixed tok/s | 106.81 | 106.60 | 106.46 | 107.20 | 107.01 | 106.53 | -0.4% |
| C2 TTFT (ms) | 437.9 | 438.0 | 441.6 | 441.0 | 439.5 | 439.8 | +0.1% |
| C3 mixed tok/s | 120.43 | 118.57 | 115.66 | 119.73 | 120.08 | 117.12 | -2.5% |
| C3 TTFT (ms) | 475.5 | 473.3 | 483.5 | 489.7 | 482.6 | 478.4 | -0.9% |
| C4 mixed tok/s | 128.01 | 123.16 | 122.32 | 128.55 | 128.28 | 122.74 | -4.3% |
| C4 TTFT (ms) | 514.1 | 521.6 | 531.0 | 531.4 | 522.7 | 526.3 | +0.7% |
| Busy GPU W, decode | 53.1 | 52.6 | 52.9 | 53.4 | 53.3 | 52.8 | -0.9% |
| Busy GPU W, prefill | 58.0 | 58.0 | 57.9 | 57.5 | 57.8 | 57.9 | +0.3% |
| Busy GPU W, C4 | 51.4 | 53.3 | 50.8 | 53.7 | 52.5 | 52.0 | -1.0% |

### Time to first token at the 95th percentile and the longest waits

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short p95 (ms) | 415.6 | 413.5 | 422.0 | 411.8 | 413.7 | 417.8 | +1.0% |
| C1 mixed p95 (ms) | 409.8 | 460.5 | 453.5 | 398.1 | 403.9 | 457.0 | +13.1% |
| C2 mixed p95 (ms) | 535.1 | 516.0 | 644.5 | 634.7 | 584.9 | 580.3 | -0.8% |
| C3 mixed p95 (ms) | 940.1 | 1,167.0 | 837.3 | 783.0 | 861.5 | 1,002.1 | +16.3% |
| C4 mixed p95 (ms) | 1,040.9 | 1,277.1 | 1,433.9 | 1,164.6 | 1,102.7 | 1,355.5 | +22.9% |
| C4 mean TTFT (ms) | 587.8 | 598.4 | 638.6 | 628.8 | 608.3 | 618.5 | +1.7% |
| C4 maximum TTFT (ms) | 1,512.4 | 1,525.3 | 1,534.4 | 1,504.5 | 1,508.5 | 1,529.9 | +1.4% |

With four clients, 9 of 96 requests on 0.8 and 7 of 96 on 0.12 waited longer than a second.
Short uses 160 requests. Each concurrency level uses 48. The last few requests in the sorted sample
can move the 95th percentile substantially. See [how the runs were measured](method.md).

### Single-stream output by scenario

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 93.03 | 84.58 | 90.45 | 90.40 | 91.72 | 87.52 | -4.6% |
| code | 101.76 | 101.79 | 100.04 | 101.12 | 101.44 | 100.91 | -0.5% |
| file_edit | 110.27 | 108.09 | 114.68 | 111.16 | 110.72 | 111.38 | +0.6% |
| json | 121.46 | 115.98 | 120.45 | 119.03 | 120.24 | 118.22 | -1.7% |
| math | 108.10 | 109.23 | 107.16 | 110.50 | 109.30 | 108.20 | -1.0% |
| prose | 80.23 | 79.06 | 77.57 | 82.95 | 81.59 | 78.32 | -4.0% |
| reasoning | 85.99 | 84.24 | 85.00 | 87.29 | 86.64 | 84.62 | -2.3% |
| summarization | 100.96 | 95.96 | 95.91 | 101.37 | 101.17 | 95.93 | -5.2% |

### Cold prompt reads

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K target, input tok/s | 1,810.1 | 1,807.3 | 1,830.5 | 1,832.1 | 1,821.1 | 1,818.9 | -0.1% |
| 2K target, first token (s) | 0.858 | 0.866 | 0.859 | 0.856 | 0.857 | 0.862 | +0.6% |
| 8K target, input tok/s | 2,377.5 | 2,398.2 | 2,452.0 | 2,405.6 | 2,391.6 | 2,425.1 | +1.4% |
| 8K target, first token (s) | 2.516 | 2.490 | 2.433 | 2.493 | 2.504 | 2.461 | -1.7% |
| 16K target, input tok/s | 2,535.3 | 2,548.9 | 2,529.6 | 2,494.9 | 2,515.1 | 2,539.2 | +1.0% |
| 16K target, first token (s) | 4.701 | 4.635 | 4.672 | 4.742 | 4.721 | 4.653 | -1.4% |
| 32K target, input tok/s | 2,604.7 | 2,611.7 | 2,637.6 | 2,602.9 | 2,603.8 | 2,624.6 | +0.8% |
| 32K target, first token (s) | 9.064 | 9.037 | 8.950 | 9.060 | 9.062 | 8.993 | -0.8% |
| 64K target, input tok/s | 2,630.8 | 2,661.4 | 2,653.7 | 2,648.6 | 2,639.7 | 2,657.5 | +0.7% |
| 64K target, first token (s) | 17.890 | 17.748 | 17.745 | 17.797 | 17.843 | 17.747 | -0.5% |

### Median input length at each target

| Leg | 2K | 8K | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01-A1 | 1,560.5 | 5,965.0 | 11,866.0 | 23,596.5 | 47,135.5 |
| 02-T1 | 1,546.5 | 5,967.5 | 11,839.0 | 23,591.5 | 47,163.5 |
| 03-T2 | 1,563.0 | 5,941.0 | 11,820.0 | 23,580.0 | 47,107.0 |
| 04-A2 | 1,560.5 | 5,977.0 | 11,852.0 | 23,610.5 | 47,065.5 |

### Server records and power samples

| Results | Ready (s) | Calls | W range | MHz | P0 % | Min P0 % | Hottest start (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [01-A1](bb-fn/01-A1/results.json) · [counters](bb-fn/01-A1/run.json) · [power](bb-fn/01-A1/power.json) | 32.5 | 17 | 50.8–60.0 | 2,350 | 99.5 | 96.3 | 54.7 |
| [02-T1](bb-fn/02-T1/results.json) · [counters](bb-fn/02-T1/run.json) · [power](bb-fn/02-T1/power.json) | 32.1 | 17 | 50.2–60.0 | 2,346 | 99.4 | 96.2 | 55.2 |
| [03-T2](bb-fn/03-T2/results.json) · [counters](bb-fn/03-T2/run.json) · [power](bb-fn/03-T2/power.json) | 32.0 | 17 | 49.7–60.5 | 2,336 | 99.7 | 90.0 | 52.6 |
| [04-A2](bb-fn/04-A2/results.json) · [counters](bb-fn/04-A2/run.json) · [power](bb-fn/04-A2/power.json) | 31.9 | 17 | 51.1–61.6 | 2,353 | 98.9 | 93.3 | 54.1 |

Every retained call met both the initial temperature and P0 targets.
