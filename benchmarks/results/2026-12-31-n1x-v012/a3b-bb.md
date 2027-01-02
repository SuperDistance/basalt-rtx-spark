## Qwen4-35B-A3B NVFP4

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted output tok/s | 153.45 | 184.39 | 184.46 | 149.73 | 151.59 | 184.43 | +21.7% |
| Short TTFT (ms) | 151.0 | 215.2 | 216.6 | 151.1 | 151.1 | 215.9 | +42.9% |
| C1 mixed tok/s | 139.16 | 162.12 | 163.10 | 135.24 | 137.20 | 162.61 | +18.5% |
| C1 TTFT (ms) | 158.4 | 212.1 | 218.3 | 150.7 | 154.6 | 215.2 | +39.2% |
| C2 mixed tok/s | 211.57 | 211.33 | 212.00 | 208.95 | 210.26 | 211.66 | +0.7% |
| C2 TTFT (ms) | 198.6 | 243.6 | 246.6 | 197.3 | 197.9 | 245.1 | +23.8% |
| C3 mixed tok/s | 247.14 | 249.72 | 249.87 | 252.36 | 249.75 | 249.79 | +0.0% |
| C3 TTFT (ms) | 222.7 | 272.5 | 279.6 | 218.8 | 220.7 | 276.1 | +25.1% |
| C4 mixed tok/s | 272.75 | 282.92 | 277.28 | 276.01 | 274.38 | 280.10 | +2.1% |
| C4 TTFT (ms) | 240.6 | 297.3 | 288.5 | 246.6 | 243.6 | 292.9 | +20.2% |
| Busy GPU W, decode | 48.5 | 48.2 | 48.1 | 48.3 | 48.4 | 48.1 | -0.6% |
| Busy GPU W, prefill | 59.1 | 59.6 | 60.1 | 59.6 | 59.4 | 59.8 | +0.8% |
| Busy GPU W, C4 | 52.2 | 50.2 | 50.0 | 51.9 | 52.0 | 50.1 | -3.7% |

### Time to first token at the 95th percentile and the longest waits

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short p95 (ms) | 228.0 | 239.0 | 236.8 | 216.4 | 222.2 | 237.9 | +7.1% |
| C1 mixed p95 (ms) | 236.9 | 258.1 | 264.0 | 236.5 | 236.7 | 261.0 | +10.3% |
| C2 mixed p95 (ms) | 279.3 | 362.4 | 365.0 | 298.4 | 288.9 | 363.7 | +25.9% |
| C3 mixed p95 (ms) | 326.7 | 492.9 | 488.8 | 465.8 | 396.3 | 490.9 | +23.9% |
| C4 mixed p95 (ms) | 574.0 | 660.6 | 627.4 | 576.7 | 575.3 | 644.0 | +11.9% |
| C4 mean TTFT (ms) | 281.2 | 352.5 | 342.6 | 280.6 | 280.9 | 347.6 | +23.7% |
| C4 maximum TTFT (ms) | 628.1 | 661.7 | 628.5 | 577.7 | 602.9 | 645.1 | +7.0% |

With four clients, 0 of 96 requests on 0.8 and 0 of 96 on 0.12 waited longer than a second.
Short uses 160 requests. Each concurrency level uses 48. The last few requests in the sorted sample
can move the 95th percentile substantially. See [how the runs were measured](method.md).

### Single-stream output by scenario

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 122.41 | 158.31 | 155.00 | 136.79 | 129.60 | 156.66 | +20.9% |
| code | 171.23 | 197.57 | 196.39 | 166.73 | 168.98 | 196.98 | +16.6% |
| file_edit | 170.91 | 196.07 | 202.01 | 160.49 | 165.70 | 199.04 | +20.1% |
| json | 196.83 | 252.39 | 257.25 | 193.64 | 195.24 | 254.82 | +30.5% |
| math | 212.98 | 245.47 | 237.80 | 212.22 | 212.60 | 241.64 | +13.7% |
| prose | 100.80 | 126.74 | 124.50 | 101.25 | 101.02 | 125.62 | +24.4% |
| reasoning | 125.03 | 151.64 | 150.22 | 122.95 | 123.99 | 150.93 | +21.7% |
| summarization | 153.35 | 183.13 | 180.42 | 148.38 | 150.86 | 181.78 | +20.5% |

### Cold prompt reads

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | 0.12 mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K target, input tok/s | 5,933.3 | 4,683.0 | 4,850.3 | 5,903.3 | 5,918.3 | 4,766.6 | -19.5% |
| 2K target, first token (s) | 0.258 | 0.321 | 0.316 | 0.257 | 0.257 | 0.319 | +23.7% |
| 8K target, input tok/s | 7,110.3 | 7,276.8 | 7,165.9 | 7,201.3 | 7,155.8 | 7,221.3 | +0.9% |
| 8K target, first token (s) | 0.839 | 0.815 | 0.829 | 0.831 | 0.835 | 0.822 | -1.5% |
| 16K target, input tok/s | 7,288.0 | 7,846.0 | 7,723.7 | 7,212.8 | 7,250.4 | 7,784.8 | +7.4% |
| 16K target, first token (s) | 1.615 | 1.514 | 1.534 | 1.644 | 1.629 | 1.524 | -6.5% |
| 32K target, input tok/s | 7,105.4 | 7,470.2 | 7,605.1 | 7,125.1 | 7,115.3 | 7,537.6 | +5.9% |
| 32K target, first token (s) | 3.319 | 3.154 | 3.099 | 3.308 | 3.313 | 3.127 | -5.6% |
| 64K target, input tok/s | 6,826.8 | 7,479.8 | 7,440.2 | 6,891.5 | 6,859.1 | 7,460.0 | +8.8% |
| 64K target, first token (s) | 6.891 | 6.276 | 6.308 | 6.833 | 6.862 | 6.292 | -8.3% |

### Median input length at each target

| Leg | 2K | 8K | 16K | 32K | 64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01-A1 | 1,534.0 | 5,946.5 | 11,786.5 | 23,578.0 | 47,042.0 |
| 02-T1 | 1,521.5 | 5,928.5 | 11,806.5 | 23,552.0 | 47,036.0 |
| 03-T2 | 1,527.5 | 5,932.0 | 11,829.5 | 23,500.0 | 47,043.5 |
| 04-A2 | 1,528.0 | 5,949.0 | 11,814.0 | 23,535.0 | 47,030.0 |

### Server records and power samples

| Results | Ready (s) | Calls | W range | MHz | P0 % | Min P0 % | Hottest start (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [01-A1](bb-a3b/01-A1/results.json) · [counters](bb-a3b/01-A1/run.json) · [power](bb-a3b/01-A1/power.json) | 31.1 | 17 | 45.2–61.7 | 2,307 | 99.5 | 97.0 | 55.4 |
| [02-T1](bb-a3b/02-T1/results.json) · [counters](bb-a3b/02-T1/run.json) · [power](bb-a3b/02-T1/power.json) | 27.1 | 18 | 44.3–60.9 | 2,320 | 99.4 | 96.4 | 55.7 |
| [03-T2](bb-a3b/03-T2/results.json) · [counters](bb-a3b/03-T2/run.json) · [power](bb-a3b/03-T2/power.json) | 21.6 | 20 | 37.7–61.6 | 2,326 | 99.0 | 75.0 | 54.7 |
| [04-A2](bb-a3b/04-A2/results.json) · [counters](bb-a3b/04-A2/run.json) · [power](bb-a3b/04-A2/power.json) | 26.1 | 19 | 47.6–61.2 | 2,307 | 99.7 | 97.9 | 53.5 |

The cooling or P0 target was missed on 03-T2 prefill-2000 (75.0% on attempt 2).
