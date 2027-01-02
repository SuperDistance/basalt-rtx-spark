# Four streams after a cooldown

The [first comparisons](serving.md#four-streams-over-http) sent four requests as soon as the server
was ready. Several runs spent less than 90% of their busy samples in P0. One Flash Next setup run
spent 44% in P0. To check sensitivity to that timing, we repeated all six comparisons, keeping the
original results. We used a fresh server for each run and waited for 120 seconds below 56 °C and 15 W
after loading the model before sending the same four requests. There was no warm-up request.

Each row shows a pair of two-run averages. Initial change is the original output-rate change before
this repeat. The other columns use the cooled runs. T is the port. Each TTFT is the median of four
requests, in milliseconds. All 96 responses reached 768 tokens. Of those, 96 matched
the corresponding initial response byte for byte. The links include the settings, hashes, cooldown
samples, and power and clock readings for each trial.

| Comparison | Pack and placement | Initial change | Baseline tok/s | T tok/s | Change | Baseline TTFT ms | T TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | [Flash Next, direct](four/cooled-fn.json) | -2.3% | 226.85 | 221.87 | -2.2% | 1,279.9 | 1,252.0 |
| 0.8 | [Flash Next, setup](four/cooled-setup-fn.json) | +1.3% | 229.11 | 225.05 | -1.8% | 1,210.6 | 1,201.5 |
| 0.8 | [A3B, VRAM](four/cooled-a3b.json) | +29.0% | 535.56 | 679.82 | +26.9% | 1,341.6 | 464.4 |
| 0.8 | [A3B, setup](four/cooled-setup-a3b.json) | +29.8% | 522.63 | 661.54 | +26.6% | 1,360.4 | 535.9 |
| Stock 0.12 | [Flash Next, direct](four/cooled-stock-fn.json) | +9.3% | 205.11 | 221.82 | +8.2% | 1,249.0 | 1,275.3 |
| Stock 0.12 | [A3B, direct](four/cooled-stock-a3b.json) | -3.3% | 664.85 | 666.01 | +0.2% | 569.7 | 575.3 |

## Run order, clocks and power

Power, median clocks and P0 shares use the same busy threshold over the process lifetime as the
[original tables](serving.md). The sample count includes model load. The `during_requests` object
covers only the four streams, a short interval on A3B. A cooldown controls the starting conditions.
GPU frequency can still vary during a request.

### Flash Next, direct against 0.8

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121.5 | 225.11 | 1,344.6 | 7.493 | 56.46 | 2,379 | 100.0 | 24 |
| T1 | 121.6 | 220.28 | 1,226.0 | 7.567 | 62.60 | 2,418 | 100.0 | 22 |
| T2 | 121.6 | 223.45 | 1,278.0 | 7.548 | 61.73 | 2,333 | 95.7 | 23 |
| A2 | 121.6 | 228.59 | 1,215.2 | 7.402 | 64.80 | 2,444 | 100.0 | 22 |

### Flash Next, setup against 0.8

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121.6 | 230.09 | 1,171.6 | 7.402 | 60.40 | 2,418 | 100.0 | 25 |
| T1 | 121.6 | 225.16 | 1,202.7 | 7.567 | 62.91 | 2,424 | 100.0 | 24 |
| T2 | 121.6 | 224.95 | 1,200.3 | 7.567 | 61.14 | 2,440 | 100.0 | 22 |
| A2 | 121.6 | 228.12 | 1,249.7 | 7.438 | 62.00 | 2,392 | 100.0 | 24 |

### A3B, VRAM against 0.8

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121.6 | 537.60 | 1,313.7 | 7.661 | 44.37 | 2,376 | 90.0 | 10 |
| T1 | 121.6 | 680.72 | 474.3 | 7.661 | 50.24 | 2,470 | 100.0 | 7 |
| T2 | 121.6 | 678.93 | 454.5 | 7.661 | 47.01 | 2,431 | 85.7 | 7 |
| A2 | 121.6 | 533.51 | 1,369.5 | 7.661 | 51.50 | 2,385 | 100.0 | 9 |

### A3B, setup against 0.8

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 121.6 | 512.99 | 1,367.6 | 7.661 | 50.09 | 2,236 | 90.0 | 10 |
| T1 | 121.6 | 677.86 | 458.0 | 7.661 | 47.09 | 2,398 | 88.9 | 9 |
| T2 | 121.6 | 645.22 | 613.7 | 7.661 | 48.54 | 2,470 | 100.0 | 8 |
| A2 | 121.6 | 532.28 | 1,353.1 | 7.661 | 43.08 | 2,385 | 90.9 | 11 |

### Flash Next, direct against Stock 0.12

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 | 121.6 | 204.82 | 1,244.6 | 7.548 | 58.62 | 2,428 | 100.0 | 26 |
| T1 | 121.6 | 222.58 | 1,273.6 | 7.567 | 64.72 | 2,457 | 100.0 | 22 |
| T2 | 121.6 | 221.07 | 1,277.1 | 7.567 | 62.10 | 2,353 | 95.7 | 23 |
| U2 | 121.6 | 205.39 | 1,253.4 | 7.567 | 61.61 | 2,431 | 100.0 | 24 |

### A3B, direct against Stock 0.12

| Run | Idle s | Output tok/s | TTFT ms | Tokens/window | GPU W | Clock MHz | P0 % | Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 | 121.6 | 673.29 | 471.3 | 7.661 | 45.10 | 2,444 | 100.0 | 8 |
| T1 | 121.6 | 664.38 | 683.3 | 7.661 | 44.17 | 2,440 | 100.0 | 8 |
| T2 | 121.6 | 667.65 | 467.3 | 7.661 | 48.91 | 2,528 | 85.7 | 7 |
| U2 | 121.5 | 656.41 | 668.0 | 7.661 | 49.27 | 2,457 | 100.0 | 8 |
