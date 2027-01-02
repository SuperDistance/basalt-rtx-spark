# One and four clients with fixed prompts

[BetterBench](method.md) samples its responses. This separate check fixes the prompt strings and
sets temperature to zero. First one client and then four use the same four-slot server on loopback.
The first two tables compare the previous ZIP (A) to the port (T) with BetterBench's pinned
placement, context and drafting settings.
Each server gets three short warm-ups, then 120 seconds below 56 °C and 15 W before the measured
requests run back to back.

The requests rotate through prose, programming and structured output. For each prompt the client
times the first nonempty content update. It divides the number of completion tokens minus one by
the time from that first update to the end of the stream. The table shows the median of these
rates and first-token times for each run. The largest gap is the longest pause between consecutive
content updates. The row for matching responses uses only prompts with identical full-length text
in all four runs with finish reason `length`. We include early stops in the overall results.
The client offered no tools and executed none. Some responses still ended with `tool_calls`.
The output counts use the server's reported completion tokens. The text hashes and timings of
content updates exclude tool-call arguments.

After another cooldown with the same criteria, four clients stream 48 requests. They cycle through
the 12 prompts four times with a unique task number. Each client starts its next request as soon
as the preceding one ends. The first four start before any one of them finishes. Aggregate throughput
counts all completion tokens over the wall time from first submission to last completion. TTFT p95
uses all 48. A separate pair of rows shows the first wave and the following 44 requests.

Each build's column averages two runs. Power and clocks use samples at or above 80% utilization
between the start of the first measured request and the end of the last.

## Flash Next against 0.8

[Prompts, response hashes, counts, timing and power](solo/fn.json). Of the 12 prompts,
11 reached the 384-token cap in all four runs. 11 reached the cap and matched on response
text across all four. Hashes cover the UTF-8 text returned by the streaming client.

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 101.17 | 101.42 | 100.82 | 100.80 | 100.99 | 101.12 | +0.1% |
| TTFT (ms) | 299.3 | 299.2 | 301.2 | 300.2 | 299.7 | 300.2 | +0.2% |
| Output tokens | 4,420 | 4,420 | 4,420 | 4,420 | 4,420 | 4,420 | +0.0% |
| Largest gap (ms) | 65.7 | 60.5 | 52.2 | 50.6 | 58.1 | 56.3 | -3.1% |
| Tool-call finishes | 1 | 0 | 0 | 1 | — | — | — |
| Matched at cap, tok/s | 100.96 | 100.93 | 100.54 | 100.76 | 100.86 | 100.73 | -0.1% |
| Tokens/window | 3.180 | 3.180 | 3.180 | 3.180 | 3.180 | 3.180 | +0.0% |
| Busy GPU W | 53.7 | 51.1 | 54.1 | 53.0 | 53.4 | 52.6 | -1.4% |
| Busy clock MHz | 2,366 | 2,356 | 2,346 | 2,356 | 2,361 | 2,351 | -0.4% |
| Busy P0 (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0% |

### Four clients on Flash Next against 0.8

All 48 numbered prompts completed on each server. 47 reached the cap in all runs.
Of those, 47 returned identical text across all four runs.

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate tok/s | 131.77 | 129.94 | 130.57 | 131.92 | 131.84 | 130.26 | -1.2% |
| TTFT (ms) | 484.6 | 478.8 | 478.7 | 486.5 | 485.5 | 478.8 | -1.4% |
| TTFT p95 (ms) | 1,174.4 | 1,211.0 | 1,212.0 | 829.5 | 1,001.9 | 1,211.5 | +20.9% |
| TTFT first four, median ms | 1,376.5 | 1,432.0 | 1,437.9 | 1,116.9 | 1,246.7 | 1,435.0 | +15.1% |
| TTFT remaining 44, median ms | 476.6 | 474.4 | 472.2 | 483.2 | 479.9 | 473.3 | -1.4% |
| Largest gap (ms) | 701.0 | 672.3 | 657.5 | 982.2 | 841.6 | 664.9 | -21.0% |
| Output tokens | 18,251 | 18,251 | 18,251 | 18,251 | 18,251 | 18,251 | +0.0% |
| Tool-call finishes | 1 | 0 | 0 | 1 | — | — | — |
| Reused tokens | 0 | 0 | 0 | 0 | 0 | 0 | +0.0% |
| Busy GPU W | 53.1 | 52.7 | 53.7 | 52.8 | 53.0 | 53.2 | +0.4% |
| Busy clock MHz | 2,288 | 2,281 | 2,307 | 2,275 | 2,282 | 2,294 | +0.5% |
| Busy P0 (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0% |

## A3B against 0.8

[Prompts, response hashes, counts, timing and power](solo/a3b.json). Of the 12 prompts,
12 reached the 384-token cap in all four runs. 12 reached the cap and matched on response
text across all four. Hashes cover the UTF-8 text returned by the streaming client.

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 143.98 | 168.91 | 169.63 | 143.32 | 143.65 | 169.27 | +17.8% |
| TTFT (ms) | 211.2 | 208.4 | 221.3 | 209.6 | 210.4 | 214.9 | +2.1% |
| Output tokens | 4,608 | 4,608 | 4,608 | 4,608 | 4,608 | 4,608 | +0.0% |
| Largest gap (ms) | 41.7 | 40.9 | 37.6 | 43.9 | 42.8 | 39.2 | -8.4% |
| Matched at cap, tok/s | 143.98 | 168.91 | 169.63 | 143.32 | 143.65 | 169.27 | +17.8% |
| Tokens/window | 2.717 | 2.722 | 2.722 | 2.717 | 2.717 | 2.722 | +0.2% |
| Busy GPU W | 47.1 | 47.7 | 48.3 | 48.0 | 47.5 | 48.0 | +1.0% |
| Busy clock MHz | 2,346 | 2,379 | 2,366 | 2,307 | 2,326 | 2,372 | +2.0% |
| Busy P0 (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0% |

### Four clients on A3B against 0.8

All 48 numbered prompts completed on each server. 48 reached the cap in all runs.
Of those, 48 returned identical text across all four runs.

| Measurement | A1 | T1 | T2 | A2 | 0.8 mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate tok/s | 248.85 | 267.92 | 259.00 | 247.97 | 248.41 | 263.46 | +6.1% |
| TTFT (ms) | 315.2 | 461.0 | 480.9 | 312.3 | 313.7 | 471.0 | +50.1% |
| TTFT p95 (ms) | 764.6 | 534.0 | 524.2 | 840.5 | 802.5 | 529.1 | -34.1% |
| TTFT first four, median ms | 932.8 | 543.3 | 513.5 | 916.2 | 924.5 | 528.4 | -42.8% |
| TTFT remaining 44, median ms | 313.4 | 458.3 | 477.5 | 312.0 | 312.7 | 467.9 | +49.6% |
| Largest gap (ms) | 607.2 | 65.6 | 65.5 | 583.7 | 595.5 | 65.6 | -89.0% |
| Output tokens | 18,432 | 18,432 | 18,432 | 18,432 | 18,432 | 18,432 | +0.0% |
| Reused tokens | 0 | 0 | 0 | 0 | 0 | 0 | +0.0% |
| Busy GPU W | 50.0 | 49.5 | 50.2 | 52.5 | 51.2 | 49.8 | -2.7% |
| Busy clock MHz | 2,353 | 2,421 | 2,236 | 2,382 | 2,368 | 2,328 | -1.6% |
| Busy P0 (%) | 100.0 | 98.5 | 100.0 | 98.7 | 99.3 | 99.3 | -0.1% |

## Matching the upstream tag

These next two comparisons run stock 0.12 (U) and the port (T) with direct n-gram reads and
`--adapt-swaps 0` on both sides. They use the same 12 solo and 48 four-client prompts, cooling
interval and four-slot configuration. [Direct reads](method.md#builds-and-inputs) use the pack on
stock 0.12 and a separate file on the port. Stock has no GPU table setting for A3B. Compare
within each table to keep the placement fixed.

## Flash Next against stock 0.12

[Prompts, response hashes, counts, timing and power](solo/stock-fn.json). Of the 12 prompts,
11 reached the 384-token cap in all four runs. 11 reached the cap and matched on response
text across all four. Hashes cover the UTF-8 text returned by the streaming client.

| Measurement | U1 | T1 | T2 | U2 | Stock mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 101.22 | 101.14 | 101.45 | 101.22 | 101.22 | 101.29 | +0.1% |
| TTFT (ms) | 293.1 | 292.9 | 302.5 | 293.6 | 293.3 | 297.7 | +1.5% |
| Output tokens | 4,420 | 4,420 | 4,420 | 4,420 | 4,420 | 4,420 | +0.0% |
| Largest gap (ms) | 85.2 | 67.7 | 61.3 | 61.3 | 73.2 | 64.5 | -12.0% |
| Matched at cap, tok/s | 101.08 | 100.54 | 100.86 | 100.72 | 100.90 | 100.70 | -0.2% |
| Tokens/window | 3.180 | 3.180 | 3.180 | 3.180 | 3.180 | 3.180 | +0.0% |
| Busy GPU W | 53.0 | 53.4 | 51.0 | 52.3 | 52.6 | 52.2 | -0.8% |
| Busy clock MHz | 2,353 | 2,388 | 2,378 | 2,343 | 2,348 | 2,384 | +1.5% |
| Busy P0 (%) | 100.0 | 100.0 | 97.9 | 100.0 | 100.0 | 99.0 | -1.0% |

### Four clients on Flash Next against stock 0.12

All 48 numbered prompts completed on each server. 47 reached the cap in all runs.
Of those, 47 returned identical text across all four runs.

| Measurement | U1 | T1 | T2 | U2 | Stock mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate tok/s | 122.58 | 130.23 | 130.10 | 123.45 | 123.01 | 130.17 | +5.8% |
| TTFT (ms) | 502.5 | 476.0 | 484.9 | 484.8 | 493.7 | 480.4 | -2.7% |
| TTFT p95 (ms) | 1,154.8 | 1,153.9 | 1,207.7 | 1,157.8 | 1,156.3 | 1,180.8 | +2.1% |
| TTFT first four, median ms | 1,355.3 | 1,344.5 | 1,426.6 | 1,349.3 | 1,352.3 | 1,385.6 | +2.5% |
| TTFT remaining 44, median ms | 501.7 | 471.3 | 473.6 | 481.5 | 491.6 | 472.4 | -3.9% |
| Largest gap (ms) | 712.4 | 673.3 | 655.8 | 671.2 | 691.8 | 664.6 | -3.9% |
| Output tokens | 18,251 | 18,251 | 18,251 | 18,251 | 18,251 | 18,251 | +0.0% |
| Reused tokens | 0 | 0 | 0 | 0 | 0 | 0 | +0.0% |
| Busy GPU W | 52.7 | 53.1 | 53.3 | 53.7 | 53.2 | 53.2 | +0.0% |
| Busy clock MHz | 2,301 | 2,281 | 2,288 | 2,327 | 2,314 | 2,284 | -1.3% |
| Busy P0 (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0% |

## A3B against stock 0.12

[Prompts, response hashes, counts, timing and power](solo/stock-a3b.json). Of the 12 prompts,
12 reached the 384-token cap in all four runs. 12 reached the cap and matched on response
text across all four. Hashes cover the UTF-8 text returned by the streaming client.

| Measurement | U1 | T1 | T2 | U2 | Stock mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tok/s | 164.06 | 167.49 | 165.29 | 167.02 | 165.54 | 166.39 | +0.5% |
| TTFT (ms) | 217.4 | 216.2 | 217.5 | 213.4 | 215.4 | 216.9 | +0.7% |
| Output tokens | 4,608 | 4,608 | 4,608 | 4,608 | 4,608 | 4,608 | +0.0% |
| Largest gap (ms) | 45.5 | 45.8 | 54.6 | 46.6 | 46.0 | 50.2 | +9.1% |
| Matched at cap, tok/s | 164.06 | 167.49 | 165.29 | 167.02 | 165.54 | 166.39 | +0.5% |
| Tokens/window | 2.722 | 2.722 | 2.722 | 2.722 | 2.722 | 2.722 | +0.0% |
| Busy GPU W | 47.3 | 48.2 | 46.5 | 46.5 | 46.9 | 47.3 | +0.9% |
| Busy clock MHz | 2,366 | 2,379 | 2,359 | 2,369 | 2,368 | 2,369 | +0.1% |
| Busy P0 (%) | 100.0 | 100.0 | 96.8 | 96.7 | 98.3 | 98.4 | +0.1% |

### Four clients on A3B against stock 0.12

All 48 numbered prompts completed on each server. 48 reached the cap in all runs.
Of those, 48 returned identical text across all four runs.

| Measurement | U1 | T1 | T2 | U2 | Stock mean | Port mean | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate tok/s | 251.64 | 264.36 | 258.99 | 264.13 | 257.88 | 261.68 | +1.5% |
| TTFT (ms) | 490.9 | 473.8 | 483.3 | 469.5 | 480.2 | 478.5 | -0.3% |
| TTFT p95 (ms) | 680.3 | 520.6 | 552.8 | 515.8 | 598.1 | 536.7 | -10.3% |
| TTFT first four, median ms | 748.1 | 520.0 | 558.1 | 498.9 | 623.5 | 539.1 | -13.5% |
| TTFT remaining 44, median ms | 488.9 | 469.8 | 478.0 | 466.0 | 477.5 | 473.9 | -0.7% |
| Largest gap (ms) | 102.9 | 64.1 | 67.8 | 74.9 | 88.9 | 66.0 | -25.8% |
| Output tokens | 18,432 | 18,432 | 18,432 | 18,432 | 18,432 | 18,432 | +0.0% |
| Reused tokens | 0 | 0 | 0 | 0 | 0 | 0 | +0.0% |
| Busy GPU W | 48.8 | 49.9 | 49.9 | 50.0 | 49.4 | 49.9 | +1.0% |
| Busy clock MHz | 2,242 | 2,356 | 2,249 | 2,398 | 2,320 | 2,302 | -0.8% |
| Busy P0 (%) | 98.6 | 100.0 | 100.0 | 100.0 | 99.3 | 100.0 | +0.7% |
