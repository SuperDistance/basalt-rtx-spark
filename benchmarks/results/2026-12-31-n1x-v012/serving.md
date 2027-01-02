# Serving on Windows Arm64

[Builds, hardware, settings and power](method.md) · [Cold arrivals](arrivals.md) · [Quality](quality.md)

## Four streams over HTTP

Each fresh server took four simultaneous `/v1/chat/completions` streams on loopback, temperature 0, thinking off,
streamed usage enabled. Each request asked for a JSON array with a different starting value. The 768-token cap
cuts each answer short. Aggregate throughput is 3,072 completion tokens divided by the wall time from the first
submission to the last completed stream. That includes first-token latency. Each run's TTFT is the median over
the four requests. Ready time includes loading the model. Full hashes match at each prompt within each comparison.

```text
Write a JSON array of 400 records with fields "sequence", "value" and "parity". Start at N. No commentary.
```

Use N = 1, 101, 201 and 301 in parallel. The four streams are highly predictable. Compare these rates only
within the same test. The mixed [Flash Next](fn-bb.md) and [A3B](a3b-bb.md) trials use shorter, sampled replies.

These runs began right after load. In the A3B test with every expert pinned, the GPU spent
60–75% of busy samples in P0. The second 0.8 Flash Next setup run spent 44% in P0.
The [second set of all six comparisons](cooled.md) includes a two-minute cooldown after load.

### Compared with 0.8.0-rtx-spark.2

The two fixed workloads pin every expert and set the host copy budget to 1 GiB. The setup workloads
use each version's recommended configuration on this laptop. A1, T1, T2, A2 are separate server processes.
The four rows in the first table compare the mean of each pair of runs. GPU W and MHz below are the mean draw
and median clock while busy.

| Workload | A tok/s | T tok/s | Change | A TTFT ms | T TTFT ms | A ready s | T ready s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Flash Next, direct](four/fn.json) | 213.20 | 208.33 | -2.3% | 1,210.3 | 1,199.5 | 31.51 | 29.88 |
| [Flash Next, setup](four/setup-fn.json) | 206.68 | 209.42 | +1.3% | 1,179.0 | 1,117.7 | 43.57 | 31.68 |
| [A3B, VRAM](four/a3b.json) | 483.77 | 624.20 | +29.0% | 1,389.1 | 404.0 | 25.16 | 21.69 |
| [A3B, setup](four/setup-a3b.json) | 515.99 | 669.87 | +29.8% | 1,293.5 | 379.3 | 37.21 | 23.99 |

**Flash Next, direct** · [Per-request times and hashes](four/fn.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 214.38 | 1261.6 | 7.438 | 31.5 | 55.43 | 2245.5 | 100.0 | 65044 |
| T1 | 210.14 | 1203.9 | 7.548 | 29.7 | 51.78 | 2190.0 | 100.0 | 64664 |
| T2 | 206.52 | 1195.2 | 7.548 | 30.0 | 44.4 | 2125.0 | 95.65 | 64663 |
| A2 | 212.01 | 1159.1 | 7.402 | 31.5 | 48.47 | 2135.0 | 90.91 | 65051 |

**Flash Next, setup** · [Per-request times and hashes](four/setup-fn.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 215.37 | 1151.8 | 7.438 | 45.6 | 49.17 | 2138.0 | 100.0 | 64781 |
| T1 | 213.07 | 1084.6 | 7.548 | 31.6 | 46.45 | 2145.0 | 96.15 | 64887 |
| T2 | 205.77 | 1150.7 | 7.567 | 31.7 | 43.38 | 2037.5 | 95.83 | 64885 |
| A2 | 197.98 | 1206.1 | 7.402 | 41.5 | 37.09 | 1839.0 | 44.44 | 57347 |

**A3B, VRAM** · [Per-request times and hashes](four/a3b.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 470.81 | 1413.6 | 7.661 | 25.2 | 29.06 | 1794.0 | 60.0 | 35577 |
| T1 | 616.9 | 345.1 | 7.661 | 23.7 | 32.03 | 1972.5 | 62.5 | 35425 |
| T2 | 631.5 | 463.0 | 7.661 | 19.7 | 38.18 | 2050.5 | 75.0 | 35423 |
| A2 | 496.73 | 1364.6 | 7.661 | 25.2 | 36.1 | 1768.0 | 66.67 | 35584 |

**A3B, setup** · [Per-request times and hashes](four/setup-a3b.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 520.23 | 1290.6 | 7.661 | 37.2 | 42.47 | 2213.0 | 90.0 | 35217 |
| T1 | 654.85 | 341.0 | 7.661 | 26.2 | 38.3 | 2235.5 | 87.5 | 35569 |
| T2 | 684.89 | 417.6 | 7.661 | 21.7 | 47.69 | 2372.0 | 100.0 | 35577 |
| A2 | 511.75 | 1296.4 | 7.661 | 37.2 | 51.9 | 2278.0 | 100.0 | 35219 |

For Flash Next the throughput change was -2.3% with fixed placement and
+1.3% with setup defaults. For A3B the corresponding changes were
+29.0% and +29.8%. Both release lines include
many changes. The rates describe each whole build.

### Compared with upstream v0.12.0

U and T both use `--ple-io direct` with the same expert counts and resident budget. U reads the pack
through the Windows cache. T reads the [separate table file](method.md#builds-and-inputs) without buffering.
This A3B comparison uses a different table placement from the A3B rows above. The stock A3B runs
differed by 64 tok/s. The last two A3B runs spent 80% and 75% of their busy samples in P0.
A few samples have a large effect on these short tests.

| Workload | U tok/s | T tok/s | Change | U TTFT ms | T TTFT ms | U ready s | T ready s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Flash Next, direct](four/stock-fn.json) | 195.08 | 213.30 | +9.3% | 1,149.3 | 1,185.5 | 32.16 | 29.85 |
| [A3B, direct](four/stock-a3b.json) | 641.40 | 620.22 | -3.3% | 509.5 | 482.0 | 16.60 | 15.64 |

**Flash Next, direct** · [Per-request times and hashes](four/stock-fn.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 | 201.59 | 1105.2 | 7.567 | 32.2 | 54.86 | 2307.0 | 100.0 | 59245 |
| T1 | 214.65 | 1264.9 | 7.548 | 29.7 | 52.91 | 2235.5 | 95.83 | 64673 |
| T2 | 211.96 | 1106.2 | 7.567 | 30.0 | 48.62 | 2132.0 | 100.0 | 64783 |
| U2 | 188.57 | 1193.4 | 7.567 | 32.1 | 41.0 | 2015.0 | 96.0 | 59247 |

**A3B, direct** · [Per-request times and hashes](four/stock-a3b.json)

| Run | Output tok/s | Median TTFT (ms) | Tokens/window | Ready (s) | GPU W | MHz | P0 % | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 | 673.3 | 359.0 | 7.661 | 15.6 | 40.47 | 2236.0 | 100.0 | 24369 |
| T1 | 622.77 | 396.1 | 7.661 | 15.7 | 34.08 | 2021.0 | 100.0 | 24713 |
| T2 | 617.67 | 568.0 | 7.661 | 15.6 | 31.8 | 1722.5 | 80.0 | 24370 |
| U2 | 609.5 | 659.9 | 7.661 | 17.6 | 31.57 | 1985.5 | 75.0 | 24369 |

## Default placement and host memory

These are snapshots after model load and before the four requests. “Host copy” is the engine's reported
RAM expert allocation. Free RAM and commit headroom cover all of Windows. GPU MiB is the driver's device-wide
reading. Each run comes from a fresh server using the setup selections described above.

| Pack | Run | Resident / total | Host copy MiB | Free RAM MiB | Commit headroom MiB | GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Next | A1 | 24,576 / 24,576 | 19,489 | 4,488 | 33,231 | 60,549 |
| Flash Next | T1 | 24,576 / 24,576 | 0 | 22,684 | 51,101 | 60,177 |
| Flash Next | T2 | 24,576 / 24,576 | 0 | 22,686 | 51,128 | 60,177 |
| Flash Next | A2 | 24,576 / 24,576 | 21,395 | 3,478 | 37,137 | 54,999 |
| A3B | A1 | 10,240 / 10,240 | 17,969 | 9,868 | 65,115 | 32,860 |
| A3B | T1 | 10,240 / 10,240 | 1,023 | 25,286 | 80,476 | 32,665 |
| A3B | T2 | 10,240 / 10,240 | 1,023 | 25,017 | 80,235 | 32,667 |
| A3B | A2 | 10,240 / 10,240 | 17,969 | 10,016 | 65,269 | 32,861 |

On this split, both versions held all experts on the GPU. Flash Next kept no duplicate host experts on T.
For A3B, setup selected the GPU n-gram table and a 1 GiB resident budget. The [separate budget test](budget.md)
omits the explicit budget on the same binary, with the rest of the options held fixed.

## Parking, adapters and API checks

Each base name and its projection adapter served a request on the same model. A repeated prompt reused a
nonzero prefix. The server then accepted `basalt park --wait 60 --reject`, refused a request with HTTP 503,
and resumed with `basalt unpark`. Each time includes the control process. The memory difference is from the
whole-device samples before and during the hold. A repeat of the original base prompt gave the same reply.
These are individual checks on T, separate from the timed comparisons.

| Pack | Warm prefix tokens | Freed MiB | Park s | Unpark s | Held HTTP | Reply SHA matched | API |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Flash Next](server/park-fn-T.json) | 3,256 | 53,514 | 2.10 | 13.20 | 503 | yes | [pass](server/api-fn-T.json) |
| [A3B](server/park-a3-T.json) | 3,269 | 17,284 | 1.99 | 5.61 | 503 | yes | [pass](server/api-a3b-T.json) |

The API checks compare requested schema values and recognize the text in
[the project logo](../../../assets/basalt-lockup-light.png). They exercise chat before and after the image,
`/v1/responses`, `/v1/messages` and message token counting. See [server control](../../../docs/running.md)
for wait and wake options.
