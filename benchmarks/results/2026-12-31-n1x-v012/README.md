# Basalt RTX Spark 0.12 on the N1X

The same 128 GB laptop ran both releases with 80 GiB allocated to the GPU. The baseline is
`v0.8.0-rtx-spark.2`. The candidate is `ef50968b33` from the [release branch](https://github.com/SuperDistance/basalt-rtx-spark/commit/ef50968b3306ff24115d130b65165751512e9d62).
The [measurement method](method.md) records source revisions, file hashes, commands and power settings.
See the [engine comparison](../../../README.md#results) for measurements of other engines on this laptop.

## What changed for a chat client

The [Flash Next](fn-bb.md) and [A3B](a3b-bb.md) tables report every BetterBench run in order.
Each pack used 392 requests per run and four runs, or 3,136 measured requests in total. The two middle
runs used the candidate. Each column below gives the arithmetic mean of that build's two results.
A shorter time to first token (TTFT) is better. C4 measures four simultaneous requests.
The input depths are targets. See each pack's table for the measured token counts.

| Pack | Workload | 0.8 | 0.12 | Change |
| --- | --- | ---: | ---: | ---: |
| Flash Next | Weighted output tok/s | 99.22 | 97.41 | -1.8% |
| Flash Next | Short TTFT (ms) | 382.9 | 385.4 | +0.7% |
| Flash Next | C4 mixed tok/s | 128.28 | 122.74 | -4.3% |
| Flash Next | C4 TTFT (ms) | 522.7 | 526.3 | +0.7% |
| Flash Next | Busy GPU W, decode | 53.3 | 52.8 | -0.9% |
| Flash Next | Busy GPU W, C4 | 52.5 | 52.0 | -1.0% |
| Flash Next | 16K target, input tok/s | 2,515.1 | 2,539.2 | +1.0% |
| Flash Next | 64K target, input tok/s | 2,639.7 | 2,657.5 | +0.7% |
| A3B | Weighted output tok/s | 151.59 | 184.43 | +21.7% |
| A3B | Short TTFT (ms) | 151.1 | 215.9 | +42.9% |
| A3B | C4 mixed tok/s | 274.38 | 280.10 | +2.1% |
| A3B | C4 TTFT (ms) | 243.6 | 292.9 | +20.2% |
| A3B | Busy GPU W, decode | 48.4 | 48.1 | -0.6% |
| A3B | Busy GPU W, C4 | 52.0 | 50.1 | -3.7% |
| A3B | 16K target, input tok/s | 7,250.4 | 7,784.8 | +7.4% |
| A3B | 64K target, input tok/s | 6,859.1 | 7,460.0 | +8.8% |

**A3B generated replies faster.** Its weighted single-stream rate rose 21.7% and four-client throughput rose 2.1%. The first token on short prompts took about 65 ms longer. At roughly 47,000 input tokens the first token arrived 0.57 s sooner. At roughly 1,500 tokens, input throughput fell 19.5%. Treat that last figure cautiously. One of the two new runs reached P0 on only three of four busy samples for this short test, even after retries.

**Flash Next generated replies more slowly.** Cold input rates at the 8K, 16K and 64K targets improved 0.7–1.4%. Weighted output fell 1.8% and four-client throughput fell 4.3%. Four-client median time to first token changed from 523 to 526 ms. Its 95th percentile rose from 1.10 to 1.36 s. With just 48 requests per run this percentile depends heavily on the third- and fourth-slowest responses. Across the two runs, 9 of 96 requests previously waited more than a second and 7 of 96 did so on 0.12.

**Flash Next varied across repeated native tests.** In the first conversation comparison, 0.8 generated 88.98 tok/s and 0.12 generated 79.17 tok/s (−11.0%). The mean verification interval rose from 28.66 to 32.65 ms. Reversing the run order gave 88.15 and 87.87 tok/s (−0.3%). Every run generated 1,186 tokens in 417 windows. The large slowdown did not repeat. The measurements do not establish a cause. A3B rose from 125.02 to 149.55 tok/s in the original comparison.

**Against stock Basalt 0.12**, Flash Next processed the 8,353, 16,676 and 66,617-token inputs 17.9%, 11.8% and 12.8% faster, respectively. On the longest input, the average first token arrived in 25.17 s on the port and 28.38 s on stock. Average busy GPU draw across the full test rose from 50.39 to 53.58 W. A3B's conversation rate and 66,617-token time to first token each changed by less than 0.1% with direct reads.

## One to four clients

![Comparison of output rates and time to first token for both packs](../../img/paired-v012-clients.svg)

Each row uses 48 mixed requests per run, including the row for a single client. The separate
single-stream test above uses 160 requests and weights six of its eight scenarios.
With two and three clients, A3B's total output changed by less than 1%. The median wait for the
first token grew by 47 and 55 ms. Flash Next's output fell 0.4% and 2.5% at those levels.

## Follow a request through the server

The [fixed-prompt comparison](solo.md) used temperature zero and a limit of 384 tokens per reply.
Flash Next was nearly unchanged with one client (100.99 to 101.12 tok/s) and lost 1.2% with four.
A3B gained 17.8% with one client and 6.1% with four. With four clients the A3B median wait for the first
token rose from 314 to 471 ms, even though the 95th percentile fell from 803 to 529 ms. The first four
requests got their first tokens sooner. The median for the next 44 rose from 313 to 468 ms.

- [Serving](serving.md) covers long output from four clients, setup defaults, time to load, API checks
  and memory returned when the server parks a model. See the [repeat after cooldown](cooled.md) for all six comparisons.
- [Cold arrivals](arrivals.md) measures the pauses in three ongoing chats when a fourth prompt arrives.
  It also times a short chat submitted after the engine started an 83,260-token read.
- [Host memory](budget.md) isolates the effect of the explicit 1 GiB expert budget.
- [Quality](quality.md) compares both releases to BF16 references. It also tests output at chunk boundaries,
  during scheduling changes and against stock Basalt 0.12.
- [Build and runtime checks](checks.md) lists tests, skips, session checks, GPU kernel timings
  and compiler warnings.

## Native engine

The [native measurements](native.md) separate engine costs from the Python server. The comparisons use
one batch slot, seeded fixtures, `--spec 8`, and the same placement on both sides within each comparison.
Each table includes verifier windows, draft acceptance, power and prompt lengths.
The [window timings](windows.md) separate verification from the work around it.

| Baseline | Flash Next | A3B |
| --- | --- | --- |
| Previous ZIP | [Direct table](native.md#flash-next-against-the-previous-zip) | [GPU table](native.md#a3b-against-the-previous-zip) |
| Stock upstream tag | [Direct table](native.md#flash-next-against-the-upstream-tag) | [Direct table](native.md#a3b-against-the-upstream-tag) |

## Inspect a run

In the server records for a pack, follow the run ID for the measured requests, the counters link for
process settings and telemetry, or the power link for every attempt. The CSV files beside each result
contain the per-second power readings. Native tables link to `runs.json`
where `result_file` names the tool output in the same folder. [Regenerate the charts](../../README.md#engine-comparison)
using [report.py](report.py) in this checkout.
