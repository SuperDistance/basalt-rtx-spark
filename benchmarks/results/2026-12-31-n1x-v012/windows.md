# Time in a verification window

The engine records host wall time before verification, during verification and after it.
The middle interval includes the window call and acceptance work. It can include time spent waiting.
It does not isolate GPU kernels or identify a particular cause. Timing ends before the log write.
The full [native results](native.md) also include work between these measurements.

Each row below combines two runs of a fixture on one build. Times are means of the two run means.
The last column counts verification intervals longer than 1.2 times the median for that width,
fixture and run. It includes copied drafts. I chose this descriptive threshold after inspecting
the traces. Every window stays in the means. With an even number of observations the median
averages the two middle values. The engine’s `mix_verify_ms` uses the higher middle value,
excludes copied drafts and weights the medians by width frequency.

Run `python window_report.py` in this directory to recompute each run from the
[window records](windows.csv). The [script](window_report.py) cross-checks window and draft
counts with each native result. The columns after the window number are the first six fields
of each `W` row in the [draft log](../../../src/program/serve/session_request.cpp).

## What changed on Flash Next

The first comparison recorded 198 of 834 conversation windows above the threshold on the port,
with 104 in the first run and 94 in the second. The previous ZIP had none. Mean CPU core draw
over the busy samples rose from 3.68 to 6.89 W. In the reverse-order repeat each build had one
such window in 834, and CPU core draw averaged 4.17 and 4.25 W. The output token count and number
of windows were identical across all eight runs. For each interval above the threshold, subtract
its same-width median. The sum divided by all 834 windows is 3.67 ms, compared with the 3.98 ms
increase in average verification time. The measurements do not isolate a cause.

## Flash Next against 0.8

[Run order and settings](native-fn-T/runs.json)

| Fixture | Build | Before (ms) | Verify (ms) | After (ms) | Above 1.2× / all |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | 0.8 | 0.000 | 28.663 | 3.312 | 0 / 834 |
| Conversation | Spark 0.12 | 0.001 | 32.646 | 3.279 | 198 / 834 |
| Structured | 0.8 | 0.001 | 42.849 | 5.575 | 2 / 1,942 |
| Structured | Spark 0.12 | 0.001 | 44.080 | 5.443 | 45 / 1,944 |
| Prose | 0.8 | 0.001 | 26.249 | 2.763 | 1 / 1,096 |
| Prose | Spark 0.12 | 0.001 | 27.581 | 2.728 | 77 / 1,096 |

## A3B against 0.8

[Run order and settings](native-a3b-T/runs.json)

| Fixture | Build | Before (ms) | Verify (ms) | After (ms) | Above 1.2× / all |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | 0.8 | 0.000 | 18.090 | 3.135 | 0 / 782 |
| Conversation | Spark 0.12 | 0.000 | 15.650 | 2.001 | 0 / 786 |
| Structured | 0.8 | 0.000 | 22.445 | 3.244 | 0 / 1,984 |
| Structured | Spark 0.12 | 0.000 | 21.082 | 2.041 | 0 / 1,964 |
| Prose | 0.8 | 0.000 | 16.989 | 3.188 | 1 / 918 |
| Prose | Spark 0.12 | 0.000 | 14.499 | 2.003 | 1 / 916 |

## Flash Next against stock 0.12

[Run order and settings](tag-fn-T/runs.json)

| Fixture | Build | Before (ms) | Verify (ms) | After (ms) | Above 1.2× / all |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | stock 0.12 | 0.000 | 28.769 | 3.269 | 1 / 834 |
| Conversation | Spark 0.12 | 0.000 | 28.495 | 3.267 | 1 / 834 |
| Structured | stock 0.12 | 0.000 | 43.450 | 5.466 | 0 / 1,946 |
| Structured | Spark 0.12 | 0.000 | 43.070 | 5.444 | 1 / 1,944 |
| Prose | stock 0.12 | 0.000 | 26.217 | 2.715 | 2 / 1,098 |
| Prose | Spark 0.12 | 0.000 | 26.143 | 2.721 | 3 / 1,096 |

## A3B against stock 0.12

[Run order and settings](tag-a3b-T/runs.json)

| Fixture | Build | Before (ms) | Verify (ms) | After (ms) | Above 1.2× / all |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | stock 0.12 | 0.000 | 15.750 | 2.009 | 0 / 786 |
| Conversation | Spark 0.12 | 0.000 | 15.751 | 2.006 | 0 / 786 |
| Structured | stock 0.12 | 0.000 | 20.814 | 2.032 | 0 / 1,964 |
| Structured | Spark 0.12 | 0.000 | 21.046 | 2.036 | 6 / 1,964 |
| Prose | stock 0.12 | 0.000 | 14.563 | 1.992 | 2 / 916 |
| Prose | Spark 0.12 | 0.000 | 14.475 | 1.999 | 1 / 916 |

## Flash Next repeat against 0.8

[Run order and settings](repeat-fn-T/runs.json)

| Fixture | Build | Before (ms) | Verify (ms) | After (ms) | Above 1.2× / all |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | Spark 0.12 | 0.000 | 29.099 | 3.292 | 1 / 834 |
| Conversation | 0.8 | 0.001 | 28.953 | 3.322 | 1 / 834 |
| Structured | Spark 0.12 | 0.000 | 43.749 | 5.474 | 0 / 1,944 |
| Structured | 0.8 | 0.000 | 43.426 | 5.601 | 1 / 1,942 |
| Prose | Spark 0.12 | 0.000 | 26.425 | 2.723 | 4 / 1,096 |
| Prose | 0.8 | 0.001 | 26.301 | 2.721 | 3 / 1,096 |
