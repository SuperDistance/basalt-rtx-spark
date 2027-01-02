# When another request arrives

[Reproduce the workloads](../../feature-coverage.md) · [Builds, pack hashes and power](method.md)

These tests use Flash Next `UD-IQ3_XXS`, four 262,144-token slots, INT8 KV, all 24,576 experts on GPU 0,
a 1 GiB host expert budget and direct n-gram reads. A is the previous public ZIP. T is the release candidate.
P and Q are intermediate builds of the port. Each row uses a fresh process. The tables report GPU draw,
clocks and P0 share over busy samples. The first three tables use the time from the fourth submission to its
first token. The last two cover the process lifetime. The driver exposed no power limit.

## A cold fourth prompt

The client submits 16,672 new tokens after three chats have each returned at least 16 tokens. Each chat
generates 768 tokens. All three have to keep producing tokens and stay active through the first token of
the 32-token reply. The longest gap includes pauses crossing either end of this interval. Progress counts
the tokens each chat emitted in it. The four output hashes matched across all runs within each comparison.

### With MTP

With `--spec 8` the engine takes turns between prefill chunks and verification windows. Across the two
runs of each build, the mean of the longest gaps went from 3.54 to 1.83 s (-48.2%). Average time to the first
token of the new reply went from 10.52 to 11.08 s (+5.3%). The trace counts windows between chunks
separately from those running inside a chunk. Here they all ran between chunks.

[Run records, power and hashes](inter-fn-T/runs.json)

| Run | 4th TTFT (s) | Longest gap (s) | Progress on each chat | Jobs / chunks | Windows inside / between | Drafts accepted / offered | GPU W | MHz | P0 % | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-A1 | 10.497 | 3.592 | 266, 266, 257 | 0 / 4 | 0 / 33 | 2002 / 2344 | 60.22 | 2210.0 | 100.0 | pass |
| 02-T1 | 11.051 | 1.841 | 292, 278, 272 | 0 / 6 | 0 / 36 | 2011 / 2312 | 56.15 | 2158.0 | 100.0 | pass |
| 03-T2 | 11.099 | 1.827 | 292, 278, 272 | 0 / 6 | 0 / 36 | 2011 / 2312 | 56.47 | 2203.0 | 100.0 | pass |
| 04-A2 | 10.539 | 3.495 | 266, 266, 257 | 0 / 4 | 0 / 34 | 2002 / 2344 | 59.21 | 2242.0 | 100.0 | pass |

### Cost of shorter turns

Q had the same BF16 prefill change and allowed an early yield to a short request. T also lets an eligible
cold read return the GPU to the active MTP chats every 4,096 rows. It keeps the original grid for short
reads, restored prefixes, media and any split that might change the expert path of a new tail.
Each run started after at least 120 seconds idle. The first Q run spent eight of nine busy samples in P0.
This run drew less power and took longer to reach the first token than Q's second run.
The mean longest gap changed from 3.51 to 1.82 s (-48.1%).
Average time to the new reply went from 10.55 to 10.88 s (+3.2%), a difference of +0.34 s.
The three earlier chats together emitted 73.30 and 76.87 tokens/s respectively during the wait.

[Run records, power and hashes](inter-mtp-T/runs.json)

| Run | 4th TTFT (s) | Longest gap (s) | Progress on each chat | Jobs / chunks | Windows inside / between | Drafts accepted / offered | GPU W | MHz | P0 % | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-Q1 | 10.8 | 3.543 | 270, 267, 256 | 0 / 4 | 0 / 33 | 2011 / 2312 | 48.35 | 2054.0 | 88.89 | pass |
| 02-T1 | 10.909 | 1.862 | 284, 275, 264 | 0 / 6 | 0 / 35 | 2011 / 2312 | 61.58 | 2242.0 | 100.0 | pass |
| 03-T2 | 10.856 | 1.785 | 292, 286, 272 | 0 / 6 | 0 / 36 | 2011 / 2312 | 61.61 | 2236.0 | 100.0 | pass |
| 04-Q2 | 10.291 | 3.478 | 262, 251, 240 | 0 / 4 | 0 / 32 | 2011 / 2312 | 63.28 | 2210.0 | 100.0 | pass |

### With drafting disabled

The `--spec 0` run checks whether the windows run during prefill. All four replies completed on A but its
trace recorded no windows inside a chunk, so both runs failed that part of the test. T recorded
66 and 65 windows inside chunks. Its maximum gaps were 294 and
229 ms. The mean time to the first token went from 10.36 to 8.92 s (-13.9%).
These results apply with drafting disabled.

[Run records, power and hashes](join-fn-T/runs.json)

| Run | 4th TTFT (s) | Longest gap (s) | Progress on each chat | Jobs / chunks | Windows inside / between | Drafts accepted / offered | GPU W | MHz | P0 % | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-A1 | 10.444 | 3.457 | 96, 97, 97 | 0 / 4 | 0 / 94 | 0 / 0 | 52.82 | 2138.0 | 100.0 | fail |
| 02-T1 | 9.003 | 0.294 | 68, 68, 68 | 3 / 4 | 66 / 0 | 0 / 0 | 57.88 | 2132.0 | 100.0 | pass |
| 03-T2 | 8.842 | 0.229 | 68, 68, 68 | 3 / 4 | 65 / 0 | 0 / 0 | 61.17 | 2255.0 | 100.0 | pass |
| 04-A2 | 10.271 | 3.337 | 98, 99, 98 | 0 / 4 | 0 / 95 | 0 / 0 | 61.81 | 2197.0 | 100.0 | fail |

## A short prompt arriving during a long read

The client waits for progress on an 83,260-token cold prompt before sending 98 tokens. Both requests use
`--spec 8` and generate 16 tokens. A pass requires the short request to finish before the long one returns
its first token. The long request must reuse exactly the prefix at the pause. The first two numeric columns
count tokens. Submission happens at a different point for each prefill cap.

### Previous release and candidate with `--prefill 4096`

Both requests completed on A but the long prompt kept the GPU. The harness sets `initial_read_cold`
only when it finds a partial read at a yield. This flag is false for both A runs. Their logs report
`0 reused + 83260 read` in a single pass. T paused, then reused 8,192 tokens on resumption. The mean wait
for the short request's first token changed from 33.07 to 1.94 s (-94.1%). The long request's mean time
to first token changed from 34.52 to 34.51 s (-0.0%). Compare the individual clock states below.

[Run records, power and hashes](yield-fn-T/runs.json)

| Run | At arrival | Yielded at | Short TTFT (s) | Long TTFT (s) | Short finished first | Reused exactly | GPU W | MHz | P0 % | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-A1 | 4096 | – | 32.977 | 34.443 | no | no | 57.83 | 2076.5 | 100.0 | fail |
| 02-T1 | 4096 | 8192 | 1.933 | 34.623 | yes | yes | 56.97 | 2099.0 | 100.0 | pass |
| 03-T2 | 4096 | 8192 | 1.954 | 34.39 | yes | yes | 59.73 | 2125.0 | 100.0 | pass |
| 04-A2 | 4096 | – | 33.162 | 34.598 | no | no | 55.31 | 2041.0 | 100.0 | fail |

### Before and after the port changes with automatic prefill

P uses the upstream 65,536-token boundary. T may give way after a full 4,096, 8,192 or 16,384-token chunk
when the cold text read has its own scratch and all experts are resident. The long request yielded at
32,768 and 32,768 tokens on T. The mean wait for the short request changed from 20.61 to 6.45 s (-68.7%).
P and T also differ in the BF16 prefill implementation. The comparison includes both changes.

[Run records, power and hashes](yield-auto-T/runs.json)

| Run | At arrival | Yielded at | Short TTFT (s) | Long TTFT (s) | Short finished first | Reused exactly | GPU W | MHz | P0 % | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-P1 | 16384 | 65536 | 20.777 | 35.704 | yes | yes | 58.98 | 2132.0 | 97.73 | pass |
| 02-T1 | 16384 | 32768 | 6.445 | 32.142 | yes | yes | 58.99 | 2076.5 | 100.0 | pass |
| 03-T2 | 16384 | 32768 | 6.454 | 32.377 | yes | yes | 59.34 | 2041.0 | 100.0 | pass |
| 04-P2 | 16384 | 65536 | 20.447 | 35.15 | yes | yes | 60.18 | 2161.0 | 100.0 | pass |

### A different long answer across upstream versions

The long answer on A first differed at output token 7. I repeated the same prompt alone with
`--prefill 4096` to separate the version change from interruption. Stock v0.12.0 (U), P, Q and T gave
identical token IDs and top-five log probabilities at all 16 steps. A reproduced its own answer. In all
eight two-request runs above, the long answer matched the standalone answer on its own build.

[Standalone and interrupted hashes](parity/long-admission.json) · [Other quality checks](quality.md)
