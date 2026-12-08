# The N1X prompt path

What a prompt costs on the RTX Spark N1X at the 96 GB split besides its layers' arithmetic, and what changed it. Speed figures elsewhere: [performance notes](n1x-performance.md), [GPU power](n1x-gpu-power.md).

## The n-gram table's own copy

Flash-Next reads 16 rows of its 28.8 GB n-gram table from the SSD for every prompt token. The expert source maps the model
file, so Windows opens it through the file cache. That path ran about 100K row reads per second with a disk queue near 10
and most CPU cores busy: a 6.8K-token prompt's first chunk waited 0.90 s on its rows (later chunks hide the wait behind
the one before). The engine now reads an unbuffered copy of the table ([platforms](platforms.md#windows-limitations)).
The wait fell to 0.31-0.36 s. An alternating A/B against the previous build at the 96 GB split, with GPU power drifting
19-47 W, measured the following (means of four):

| Prompt tokens | Read before (ms) | Read with the copy (ms) |
| ---: | ---: | ---: |
| 2K | 1,342 | 1,101 |
| 6.8K | 4,405 | 3,308 |
| 13.6K | 9,296 | 6,470 |

At matched power (35-40 W) the 6.8K and 13.6K reads took 3,811 and 7,400 ms before and 3,413 and 6,521 ms after. The
previous build's arms also drew less GPU power, consistent with its CPU-heavy reads taking from a shared budget. Decode
(95.2 and 95.9 tok/s) and the greedy text are unchanged. A deeper queue (`--ple-inflight` 1024) or more issuing threads
did not change the cached path. The unbuffered path is at the drive's limit: a probe of random 4 KiB unbuffered reads
of the copy reached 133K reads/s from one thread (5.6 us of CPU per read) and 306-314K reads/s from four to eight
threads, and 512-byte reads were no faster.

## Request overhead

A request's first token also waits for the server to hand the engine its prompt, the prefix match and the run, one
command each over the engine's stdin. On Windows the engine polled that pipe at the 15.6 ms system tick, so a short
request spent 66-71 ms beyond its prompt read and generation (median, about 70-token prompts). The pipe is now polled
every millisecond within 2 s of the last command, at the tick when idle: 21-27 ms, and short requests' wall time fell
from about 400 to 360 ms. The idle engine's CPU did not rise (0.8% of a core against 2.0%).

A request that continues a conversation from an idle slot's checkpoint (every thinking turn whose reply was
re-templated) restores the sessions from it and puts the checkpoint into the main session's chain. That was a
host-to-host copy of the 112 MiB GDN state, 31-35 ms of the 35-46 ms restore; the restores themselves (state 2-4 ms,
K/V 2-3 ms) were cheap. The copy was slow for a reason of its own: the checkpoint allocator's forwarding
`construct(p, args...)` made the standard library copy its vectors byte by byte (30-32 ms for 112 MiB, against
4.3 ms for a memcpy into the same pooled block). Without it a copy is one memmove (4.4 ms), which speeds every
checkpoint copy (7a5c886): the slot restore is 8.3-12.9 ms, and a batch admission that keeps the root and turn
checkpoints 70-77 -> 15-21 ms. A request read in its own slot hands its chain back after admission, so its two
checkpoints move instead (9d2ee53): 38-58 -> 3-8 ms. Reuse and replies unchanged. (10b4873 saved the chain's copy
from the device instead; with the memmove it gained nothing and was reverted.)

## Where a prompt chunk goes

One 6.8K-token chunk with every stage synchronized (diagnostic build, about 2.1 GHz), 3.3 s in all:

| Stage | ms | Against the hardware |
| --- | ---: | --- |
| Routed experts | 825-857 | 51 TFLOP/s in the v2 kernel; 26 of 48 layers have IQ2_S gate/up rows, which v2 does not take |
| GDN | 716-744 | projections about 59 TFLOP/s; recurrence about 4.7 ms per layer |
| QSA | 400-409 | projections 161, attention 175 (a block per query and KV head), indexer 32, KV and norms 42 |
| Hyper-connection read and write | 640 | moves the FP32 residual of four streams, at the memory limit |
| PLE rows wait | 310-346 | first chunk only; the drive's random-read limit |
| Combine | 177 | reads ten FP32 expert rows per token |
| Shared expert, router, PLE compute | 120 | |

`mma.sync` peaks at 230 TFLOP/s for int8 m16n8k32 and FP8 m16n8k32 and at 115 TFLOP/s for int8 m16n8k16 and BF16 on
this GPU. The quantized products run at about a quarter of that: each 32-value block's scales are applied with two FP32
FMAs per output after every int8 product. The remaining prompt-speed work is in those kernels.

## The dense projections' copies

The prompt path multiplies every native dense projection (GDN qkv, gate and out; QSA q, k, v and out; the shared
expert) in FP16 and dequantized each one's GGUF blocks into a scratch for every chunk: about 0.45 ms of a GDN qkv
projection at a 110-token chunk, against 0.06 ms for its blocks' bytes. When the VRAM left after loading holds
FP16 copies of them beside every session's KV at full context, the reserve and 2 GiB, the server now makes them once
(300 matrices, 5.42 GiB) and the products read them: the same cuBLAS calls on the same rows, so the same bits (a
fixed 2K-token prompt's greedy reply hashed the same on both builds). A VRAM give-back drops them first. Alternating
A/B, prompt read in ms:

| Prompt tokens | Before | With the copies |
| ---: | ---: | ---: |
| ~110 | 194-215 | 158-176 |
| ~420 | 318-338 | 283-296 |
| ~2K | 1,034-1,063 | 985-999 |

On 0.6.2 the copies never fit on the N1X: four slots' KV at full context (13.7 GiB) is more than the 10.8 GiB the
elastic KV leaves free after loading, so every prompt was dequantized per chunk again. The copies are now made when the
reserve and 2 GiB fit beside them, and the elastic KV takes them back before anything else when a conversation's KV
needs the room (`kv_fit`). They come back between requests once the room is there again with 6 GiB to spare, so the
next KV growth does not drop them at once; on 0.7.1 that is before a request that starts while no slot decodes. The
copies a park dropped come back at the unpark by the first rule, since the VRAM is as it was. `--exp f16_elastic=0`
keeps the old rule. BetterBench 0.6.1 on the N1X with 0.6.2, same build, one run each (not yet run again on 0.7.1):

| | Copies kept by the old rule (none made) | Elastic copies |
| --- | ---: | ---: |
| 2K prompt read | 853 ms | 811 ms |
| C3 first token, median | 433 ms | 396 ms |
| C4 first token, median | 473 ms | 447 ms |
| C4 aggregate | 123.7 tok/s | 126.6 tok/s |

Greedy replies to three prompts and to a 6K-token prompt are the same text with and without the copies.

BF16 copies of the hyper-connection matrices (held as 8-bit copies) did not change the read time at any of these
sizes and were left out.

## The indexer's block scores

QSA's indexer scores every key block for every prompt token with three TF32 products per FP32 product (3xTF32). At
60K-68K context (8,192 queries, about 16K blocks each) one call took 18.7 ms. 16 key tiles per CTA instead of 4 load
each query tile a quarter as often (16.4-16.7 ms); a warp per indexer head that keeps its queries' TF32 parts in
registers, instead of every warp re-splitting all four heads from shared memory, fits three CTAs per SM instead of two
(11.2-11.5 ms). Every score keeps its bits (`qsa_scores_tc_parity` hashes). The scores were about 300 ms of an
8K-token turn at 60K context; the remaining long-context cost is the attention (about 300 ms, a block per query and
KV head) and the top-k (about 50 ms, half the bandwidth floor of reading the scores back).

The int8 attention held 76 KB of shared memory per block (each warp's tile double-buffered, every warp's rows side
by side for the merge): one block per SM. Each warp now stages one tile and the warps add their rows into one set in
warp order, the same sums: 42 KB, two blocks per SM, 2,048 queries at 64K context 5.16 -> 4.40 ms (`qsa_prompt_attn_parity`
hashes unchanged). The GDN prompt recurrence likewise takes the chunk's state by warp shuffles instead of a 32 KB
shared snapshot (2-3% of that kernel, `gdn_chunk_parity` hashes unchanged).
