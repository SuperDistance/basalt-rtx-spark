# Quality on RTX Spark

These tests compare the previous public ZIP (A) and the 0.12 port (T) against each model's own BF16 reference.
Use the [exact source revisions and pack hashes](method.md#builds-and-inputs) with the per-build commands below.
A smaller mean KL divergence (KLD) is better. Top-1 is the share of positions where the most likely token agrees
with BF16. The perplexity ratio divides the tested perplexity by the BF16 perplexity.

## Flash Next UD-IQ3_XXS

The [WikiText gate](../../../docs/precision/quality.md#wikitext-kld) covers 100 chunks and 25,500 positions.
Values are estimates ± one standard error from 2,000 paired bootstrap draws of whole chunks, seed 0.
Top-1 changes are percentage points. Both per-position TSV files have the same SHA-256.

| Metric | A | T | T minus A |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.1182526 ± 0.0040899 | 0.1182526 ± 0.0040899 | +0.00000000 ± 0.00000000 |
| Top-1 (%) | 88.6352941 ± 0.3567597 | 88.6352941 ± 0.3567597 | +0.00000000 ± 0.00000000 |
| PPL ratio | 0.9906084 ± 0.0039939 | 0.9906084 ± 0.0039939 | +0.00000000 ± 0.00000000 |

[Per-chunk sums and checksums](kld-fn-T/paired.json) · [Invocations and raw result files](kld-fn-T/runs.json)

Reference [flashnext-bf16-base.kld](https://huggingface.co/datasets/jesdga/basalt-kld-bases) with SHA-256
`c4e0221632607324d314556b8813d772867c300454ecdea37f1bf9d5555cf1a9`. Use each ZIP's benchmark and engine. The gate sets the speculative window to 5,
scores three positions together and disables adaptive swaps.

```text
basalt-bench --model <pack> --engine <exe> --gpu 0 --fixtures data/bench --logs <logs> -o json --kld 100 --kld-base flashnext-bf16-base.kld -- --kv int8 --expert-cache 24576 --resident-budget-gib 1 --ple-io direct
```

## Qwen4-35B-A3B NVFP4

The [assistant quality suite](../../../docs/precision/quality-suite.md) covers 417 conversations
and 205,459 assistant positions. It compares the top 256 plus the remaining probability mass.
The uncertainties are standard errors from 2,000 bootstrap draws of whole conversations, seed 0.
Differences use the same draws for both engines. Top-1 changes are percentage points.

| Metric | A | T | T minus A |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.0714544 ± 0.0038004 | 0.0715006 ± 0.0038007 | +0.00004617 ± 0.00004231 |
| Top-1 (%) | 93.6605357 ± 0.2576170 | 93.6600490 ± 0.2576959 | -0.00048672 ± 0.00389888 |
| PPL ratio | 1.0467677 ± 0.0026870 | 1.0468277 ± 0.0026857 | +0.00006006 ± 0.00011139 |

The first 410 files matched byte for byte. All seven differing files came from conversations 410–416
with cold reads of 8,096 to 31,528 tokens. The most likely token changed in 172
assistant positions. Against BF16, T gained 80 matches and lost
81. All three absolute differences were under two paired standard errors.

I reran the seven cases in fresh processes on A, stock v0.12.0 and T. The stock tag does not support
`--ple-io vram`, so all three replays used `--ple-io direct` with the same remaining settings. Both ZIPs
reproduced their own full-run files. Each file from the port also matched stock v0.12.0 byte for byte.
That puts the observed differences between release lines. [Replay settings and hashes](a3-full/long-replay.json)

One position lacked the target in the reference set and is excluded from both perplexity estimates.
The scorer uses the smallest reported log probability when a reference ID is outside the output top 256
and lacks its own target score. It counted 3,742,412 missing reference IDs for A and 3,743,054 for T
before filling in target scores. These counts include many IDs per position. This is a truncated KLD
estimate. For the PPL ratio I also ran the scorer's single-build calculation on T and resampled the
per-conversation NLL sums and eligible row counts together. The paired scorer reports A minus T. The
table above uses T minus A.

[Paired scorer output](a3-full/paired.json) · [Per-conversation sums and paired PPL](a3-full/paired-ppl.json) ·
[Builds, settings and row checksums](a3-full/runs.json)

Reference [ref_qwen4_35b_assistant.safetensors](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/0213ca223ffee2d55c5059f597eb51868a8d8585/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors)
with SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`.

Use the candidate checkout's `tools/quality_suite` scripts for both engines. For collection I appended
`--kv int8 --spec 0 --expert-cache 10240 --resident-budget-gib 1 --ple-io vram` to the engine argument list
in `basalt_score.py` after `--ppl-out <rows>` and required an empty output location. The scoring script is unchanged.
Run the first command once per build. Expand the filenames in conversation order for both inputs to the second.

```text
python tools/quality_suite/basalt_score.py --ref <ref> --engine <exe> --gpu 0 --pack <pack> --max-context 36864 --out <rows> --top 256 --ppl-t 16
python tools/quality_suite/score.py <ref> --basalt A/conv_*.txt --basalt2 T/conv_*.txt --boot 2000 --json paired.json
```

## Greedy and batched output

On each pack T matched the previous ZIP (A) and [stock v0.12.0](stock-archive.json) on three
300-token greedy requests. Flash Next used direct reads throughout. A3B used the GPU table against A
and direct reads against stock. The independent slot check compared 384 solo tokens with 24 batch
runs per pack, with the table on GPU for A3B. [Commands, hashes and output](parity/greedy.json)

These short checks do not imply identical output at all lengths. The standalone 83,260-token
[Flash Next prompt](arrivals.md#a-different-long-answer-across-upstream-versions) gave a different
seventh output token on A. Stock 0.12 and the port matched on all 16 steps.

The prompt scheduling comparisons use P and T on four full-context slots. The 45 inputs cover 32 to 83,260 tokens,
including restored prefixes of 16,406 and 49,981 tokens. All 720 selected tokens and their five returned log
probabilities per step matched. These comparisons use the first 16 outputs from each prompt at temperature zero.
A plus sign in the records means the turn includes the previous reply.

| Pack | Fixed 4,096-token chunk | Automatic | Tile boundaries |
| --- | --- | --- | --- |
| Flash Next | [6 cases](parity/grid4fn-T.json) | [6 cases](parity/gridAutofn-T.json) | [21 cases](parity/gridEdgeFn-T.json) |
| A3B | [6 cases](parity/grid4a3-T.json) | [6 cases](parity/gridAutoa3-T.json) | — |

### Chunk boundaries

A [focused test at a 4,096-row cap](parity/grid-tails-fn-T.json) compares eight more inputs on P and T.
One has 32,817 prompt tokens. Its first 32,810 rows precede a turn checkpoint. Rebalancing them
can shrink the final inner chunk from 2,090 rows to 1,834, across the 2,048-row threshold used by
the upstream build. The port checks both grids against its own cutoffs. These runs matched on
all 128 output tokens and their top-five log probabilities.

The [first NVFP4 test](parity/grid-fp4-T.json) covers five A3B prompts. A
[second test](parity/grid-fp4-exact-T.json) accounts for the checkpoint when targeting the fused
expert cutoff. Prompt lengths 66,566 and 66,567 leave 1,023 and 1,024 rows in the old final chunk.
The [short-read test](parity/grid-short-T.json) sets both the window limit and prefill cap to 4,096
for three Flash Next prompts. A new 4,096-row part could otherwise go through the decode windows.
All three tests matched P at every step, including the returned log probabilities.

Two further tests compare Q and T with MTP on and one other slot already generating. The
[21 boundary cases](parity/grid-mtp-final.json) use a fixed suffix. The
[14 mixed cases](parity/grid-mtp-finalmix.json) vary the body and ending and allow up to 32 new
tokens. The files include the input construction, output and log probability hashes, observed prefill
groups and progress on the busy slot. Together the runs matched at all 780 output positions. A restored
prefix keeps its previous grid. The 20,507-token input keeps its 4,116-row last group on both builds.

These measurements cover particular prompts, placements and precisions. See [arrival checks](arrivals.md) for
the long interrupted prompt and the difference between the two release lines.
