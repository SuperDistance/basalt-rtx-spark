# Qwen4-35B-A3B alternative packs

[Precision overview](../qwen4-35b-a3b.md)

## EXL3 packs

The [EXL3 pack](../../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack) at 6.08 bpw on an RTX 5080 16 GB (power limit 396 W),
by n-gram table. KLD is the [wikitext KLD](../quality.md#wikitext-kld) gate, 100 chunks, against Unsloth's Q8_0 GGUF, whose own
n-gram table is the Q8_0 one; the EXL3 rounding is the same in all three, so the difference is the n-gram table. The ± is the
95% interval over the chunks.

| n-gram table | From | Pack | KLD, drafting off / DFlash 2 | Same top-1, drafting off / DFlash 2 |
|---|---|---|---|---|
| `EXL3R_8`, 19.4 GiB | the checkpoint | 47.7 GiB with the published pack as BASE | 0.0316 ± 0.0019 / 0.0316 ± 0.0020 | 92.49% / 92.52% |
| IQ4_NL, 10.7 GiB | the published pack | 39.0 GiB | 0.0360 ± 0.0023 / 0.0357 ± 0.0021 | 92.30% / 92.17% |
| Q8_0, 20.3 GiB | the GGUF | 48.6 GiB | 0.0321 ± 0.0021 / 0.0314 ± 0.0018 | 92.50% / 92.84% |

Paired over the same chunks with drafting off, `EXL3R_8` is 0.0005 ± 0.0009 KLD below the Q8_0 table and 0.0045 ± 0.0011 below
IQ4_NL. Decode without drafting is the same for all three: 179-180 tok/s from a short prompt, 161-163 after 126K tokens. With
DFlash 2, `EXL3R_8` decodes 236 tok/s from a short prompt, against 243 with IQ4_NL and 256 with Q8_0 (drafts accepted 65%, 66%
and 71%); after 126K tokens all three are 200-208 tok/s, within run-to-run noise. Decode is 800 tokens at temperature 0, two
runs of each pack in ABCCBA order on one build, with the same expert placement.

## STQ packs

Community [STQ-Trellis `v8` packs](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (`v3` lineup) keep the published pack's non-expert weights (`dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP) and quantize routed experts per expert directly from BF16 in the PAIR1 format (2.00 to 4.00 bpw) on a single GPU. At `4.000 bpw`, STQ improves on the published NVFP4 pack in both KLD (`0.0628` vs. `0.0721`) and routed-expert VRAM footprint (`15.15` vs. `16.88 GiB`), while the `2.000–3.000 bpw` tiers trade KLD for `6–16 GB` single-GPU footprints. Scored with `--kv fp16` to isolate weight quantization error from KV cache rounding (`--kv int8` is recommended for serving in [the model guide](../../models/qwen4-35b-a3b.md#community-stq-packs)) over the whole [quality suite](../quality-suite.md) (`417` conversations, `205,459` assistant rows, same BF16 reference in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)):

| Pack | Avg bpw | Experts | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published `NVFP4` pack (above) | ~4.5 | 16.88 GiB | 0.0721 ± 0.0037 | — | — | 93.71 ± 0.25% | 1.0473 |
| `Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt` | 4.000 | 15.15 GiB | 0.0628 ± 0.0031 | 0.0004 | — | 94.03% | 1.0384 |
| `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt` | 3.000 | 11.40 GiB | 0.1117 ± 0.0055 | 0.0007 | — | 91.95% | 1.0928 |
| `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` | 2.750 | 10.46 GiB | 0.1334 ± 0.0064 | 0.0009 | — | 91.14% | 1.1199 |
| `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` | 2.500 | 9.52 GiB | 0.1656 ± 0.0080 | 0.0012 | — | 90.15% | 1.1584 |
| `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` | 2.000 | 7.65 GiB | 0.2624 ± 0.0120 | 0.0027 | — | 87.32% | 1.2834 |

Reproduce any row against `ref_qwen4_35b_assistant.safetensors` with:

```sh
basalt-bench --model Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt --kv fp16 --ple-io ram --quality ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 --quality-role assistant --quality-boot 2000
```

## Native GGUF `UD-IQ4_XS` (fused int8 v2 prefill and `Q4_K` decode tail)

Scored over the full [quality suite](../quality-suite.md) (`417` conversations, `205,459` assistant rows, `--max-context 36864`, all experts resident, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing the fused int8 v2 prompt path and `Q4_K` device-planned decode tail against the MMQ prompt path and host-planned tail on the same `UD-IQ4_XS` pack (`IQ4_XS` gate/up, `Q4_K` down across all 40 layers):

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| MMQ prefill + grouped decode | all 417 convs (205,459 rows) | 0.06702 ± 0.00357 | 93.85 ± 0.25% | 1.04326 ± 0.00253 |
| Fused int8 v2 prefill + `Q4_K` tail | all 417 convs (205,459 rows) | 0.06706 ± 0.00357 | 93.85 ± 0.25% | 1.04337 ± 0.00253 |
| MMQ prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05056 ± 0.00426 | 94.71 ± 0.28% | 1.02763 ± 0.00416 |
| Fused int8 v2 prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05258 ± 0.00403 | 94.47 ± 0.24% | — |

Paired on the same rows, fused int8 v2 against MMQ is `dKLD +0.000039 ± 0.000032` and `dtop-1 -0.005 ± 0.004` points over all 417 conversations (`+0.0020 ± 0.0013` KLD and `-0.25 ± 0.18` points on the 7 long-prompt conversations, 3 lower and 4 higher, within 95% CI); the 410 shorter conversations match identically.

## Native GGUF `UD-IQ3_XXS` (AVX-512 IQ gate/up rows without VBMI)

Scored over the [quality suite](../quality-suite.md) (`410` of `417` conversations, the ones that fit `--max-context 5120`, `201,448` assistant rows, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing `main` (`d45ef318c`) against this change (`3e3c3912e`) on the same `UD-IQ3_XXS` pack, on a CPU with AVX-512 F/BW/VL/DQ/VNNI and no VBMI. Gate/up rows are `IQ3_XXS` in layers 0-23 and `IQ3_S` in layers 32-39 (`IQ4_XS` in layers 24-31, unchanged). The expert cache is capped at `3,000` MiB, so non-resident experts run on the CPU tier: on `main` through the AVX2 rows, with this change through the AVX-512 rows.

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| `main`, AVX2 IQ rows | 410 convs (201,448 rows) | 0.09897 ± 0.00500 | 91.96 ± 0.31% | 1.09643 ± 0.00488 |
| AVX-512 IQ rows without VBMI | 410 convs (201,448 rows) | 0.09923 ± 0.00501 | 91.93 ± 0.31% | 1.09727 ± 0.00508 |

Paired on the same rows, the AVX-512 rows against `main` are `dKLD +0.00026 ± 0.00024` and `dtop-1 -0.036 ± 0.035` points, both within the 95% CI of zero. `IQ2_XXS` and `IQ2_S` are covered by the row-parity tests only.

```sh
basalt-bench --model Qwen4-35B-A3B-UD-IQ3_XXS.basalt --quality ref_qwen4_35b_assistant.safetensors \
  --quality-role assistant --quality-max-context 5120 --quality-boot 2000 -o json -- \
  --kv int8 --spec 0 --max-context 5120 --expert-cache 3000 --adapt-swaps 0
python tools/quality_suite/score.py ref_qwen4_35b_assistant.safetensors \
  --basalt main/conv_*.txt --basalt2 head/conv_*.txt --role assistant --boot 2000
```
