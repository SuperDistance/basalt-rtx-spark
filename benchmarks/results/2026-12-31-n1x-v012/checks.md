# Build and runtime checks

The [measurement method](method.md) identifies the candidate `ef50968b33`, the two model packs and
their settings. All checks here ran on Windows Arm64 with CUDA 13.5. The tools suite ran before the
test fixture and diagnostic changes. We repeated the server and native suites on this revision. The [quality report](quality.md) compares model output
between builds.

## Native tests

The [CTest record](checks/ctest.json) lists every test, its status and elapsed time. We ran the GPU
tests one at a time on one integrated device. The build enabled `qwen4exp` and `qwen35`.

| Label | Passed | Failed | Skipped | Disabled |
| --- | ---: | ---: | ---: | ---: |
| CPU | 209 | 0 | 1 | 6 |
| GPU | 238 | 0 | 12 | 2 |

The skips include checks that require two GPUs, a driver that cannot page allocations, or a separate
27B pack. The generic session-copy executable cannot start these two packs. Both use their own
startup path. We exercised session copying through that path and ran the program generation test
with each pack specified explicitly. No split pipeline ran on this host.

## Batch and session checks

[Commands, prompt recipe and output](checks/sessions.json) cover an 8,193-token prompt with four
slots, INT8 KV and all experts resident. For each row below, the engine compared 112 windows in a
batch to the same windows run alone. It copied both the current session and the session after
advancing it into each of the other three slots. All 48 rows per run matched on the greedy token,
logits and native log probability. The largest absolute log probability difference was zero.

| Pack | Draft setting | Batch differences | Copied rows differing | Mixed windows differing |
| --- | --- | ---: | ---: | ---: |
| Flash Next | `--spec 8` | 0 / 112 | 0 / 48 | Separate turns |
| Flash Next | `--spec 0` | 0 / 112 | 0 / 48 | 0 / 190 |
| A3B | `--spec 8` | 0 / 112 | 0 / 48 | 0 / 181 |

The mixed check reads a 20,483-token prompt while the three other slots decode. Flash Next with MTP
gives the read and the decodes separate turns. See [cold arrivals](arrivals.md) for coverage of that
schedule. The generation test also compared standalone and served tokens on three prompts per pack.

## Kernel tests and compiler output

The [kernel record](checks/kernels.json) pairs parity logs with separate timing runs for dense tensor
core multiplication, two-pass attention scoring, BF16 hyper-connection prefill and FP4 experts.
These timings describe individual operations. Use the [native results](native.md) or
[HTTP results](README.md) for end-to-end changes.

- At 27,798 rows, the two-step BF16 path took 19,139.3 µs and `gr_up_mix` took 9,820.1 µs
  (18.6 TFLOP/s, 188 GB/s).
- At 32,768 context and 256 queries, the two-pass scorer took 274.8 µs against 210.7 µs for 3xTF32.
  At 262,144 context, the times were 1,871.1 µs and 2,366.7 µs respectively.
- The FP4 test took 8,154.9 µs per layer at 16,739 tokens routed to eight of 256 experts.

The [compiler record](checks/compiler.json) lists isolated compile times for 12 CUDA sources with
`nvcc --time` and `-Xptxas=--warn-on-spills`. The slowest file was `dense_tc.cu` at 19.78 s.
The assembler emitted 14 spill warnings for that file and two each for `qsa_dec_attn.cu` and
`moe_fp4.cu`. We also checked stack frame sizes against the stock 0.12 build on this toolchain.
All 3,114 common kernels had the same sizes. Of 187 entries over the original source limits, 175
reproduced in the stock build and 12 dense specializations matched the previous Spark build.
No previous allowance was lowered. The final object scan covered 3,451 kernels.

## Python tests

With Python 3.13.18, `python -m pytest -q tools -n 4 --dist worksteal` passed 1,074 tests and
560 subtests with 38 skips. The malformed-scale rejection test emitted one overflow warning.
The 38 release-upgrade checks also passed in a separate run.

```text
python -m pytest -q serve/tests -n 3 --dist worksteal -W error::pytest.PytestUnhandledThreadExceptionWarning
```

The server suite passed 3,415 tests and 13,281 subtests with 78 skips. The warning filter makes an
exception in a worker thread fail the test.
