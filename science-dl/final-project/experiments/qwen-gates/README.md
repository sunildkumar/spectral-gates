# Qwen spectral-gate reconstruction results

These checks measure how closely spectral replacements reproduce the original
Qwen3-0.6B Base model when every gate is set to one. The dense-reconstruction
comparison helps determine whether a discrepancy originates in the SVD factors
or in evaluating those factors as separate matrix multiplications.

| File | Contents |
| --- | --- |
| [verify.json](verify.json) | Target projections and gate settings used for the pretrained check |
| [verification-gpu0.json](verification-gpu0.json) | Pretrained reconstruction errors, exact token inputs/masks, numerical settings, and factor provenance |
| [numerical-isolation-gpu0.json](numerical-isolation-gpu0.json) | Original, dense-reconstructed, and factorized logit comparisons |
| [diagnose_reconstruction.py](diagnose_reconstruction.py) | Script that reproduces the three-model comparison from a verification report |

The [usage guide](../../QWEN_GATES.md) documents environment setup, API usage, and
commands to regenerate the reports.

## Pretrained model and execution settings

Model and tokenizer were pinned to
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The check selected layer 0 `gate_proj` with independent gates and layer 1
`down_proj` with a cutoff gate: 1,024 independent parameters plus one cutoff
parameter. These targets exercise configuration and numerical behavior; their
selection makes no claim about task performance.

Execution used physical GPU 0, an RTX 4090 with UUID
`GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`, exposed as logical `cuda:0`.
The runtime was PyTorch `2.8.0+cu126`, CUDA 12.6, and Transformers `4.57.6`.
Weights and activations were FP32, with eager attention, deterministic algorithms,
seed 0, disabled TF32, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Cached model/tokenizer files were loaded
with downloads disabled. Both decompositions used the CUDA `gesvd` driver.

## Reconstruction errors

Both selected weights passed the `1e-5` relative Frobenius reconstruction guard:
layer 0 `gate_proj` error `5.05e-6`, layer 1 `down_proj` error `5.69e-6`.
Every selected projection-output comparison passed the elementwise threshold
`abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`; the maximum absolute
projection-output difference was `1.53e-5`.

| Input case | Maximum absolute logit difference, all positions | Maximum absolute logit difference, valid tokens | Strict all-position result |
| --- | --- | --- | --- |
| Ordinary | 4.48e-5 | 4.48e-5 | Pass |
| Left padding with mask | 9.35e-5 | 9.35e-5 | Pass |
| Right padding with mask | 2.89e-4 | 9.35e-5 | **Fail** |

For right padding, 881 of 2,430,976 logit elements violated the elementwise
threshold. Every violation occurred at an excluded padding position; none occurred
at a valid token. The full-tensor relative logit error was `4.24e-6`. The primary
command exited unsuccessfully and its report retains `passed: false`.

## Dense reconstruction versus factorized execution

A second check compared the unmodified model with dense linear layers containing
`U diag(s) Vh` and with the all-open spectral layers. Inputs and masks were taken
from the pretrained report. The recomputed factors had identical hashes, and
repeated unmodified-model passes were bitwise identical in all three cases.

Dense reconstruction also exceeded the original threshold only at right-padding
positions: maximum absolute logit difference `3.35e-4`, with 1,651 violations and
zero valid-token violations. Factorized versus dense execution passed the
threshold in every case; the right-padding maximum difference was `5.87e-5`.
The diagnostic restored the selected original weights exactly. The saved replay
script reproduced these measurements.

This supports amplification of small FP32 SVD reconstruction errors at padded
positions rather than an error unique to the factorized forward pass. The
padding-only discrepancy is accepted as nonblocking for the masked objectives
under the [documented acceptance decision](../../QWEN_GATES.md#acceptance-decision-masked-padding).
That decision preserves the strict failure and requires valid-token fidelity.
These checks measure numerical reconstruction, not learned-gate task performance.

## CPU validation

The combined integration/data suite passed **164 tests and 11 subtests**, with
Ruff lint and formatting passing. It used the locked CPU dependencies, PyTorch
`2.14.1+cpu` and Transformers `4.57.6`, with CUDA hidden. CLI tests use CPU mocks
for pretrained loading and device transfers; they check options, report writing,
restoration, and failure exits. CLI help and refusal without the execution flag
were also checked.

The real-architecture CPU fixture uses random weights, seed 0, two transformer
layers, hidden size 8, intermediate size 12, and vocabulary size 17. Its test is
`tests/test_qwen_gates.py::test_real_random_qwen_masking_padding_and_factorized_logits`.

| Input case | Maximum relative weight error | Maximum absolute projection-output error | Maximum absolute logit error |
| --- | --- | --- | --- |
| Ordinary | 4.23e-7 | 7.45e-8 | 7.45e-9 |
| Right padding with mask | 4.23e-7 | 7.45e-8 | 1.49e-8 |
| Left padding with mask | 4.23e-7 | 7.45e-8 | 7.45e-9 |

All random-fixture cases passed the thresholds above. They establish coverage of
the Qwen architecture and masking behavior; pretrained fidelity is established
only to the extent shown by the separate pretrained measurements.
