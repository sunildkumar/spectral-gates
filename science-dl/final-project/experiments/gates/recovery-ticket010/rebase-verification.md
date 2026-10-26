# Recovery integration with merged training and evaluation

The question is whether ticket 010's recovery implementation remains compatible
with the merged ticket 008 runner and ticket 009 evaluator. It should: the
runner changes correct applied-learning-rate logging, reject checkpoints that
have exhausted their configured step budget, and retain validation history on
resume. They do not change the recovery objective or Qwen patching.

The checked `origin/main` is
`821494e809660347c3c902007a625b7a1cef63be`. Ticket 010's four commits were
rebased onto that commit. Conflicts affected only the project README and ticket
index; both evaluation and recovery documentation were retained.

With CUDA hidden, the complete project suite passed **233 tests and 11 subtests**
in 43.86 seconds. This includes recovery cache/reduction fixtures, accumulated
updates, checkpoint/resume, completed-budget rejection, learning-rate logging,
and shared evaluation. Ruff lint and formatting passed for the maintained
modules, experiment verification scripts, all tests, and ticket 010's scripts.
The offline lock check passed. Commands use the existing locked general
environment; LASER's environment was not changed.

`qwen_recovery.py`, `fineweb_recovery.py`, `qwen_gates.py`, and
`spectral_gating.py` are byte-identical to the branch before the rebase.
The two untracked continuation and plotting scripts were preserved and excluded
from this verification.

These are CPU integration checks, not a new pretrained recovery measurement.
They establish compatibility with the merged code, not convergence after
additional optimizer steps. Existing GPU evidence keeps its original source
hashes and budgets.
