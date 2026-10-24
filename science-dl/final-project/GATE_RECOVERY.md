# Controlled gate recovery (ticket 005)

W&B owns all metrics and recovery curves: run
[ticket-005-all](https://forge.coreweave.com/wandb/sunildkumar-nyu/mnist-gate-recovery/runs/tfgivivg),
group `gate-recovery`, project `mnist-gate-recovery`. Every optimization run logs
loss, the full gate vector (`<run>/gate/<index>`), gate error against the known
target, and the cutoff (cutoff formulation) at each logged step, each plotted
against the run's own optimizer-step axis and including the final converged
state even when convergence falls between log intervals. Runs also
write gate checkpoints (`*.pt`, standalone ticket-002 checkpoints with
protocol and result metadata) plus a small `report.json` verification copy to
the local, Git-ignored `results/gate-recovery/` directory; these regenerate on
every run and are not committed.

## Protocol

- **Independent-gate construction:** `W_ref = U diag(s) V.T` is replaced by
  `U diag(2 s g) V.T` with all factors, bias, and every other model parameter
  frozen. The known target is `g_i = 0.5`, which reproduces `W_ref` exactly.
- **Cutoff-gate construction:** target cutoff `0.6 * (r + 1)` at fixed
  temperature `T = 2.0`; frozen reference outputs are generated with that gate
  and recovered from a different initial cutoff. The target is the known
  cutoff-modified network, not the original accuracy.
- **Partitions:** the reference model's 10,000-image validation split is halved
  (seed 20261024) into a 5,000-image fit partition (optimization data) and a
  5,000-image held-out partition (evaluation). The official MNIST test set was
  never accessed.
- **Budget and tolerances** (fixed before the runs, in `config.json`): full-batch
  Adam; reconstruction lr 0.05 (independent) / 0.02 (cutoff scalar), CE lr 0.01;
  max 1,500 steps; convergence when the loss improves by less than a relative
  `1e-9` over 50 steps. Two deterministic gate initializations (0.2, 0.8) and
  two cutoff fractions (0.15, 0.9); synthetic fixtures add a second seed.

## Reproduce

From the repository root, with the main checkout's `.env` (see
[MNIST_REFERENCE.md](MNIST_REFERENCE.md) for credential rules):

```sh
uv sync --project science-dl/final-project --locked
uv run --project science-dl/final-project --locked \
  --env-file <main-checkout>/science-dl/final-project/.env \
  python science-dl/final-project/gate_recovery.py --experiment all
```

`--experiment` accepts `independent-synthetic`, `cutoff-synthetic`,
`independent-mnist`, `independent-mnist-ce`, `cutoff-mnist`, or `all`.
CPU-only; about 90 seconds for all 14 runs.

## Results (October 24, 2026)

| Experiment | Initialization | Steps | Gate/cutoff recovery | Held-out accuracy (base) |
| --- | --- | --- | --- | --- |
| independent-synthetic (x4) | 0.2 / 0.8 x 2 seeds | 707-791 | gate error at most 2.3e-16; output rel. error at most 4.0e-16 | n/a |
| cutoff-synthetic (x4) | 0.15 / 0.9 x 2 seeds | 470-510 | cutoff error at most 5.8e-7; gate error at most 7.2e-8 | n/a |
| independent-mnist | 0.2 | 368 | gate error 2.8e-6; held-out output rel. error 8.5e-7 | 97.14% (97.14%) |
| independent-mnist | 0.8 | 396 | gate error 2.8e-6; held-out output rel. error 8.5e-7 | 97.14% (97.14%) |
| independent-mnist-ce | 0.2 | 1500 | mean gate 0.589 (nonunique; CE does not pin exact gates) | 97.10% (97.14%) |
| independent-mnist-ce | 0.8 | 1500 | mean gate 0.590 | 97.00% (97.14%) |
| cutoff-mnist | 0.15*(r+1) | 1046 | cutoff error 1.4e-5 (77.39999 vs 77.4); held-out output rel. error 4.4e-7 | 97.06% (97.14%) |
| cutoff-mnist | 0.9*(r+1) | 252 | cutoff error 1.9e-4; held-out output rel. error 7.5e-7 | 97.06% (97.14%) |

Reading:

- **Exact parameter recovery** is achieved on well-conditioned synthetic
  fixtures for both formulations, from every initialization, to float64
  precision.
- **Output recovery** on MNIST is near-exact (relative error about 1e-6 on
  held-out data), and held-out classification matches the base model to within
  0.14 points. Gate vectors on MNIST were recoverable here (max error 2.8e-6),
  but recovery is not guaranteed in general because MNIST inputs are collinear;
  the CE runs illustrate the nonunique regime: behavior is recovered (accuracy
  within about 0.1 points of base) without recovering the exact gate vector.
- Frozen factors, biases, and all backbone weights (including `fc2`) were
  verified bitwise unchanged after every run (`frozen_unchanged: true`).
- These runs validate the ticket-002 optimization machinery; they are not
  evidence about learned suppression versus LASER.
