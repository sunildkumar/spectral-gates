# 012: Bounded single-matrix gate-training pilot

**Status:** Planned. **Dependencies:** 011 reviewed; 006–009 implemented.

## Goal

Measure whether learned gates generalize beyond the tiny fitting batch and
whether a larger experiment is justified. Compare both formulations with the
base model and the recorded single-matrix LASER reference.

## Scope

- Use the shared CounterFact fitting/validation manifest and selected matrix
  from the preceding checks. Preserve the base checkpoint, frozen original
  spectrum, prompt format, and scoring protocol across methods.
- Before execution, record fitting size, context limit, microbatch/accumulation,
  explicit initialization/temperature, seeds, optimizer/scheduler, evaluation
  frequency, checkpoint selection, and a finite step/GPU-hour budget.
  Start from 011's workable settings rather than a broad tuning sweep.
- Train independent and cutoff gates separately with answer-only cross-entropy
  and no regularization. Match data exposure and explain any budget differences.
- Use 009 for base/LASER comparisons and periodic learned-gate validation.
  Keep the historical LASER calibration-access caveat visible. Never call
  resubsetted validation scores an independently selected LASER baseline.
- Report fitting/validation losses and accuracy, gate trajectories, best versus
  final checkpoint behavior, throughput, peak allocated/reserved VRAM, and
  adaptation/evaluation costs. Include factorization/setup costs separately.
- Retain manifests, configurations, checkpoint references, and reproducible
  commands. Keep weights, datasets, and large artifacts outside ordinary Git.

## Completion criteria

- Produce a concise report for both gate formulations, including null or
  negative findings, possible overfitting, and any failed configurations.
- Explain whether evidence supports a longer run, an initialization/objective
  change, or another selected matrix. Do not interpret gate patterns as
  established semantic roles.
- Test evaluation remains a separate owner-directed decision after configurations
  are fixed; do not repeatedly evaluate test data while refining the pilot.
- Review results before adding larger-model, multi-matrix, regularized, or broad
  hyperparameter-search tickets. Do not launch these automatically.

## Out of scope

An exhaustive search, later model scales, distributed training, new tasks, and
claims of general superiority from a single selected matrix or pilot seed.
