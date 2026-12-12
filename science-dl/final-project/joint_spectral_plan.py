"""Resolve Ticket 036's balanced update budget from accepted campaign plans."""

from dataclasses import asdict, replace
from math import ceil

from gate_training import RunConfig
from joint_spectral_schedule import BalancedTaskSchedule
from supervised_tasks import TASKS
from supervised_training import ExposurePolicy

TASKS_PER_BLOCK = 8
EFFECTIVE_BATCH = 128


def resolve_fit(previous, fitting_sizes):
    """Use a shared independent-gate LR and expose every fitting row before stopping."""
    if list(fitting_sizes) != list(TASKS):
        raise ValueError("Expected the eight frozen fitting pools in contract order")
    jobs = [job for job in previous["jobs"] if job["formulation"] == "independent"]
    if not jobs:
        raise ValueError("Expected at least one previously accepted independent-gate job")
    settings = [RunConfig(**job["run_config"]) for job in jobs]
    policy = ExposurePolicy(**jobs[0]["policy"])
    common = {
        "learning_rate",
        "scheduler",
        "optimizer",
        "initialization_seed",
        "training_seed",
        "shuffle_seed",
        "warmup_steps",
        "max_grad_norm",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
    }
    for setting, job in zip(settings, jobs, strict=True):
        if (
            setting.microbatch_size * setting.accumulation_steps != EFFECTIVE_BATCH
            or any(getattr(setting, key) != getattr(settings[0], key) for key in common)
            or job["policy"] != asdict(policy)
            or job["initialization"] != {"independent_gates": 0.99}
        ):
            raise ValueError("Accepted independent fits disagree on joint-fit settings")

    microbatch = min(config.microbatch_size for config in settings)
    accumulation = EFFECTIVE_BATCH // microbatch
    total_rows = sum(fitting_sizes.values())
    resolved = policy.resolve(total_rows, microbatch, accumulation)
    cadence = _complete_block(resolved["validation_steps"])
    coverage_step = TASKS_PER_BLOCK * ceil(max(fitting_sizes.values()) / EFFECTIVE_BATCH)
    max_steps = _complete_block(resolved["max_steps"])
    if max_steps < coverage_step:
        raise ValueError("The balanced fit budget cannot visit every fitting example")
    grace_examples = coverage_step * EFFECTIVE_BATCH
    # Ensure the first eligible early stop follows full fitting coverage.
    policy = replace(policy, grace_epochs=grace_examples / total_rows)
    config = replace(
        settings[0],
        microbatch_size=microbatch,
        accumulation_steps=accumulation,
        max_steps=max_steps,
        validation_steps=cadence,
        save_steps=cadence,
        save_total_limit=2,
    )
    schedule = BalancedTaskSchedule(fitting_sizes, EFFECTIVE_BATCH, max_steps, config.shuffle_seed)
    return {
        "run_config": asdict(config),
        "policy": asdict(policy),
        "effective_batch": EFFECTIVE_BATCH,
        "coverage_step": coverage_step,
        "updates_per_task_at_ceiling": max_steps // TASKS_PER_BLOCK,
        "examples_at_ceiling": len(schedule),
        "fitting_sizes": fitting_sizes,
    }


def _complete_block(steps):
    return TASKS_PER_BLOCK * ceil(steps / TASKS_PER_BLOCK)
