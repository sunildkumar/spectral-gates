"""Track configurable spectral-gate fits without uploading model or data files.

The shared Trainer sends scalar diagnostics through this optional metric sink.
Fitting and optional validation-monitor curves use optimizer updates as their
axes; selected-state metrics are logged after fitting-based selection.
Configuration and summary fields are supplied
explicitly, so environment variables and authentication material are never
copied into run metadata. Local scientific evidence remains authoritative.
"""

import os
from pathlib import Path


def start_tracking(config, output, *, project, name, group, mode="online", resume_id=None):
    """Start one run with explicit scalar axes and persistent local sync files."""
    import wandb

    if mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise ValueError("Online W&B tracking requires WANDB_API_KEY; load the project .env")
    directory = Path(output) / "wandb"
    directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=project,
        entity=os.environ.get("WANDB_ENTITY"),
        name=name,
        group=group,
        job_type="full-fitting",
        config=config,
        mode=mode,
        dir=str(directory),
        save_code=False,
        settings=wandb.Settings(disable_code=True),
        **({"id": resume_id, "resume": "must"} if resume_id and mode == "online" else {}),
    )
    run.define_metric("train/step")
    run.define_metric("train/*", step_metric="train/step")
    run.define_metric("model.layers.*", step_metric="train/step")
    run.define_metric("validation/step")
    run.define_metric("validation/*", step_metric="validation/step")
    run.define_metric("fitting/step")
    run.define_metric("fitting/*", step_metric="fitting/step")
    run.define_metric("selected_reload/step")
    run.define_metric("selected_reload/*", step_metric="selected_reload/step")
    for phase in ("training", "selected_reload"):
        for channel in ("lm", "downstream"):
            prefix = f"evaluation/{phase}/{channel}"
            run.define_metric(f"{prefix}/step")
            run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/step")
    return run


def log_gate_profiles(run, handle, phase, step):
    """Publish every ordered component without uploading prompts or checkpoints."""
    import wandb

    rows = []
    for path, module in handle.gated_modules().items():
        for index, (gate, singular) in enumerate(
            zip(
                module.gates.detach().cpu().tolist(), module.s.detach().cpu().tolist(), strict=True
            ),
            start=1,
        ):
            rows.append([path, index, gate, singular])
    # Keep every component without relying on the client's default table row cap.
    if len(rows) > 10000:
        for path in handle.module_paths:
            run.log(
                {
                    "train/step": step,
                    f"profiles/{phase}/{path}": wandb.Table(
                        columns=[
                            "matrix",
                            "component_one_based",
                            "gate",
                            "original_singular_value",
                        ],
                        data=[row for row in rows if row[0] == path],
                    ),
                }
            )
        return
    run.log(
        {
            "train/step": step,
            f"profiles/{phase}": wandb.Table(
                columns=["matrix", "component_one_based", "gate", "original_singular_value"],
                data=rows,
            ),
        }
    )
