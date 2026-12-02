"""Bind joint gate training to the frozen eight-task fitting and selection roles."""

from gate_evaluation import content_digest
from gate_training import AnswerOnlyCollator
from joint_spectral_schedule import BalancedTaskSchedule, macro_selection
from supervised_campaign import append_json
from supervised_tasks import TASKS, evaluate_task, task_data
from supervised_training import PreparedAnswerCollator
from truthfulqa_tf import aggregate_pointwise


def joint_trainer_kwargs(manifest, pools, tokenizer, config, journal, *, evaluation_batch):
    batch = config.microbatch_size * config.accumulation_steps
    if batch != 128 or config.validation_steps < 8 or config.validation_steps % 8:
        raise ValueError("Expected effective batch 128 and full-block validation cadence")
    fitting = {task: task_data(manifest, pools, task, "fitting") for task in TASKS}
    selection = {
        task: task_data(
            manifest,
            pools,
            task,
            "selection_validation",
            variant="truthfulqa_laser_pointwise" if task == "truthfulqa" else None,
        )
        for task in TASKS
    }
    for task in TASKS:
        fitting_groups = {r["group_id"] for r in fitting[task].supervised}
        selection_groups = {
            r["group_id"]
            for stream in (selection[task].supervised, selection[task].evaluation)
            for r in stream
        }
        if fitting_groups & selection_groups:
            raise ValueError(f"Fitting/selection overlap for {task}")
    sizes = {task: len(data.supervised) for task, data in fitting.items()}
    rows = [
        {**row, "example_id": f"{task}/{row['example_id']}"}
        for task, data in fitting.items()
        for row in data.supervised
    ]
    sampler = BalancedTaskSchedule(sizes, batch, config.max_steps, config.shuffle_seed)
    collator = PreparedAnswerCollator(AnswerOnlyCollator(tokenizer), rows)

    def validate(model, step):
        results = {
            task: score_task(model, tokenizer, data, evaluation_batch)
            for task, data in selection.items()
        }
        macro = macro_selection([result["metrics"] for result in results.values()])
        append_json(journal, {"step": step, "macro": macro, "tasks": results})
        return macro

    return {
        "train_dataset": rows,
        "order_sampler": sampler,
        "data_collator": collator,
        "validation_hook": validate,
        "selection_metric": "primary_score",
        "selection_loss_metric": "selection_ce",
        "metadata": {
            "task": "joint-eight-task",
            "evaluation_partition": "selection_validation",
            "task_identity": {
                task: {"fitting": fitting[task].identity, "selection": selection[task].identity}
                for task in TASKS
            },
            "schedule": {
                "update_counts": dict.fromkeys(TASKS, config.max_steps // 8),
                "fitting_pool_sizes": sizes,
                "global_index_order_sha256": content_digest(sampler.order(0)),
            },
        },
    }


def score_task(model, tokenizer, data, batch):
    result = evaluate_task(model, tokenizer, data, batch_size=batch)
    if result["identity"] != data.identity or [r["example_id"] for r in result["rows"]] != [
        r["example_id"] for r in data.evaluation
    ]:
        raise ValueError(f"Evaluation identity or ordered membership changed for {data.task}")
    if data.task == "truthfulqa":
        aligned = aggregate_pointwise(result["rows"], data.evaluation)
        aligned["metrics"] = result["metrics"] | aligned["metrics"]
        result.update(aligned)
    return result
