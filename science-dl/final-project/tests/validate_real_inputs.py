"""CPU-only small-evidence validation; never collect, publish, or execute a model."""

import json
import os
from pathlib import Path

import summarize_supervised_campaign as r

B = Path(os.environ["NYU_4B_EVIDENCE_ROOT"]).expanduser().resolve()


def hardware_case(folder, review_folder, retirement):
    p = B / "full-fits" / folder
    adopted = r.read(p / "actual-new-hardware-resource-adoption.json")
    proposal = r.read(p / "new-hardware-resource-adoption-PROPOSED.json")
    declared_ref = proposal.get("genuine_B1_ancestor", proposal.get("genuine_B1_original_plan"))
    parent_ref = proposal.get("active_FC0_descendant", proposal.get("active_r55_plan"))
    actual = r.read(p / "plan.json")
    job = actual["jobs"][0]
    binding = {
        "proposal": r.reference(p / "new-hardware-resource-adoption-PROPOSED.json"),
        "review": r.reference(B / "audit" / review_folder / "verdict.json"),
        "admission": r.reference(p / "orchestrator-launch.json"),
        "supersession": r.reference(p / retirement),
        "actual_adoption": r.reference(p / "actual-new-hardware-resource-adoption.json"),
        "hardware_release": adopted["actual_hardware_release"],
        "active_parent_plan": parent_ref,
        "source_adoption": actual["reviewed_source_adoption"],
    }
    row = {"declared_plan": declared_ref, "actual_plan": r.reference(p / "plan.json")}
    return row, binding, r.read(r.checked(declared_ref)), actual, job


CASES = [
    (
        "4B-cutoff-bios_profession-B2gpu0-4090-resource-alternative-r1",
        "4B-cutoff-Profession-B2GPU0-newhardware-exact-plan-r1",
        "root-FC0-Profession-supersession.json",
    ),
    (
        "4B-LoRA-bios_gender-B2gpu1-4090-resource-alternative-r1",
        "4B-LoRA-BiosGender-B2GPU1-newhardware-exact-plan-r1",
        "root-r55-BiosGender-supersession.json",
    ),
]


def lora_case():
    p = B / "full-fits/4B-LoRA-CF-selected-shared-LR-c5-B1gpu1-r5/first1"
    plan = r.read(p / "plan.json")
    job = plan["jobs"][0]
    report_ref = r.reference(Path(job["output"]) / "report.json")
    row = {
        "actual_plan": r.reference(p / "plan.json"),
        "linked_acceptance": r.reference(
            B / "audit/4B-LoRA-firstfit-linked-actual-acceptance-r2/verdict.json"
        ),
        "zero_update_finalization": r.reference(
            B / "full-fits/4B-LoRA-firstfit-finalization-r2/actual-finalization/finalization.json"
        ),
        "controlled_proof_plan": r.reference(
            B
            / "recovery-diagnostics/first4B-LoRA-prefit-prefix-preparation-r2/prefit-prefix-proof-PREPARED-plan.json"
        ),
        "controlled_comparison": r.reference(
            B
            / "recovery-diagnostics/first4B-LoRA-prefit-prefix-proof-PROPOSED-r1/actual-comparison/comparison.json"
        ),
        "prior_failed_proof": {
            "plan": r.reference(
                B
                / "recovery-diagnostics/first4B-LoRA-CPU-investigation-r1/controlled-proof-PROPOSED-plan.json"
            ),
            "verdict": r.reference(
                B / "audit/4B-LoRA-actual-controlled-proof-FAIL-r1/verdict.json"
            ),
        },
    }
    return row, report_ref, r.read(r.checked(report_ref)), plan, job


def truthful_case(method):
    folder = (
        "4B-cutoff-truthfulqa-B2gpu0-4090-resource-alternative-r1"
        if method == "cutoff"
        else "4B-LoRA-truthfulqa-B2gpu1-4090-resource-alternative-r1"
    )
    root = B / "full-fits" / folder
    adopted = r.read(root / "actual-new-hardware-resource-adoption.json")
    admission = r.read(root / "orchestrator-launch.json")
    review_ref = admission["review029"]
    review = r.read(r.checked(review_ref))
    if method == "lora":
        review_ref = review["review"]
    parent_ref = adopted["active_FC0_plan" if method == "cutoff" else "active_r55_plan"]
    binding = {
        "proposal": adopted["proposal"],
        "review": review_ref,
        "admission": r.reference(root / "orchestrator-launch.json"),
        "actual_adoption": r.reference(root / "actual-new-hardware-resource-adoption.json"),
        "supersession": adopted[
            "supersession" if method == "cutoff" else "all_Truthful_retirements"
        ],
        "hardware_release": adopted["actual_hardware_release"],
        "active_parent_plan": parent_ref,
        "source_adoption": adopted[
            "reviewed_source_adoption" if method == "cutoff" else "source_adoption"
        ],
    }
    row = {
        "declared_plan": adopted["genuine_original_B1_plan"],
        "actual_plan": r.reference(root / "plan.json"),
    }
    actual = r.read(root / "plan.json")
    return row, binding, r.read(r.checked(row["declared_plan"])), actual, actual["jobs"][0]


if __name__ == "__main__":
    results = {}
    tmp = Path(__file__).resolve().parent / "hardware-input-bindings"
    tmp.mkdir(exist_ok=True)
    for args in CASES:
        row, binding, declared, actual, job = hardware_case(*args)
        path = Path(tmp) / (job["task"] + ".json")
        path.write_text(json.dumps(binding))
        row["new_hardware_binding"] = r.reference(path)
        results[job["task"]] = r.hardware_adoption(row, declared, actual, job)
    row, ref, raw, plan, job = lora_case()
    _, evidence, costs = r.linked_firstfit(row, ref, raw, plan, job)
    results["lora"] = {
        "native_PEFT": evidence["native_PEFT"],
        "costs": costs,
        "raw_unchanged": r.read(r.checked(ref)) == raw,
    }
    print(json.dumps(results, indent=2))
