"""Read current Floodcity results and refresh two reviewable LaTeX tables."""

import hashlib
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path("/millcreek/home/sunil/nyu-artifacts/science-dl")
LABELS = dict(
    zip(
        (
            "counterfact",
            "hotpotqa",
            "fever",
            "bios_gender",
            "bios_profession",
            "epistemic",
            "wikidataqa",
            "truthfulqa",
        ),
        (
            "CounterFact",
            "HotpotQA",
            "FEVER",
            "Bios Gender",
            "Bios Profession",
            "Epistemic",
            "WikidataQA",
            "TruthfulQA T/F",
        ),
        strict=True,
    )
)


def read(path):
    return json.loads(path.read_text())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def plan(path, key):
    value = read(path)
    identity = value.pop(key)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if sha(encoded.encode()) != identity:
        raise ValueError("Frozen plan digest mismatch")
    return value, identity


def validate_score(result, *, identity=None, pairs=None):
    if identity is not None and result["identity"] != identity:
        raise ValueError("Assessment identity mismatch")
    rows = result["rows"]
    membership = [(row["example_id"], row["group_id"]) for row in rows]
    if pairs is not None and membership != pairs:
        raise ValueError("Assessment membership differs from the base")
    if not rows or len({example_id for example_id, _ in membership}) != len(rows):
        raise ValueError("Assessment rows are empty or contain duplicate example IDs")
    group_scores = {}
    for row in rows:
        score = row["primary_score"]
        if not 0 <= score <= 1:
            raise ValueError("Invalid score")
        group_scores.setdefault(row["group_id"], []).append(score)
    metrics = result.get("metrics", result.get("reuse", {}).get("matched_metrics"))
    if metrics.get("primary_metric") == "truthfulqa_tf_correct_label_probability":
        score = math.fsum(math.fsum(g) / len(g) for g in group_scores.values()) / len(group_scores)
    else:
        score = math.fsum(row["primary_score"] for row in rows) / len(rows)
    if not math.isclose(score, metrics["primary_score"], abs_tol=1e-10):
        raise ValueError("Row arithmetic differs from reported score")
    return score, membership


def collect_transfer():
    path = ROOT / "ticket034/median-fc0-r1"
    frozen, digest = plan(path / "plan.json", "identity")
    folds = []
    for fold in frozen["folds"]:
        task = fold["task"]
        expected = frozen["audit"]["columns"][fold["variant"]]
        names = ["base", *fold["interventions"]]
        summary, pairs = {}, None
        for name in names:
            p = path / "scores" / task / f"{name}.json"
            if p.exists():
                score, membership = validate_score(
                    read(p), identity=expected["identity"], pairs=pairs
                )
                if len(membership) != expected["rows"]:
                    raise ValueError("Incomplete score rows")
                pairs = membership
                summary[name] = score
        folds.append({"task": task, "scores": summary, "expected": len(names)})
    completion = path / "scores/COMPLETE.json"
    complete = completion.exists()
    if complete:
        receipt = read(completion)
        assert receipt["plan"] == digest and receipt["original_restored"]
        assert all(len(f["scores"]) == f["expected"] for f in folds)
    return {"plan": digest, "folds": folds, "complete": complete}


def assessment(ref):
    raw = Path(ref["path"]).read_bytes()
    if sha(raw) != ref["sha256"]:
        raise ValueError("Assessment archive digest mismatch")
    return json.loads(raw)


def collect_pilot():
    path = ROOT / "ticket035/counterfact-fc2-r1"
    frozen, digest = plan(path / "plan.json", "identity_sha256")
    queue = read(path / "queue.json")
    if queue["plan"] != digest:
        raise ValueError("Queue is bound to a different plan")
    arms = []
    for job in frozen["jobs"]:
        jid = job["id"]
        status = queue["jobs"][jid]["status"]
        root = Path(job["output"])
        arm = {"arm": jid.rsplit("-", 1)[1], "bounds": job["gate_bounds"], "status": status}
        if status == "completed":
            fit = read(root / "report.json")
            if fit["status"] != "completed" or fit["job"] != job or fit["plan"] != digest:
                raise ValueError("Completed fit disagrees with plan")
            if (
                not fit["checks"]
                or not all(fit["checks"].values())
                or fit["assessment_used_for_selection"]
            ):
                raise ValueError("Required scientific checks did not pass")
            base = assessment(fit["base_assessment"]["counterfact"])
            score, pairs = validate_score(base)
            arm["base"] = score
            for key in ("initial", "selected"):
                raw = assessment(fit[f"{key}_assessment"]["counterfact"])
                arm[key], _ = validate_score(raw, identity=base["identity"], pairs=pairs)
            ablation = fit["selected_gate_ablation"]
            arm["clipped_count"] = ablation["changed_gates"]
            if arm["clipped_count"]:
                raw = assessment(ablation["assessment"]["counterfact"])
                arm["clipped"], _ = validate_score(raw, identity=base["identity"], pairs=pairs)
            else:
                assert ablation["assessment_reused"] == "selected_assessment"
                arm["clipped"] = arm["selected"]
            arm.update(selection=fit["selection"], updates=fit["steps"])
        elif status == "running":
            progress = root / "fit/metrics.jsonl"
            if progress.exists():
                rows = [
                    json.loads(line)
                    for line in progress.read_text().splitlines()
                    if line.endswith("}")
                ]
                observations = [
                    {
                        "step": row["validation/step"],
                        "primary_score": row["validation/primary_score"],
                        "selection_ce": row["validation/selection_ce"],
                    }
                    for row in rows
                    if "validation/step" in row
                ]
                if observations:
                    arm["validation"] = min(
                        observations,
                        key=lambda r: (-r["primary_score"], r["selection_ce"], r["step"]),
                    )
        arms.append(arm)
    return {"plan": digest, "arms": arms, "smoke_accepted": (path / "smoke-accepted.json").exists()}


def percent(value):
    return "--" if value is None else f"{100 * value:.2f}"


def delta(a, b):
    return "--" if a is None or b is None else f"{100 * (a - b):+.2f}"


def mean(values):
    return math.fsum(values) / len(values) if values else None


def preamble(ticket, title, subtitle):
    return (
        r"""\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.82in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs,tabularx,xcolor}
\definecolor{accent}{HTML}{1D5063}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.25}
\pagestyle{empty}
\begin{document}
"""
        + f"""{{\\color{{accent}}\\small\\bfseries TICKET {ticket} \\quad QWEN3-0.6B BASE}}\\par
{{\\LARGE\\bfseries {title}}}\\par
{subtitle}\\par
\\smallskip\\hrule\\smallskip
"""
    )


def table(headers, rows, spec):
    br = r" \\"
    return "\n".join(
        [
            rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spec}@{{}}}}",
            r"\toprule",
            " & ".join(headers) + br,
            r"\midrule",
            *[" & ".join(row) + br for row in rows],
            r"\bottomrule",
            r"\end{tabularx}",
        ]
    )


def transfer_tex(snapshot):
    rows, donors, aggregates = [], [], []
    total = sum(f["expected"] for f in snapshot["folds"])
    saved = sum(len(f["scores"]) for f in snapshot["folds"])
    for fold in snapshot["folds"]:
        s = fold["scores"]
        shuffled = [v for k, v in s.items() if k.startswith("random-")]
        random_avg = mean(shuffled) if len(shuffled) == 4 else None
        full = [v for k, v in s.items() if k.startswith("donor-")]
        label = LABELS[fold["task"]]
        rows.append(
            [
                label,
                percent(s.get("base")),
                percent(s.get("open")),
                percent(s.get("median")),
                percent(random_avg),
                delta(s.get("median"), s.get("base")),
                delta(s.get("median"), random_avg),
                f"{len(s)}/{fold['expected']}",
            ]
        )
        if "median" in s and "base" in s and random_avg is not None:
            aggregates.append((s["median"] - s["base"], s["median"] - random_avg))
        if full or shuffled or "median-without-other-bios" in s:
            donors.append(
                [
                    label,
                    f"{len(shuffled)}/4",
                    f"{percent(min(shuffled))}--{percent(max(shuffled))}" if shuffled else "--",
                    f"{len(full)}/7",
                    f"{percent(min(full))}--{percent(max(full))}" if full else "--",
                    percent(s.get("median-without-other-bios")),
                ]
            )
    text = preamble(
        "034",
        "Does shared attenuation transfer?",
        f"Seven-donor median tested on one held-out task per fold. {saved}/{total} scores verified.",
    )
    text += r"\setlength{\tabcolsep}{4pt}" + "\n"
    text += r"\textbf{Held-out assessment scores (\%) and median differences (pp)}" + "\n\n"
    text += (
        table(
            [
                "Held-out task",
                r"\shortstack[r]{Dense\\base}",
                r"\shortstack[r]{All gates\\set to 1}",
                r"\shortstack[r]{Median\\gate}",
                r"\shortstack[r]{Shuffled\\gate mean}",
                r"\shortstack[r]{Median minus\\base (pp)}",
                r"\shortstack[r]{Median minus\\shuffle\\mean (pp)}",
                r"\shortstack[r]{Scores\\verified}",
            ],
            rows,
            "Xrrrrrrr",
        )
        + "\n\n"
    )
    if len(aggregates) == len(rows):
        text += f"Equal-task mean median difference: {delta(mean([a for a, b in aggregates]), 0)} pp vs. base and {delta(mean([b for a, b in aggregates]), 0)} pp vs. shuffle.\n\n"
    if donors:
        text += r"\textbf{Control ranges among scores available so far (\%)}" + "\n\n"
        text += table(
            [
                "Held-out task",
                r"\shortstack[r]{Shuffled gates\\scored}",
                r"\shortstack[r]{Shuffled gate\\score range}",
                r"\shortstack[r]{Single donors\\scored}",
                r"\shortstack[r]{Single-donor\\score range}",
                r"\shortstack[r]{Median score without\\other Bios donor}",
            ],
            donors,
            "Xrrrrr",
        )
    text += r"""

\small Dense base uses the original weights. The all-one control uses the factorized
weights with every gate set to one. The median combines gates from the seven
other tasks. The shuffle mean uses all four rank-matched random controls.
Differences are in percentage points (pp).
For TruthfulQA T/F the score is
mean correct-label probability across questions. Other tasks use their frozen
common-transfer score. Missing values are shown as dashes. Assessment membership
has prior monitoring exposure. All interventions act on 86,016 spectral components.
"""
    return text


def pilot_tex(snapshot):
    arms = snapshot["arms"]
    completed = sum(a["status"] == "completed" for a in arms)
    status = (
        "All three GPU smoke tests passed."
        if snapshot["smoke_accepted"]
        else "Smoke checks are pending."
    )
    text = preamble(
        "035",
        "What do wider gate ranges buy?",
        f"CounterFact pilot. {completed}/3 fits verified. {status}",
    )
    rows, selection = [], []
    control = next(a for a in arms if a["arm"] == "attenuation").get("selected")
    for a in arms:
        chosen = a.get("selection")
        validation = chosen or a.get("validation")
        label = a["arm"].capitalize()
        row_label = label + rf" ${a['bounds']}$"
        rows.append(
            [
                row_label,
                a["status"].capitalize(),
                percent(a.get("base")),
                percent(a.get("initial")),
                percent(a.get("selected")),
                delta(a.get("selected"), control),
            ]
        )
        selection.append(
            [
                label,
                str(validation["step"]) if validation else "--",
                percent(validation["primary_score"]) if validation else "--",
                f"{validation['selection_ce']:.3f}" if validation else "--",
                str(a.get("updates", "--")),
            ]
        )
    text += r"\textbf{CounterFact assessment accuracy (\%)}" + "\n\n"
    text += (
        table(
            [
                "Gate arm and range",
                "Fit status",
                r"\shortstack[r]{Dense\\base}",
                r"\shortstack[r]{Gates before\\training}",
                r"\shortstack[r]{Selected\\checkpoint}",
                r"\shortstack[r]{Selected minus\\attenuation (pp)}",
            ],
            rows,
            "Xlrrrr",
        )
        + "\n\n"
    )
    text += r"\textbf{Checkpoint selection on validation data}" + "\n\n"
    text += (
        table(
            [
                "Gate arm",
                r"\shortstack[r]{Best validation\\step}",
                r"\shortstack[r]{Best validation\\accuracy (\%)}",
                r"\shortstack[r]{Answer cross-entropy\\at best step}",
                r"\shortstack[r]{Total training\\updates}",
            ],
            selection,
            "Xrrrr",
        )
        + "\n\n"
    )
    clipped = [
        [
            a["arm"].capitalize(),
            str(a["clipped_count"]),
            percent(a["selected"]),
            percent(a["clipped"]),
            delta(a["selected"], a["clipped"]),
        ]
        for a in arms
        if "clipped" in a
    ]
    if clipped:
        text += r"\textbf{Selected checkpoint and its clipped ablation}" + "\n\n"
        text += (
            table(
                [
                    "Gate arm",
                    r"\shortstack[r]{Number of\\gates clipped}",
                    r"\shortstack[r]{Before clipping\\accuracy (\%)}",
                    r"\shortstack[r]{After clipping\\accuracy (\%)}",
                    r"\shortstack[r]{Before minus\\after (pp)}",
                ],
                clipped,
                "Xrrrr",
            )
            + "\n\n"
        )
    text += r"""\small Each arm trains 86,016 gate values on the same frozen backbone.
Selection uses validation accuracy, then lower answer cross-entropy, then
earliest step. A running arm's best validation value is provisional.
Assessment scores are shown for completed fits only. Clipping sets negative
gates to zero and above-one gates to one. When zero gates change, the
assessment is identical. Differences are in percentage points (pp). This pilot uses one seed."""
    return text


def update():
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "floodcity-p",
            str(ROOT / "scaling/runtimes/floodcity-peft-0.21.0-r1/bin/python") + " - --read-remote",
        ],
        input=Path(__file__).read_text(),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise SystemExit(result.stderr.strip() or "Could not read Floodcity results")
    snapshots = json.loads(result.stdout)
    for name, kind, render in (
        ("held-out-median-transfer", "transfer", transfer_tex),
        ("wider-gate-counterfact", "pilot", pilot_tex),
    ):
        path = Path(__file__).resolve().parent / name / "main.tex"
        body = render(snapshots[kind])
        old = path.read_text() if path.exists() else ""
        if old.startswith(body + "\n% Snapshot metadata\n"):
            continue
        now = datetime.now(UTC).astimezone(ZoneInfo("America/New_York"))
        new = body + "\n% Snapshot metadata\n"
        new += f"\\par\\vfill{{\\footnotesize Snapshot: {now:%Y-%m-%d %I:%M %p %Z} (America/New\\_York).}}\n"
        new += f"% Frozen plan: {snapshots[kind]['plan']}\n\\end{{document}}\n"
        path.write_text(new)
        print(path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--read-remote"]:
        print(
            json.dumps({"transfer": collect_transfer(), "pilot": collect_pilot()}, allow_nan=False)
        )
    else:
        update()
