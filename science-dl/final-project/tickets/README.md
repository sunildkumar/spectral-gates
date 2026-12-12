# Implementation tickets

These tickets organize the implementation work following submission of the proposal.
Keep the initial scope small; add later experiments after reviewing the first results.

| Ticket | Status | Purpose |
| --- | --- | --- |
| [001: LASER on Qwen3-0.6B Base](001-laser-qwen-counterfact.md) | Calibration search complete; held-out evaluation pending | Port LASER and evaluate single-matrix rank reductions on CounterFact. |
| [002: Spectral-gating modules](002-spectral-gating-modules.md) | Complete; merged | Implement both gate formulations as reusable PyTorch linear modules. |
| [003: Isolated correctness checks](003-spectral-gating-correctness.md) | Complete; merged | Verify reconstruction, gradients, constraints, and parameter freezing. |
| [004: MNIST reference MLP](004-mnist-reference-mlp.md) | Complete; merged | Train and save a small reproducible reference network. |
| [005: Controlled gate recovery](005-controlled-gate-recovery.md) | Complete; merged | Recover known, representable gate targets with a frozen backbone. |
| [006: Configurable Qwen gates](006-configurable-qwen-gates.md) | Merged; recorded padding-only limitation applies to its verified targets | Declare and validate gate targets; verify faithful Qwen integration. |
| [007: Reproducible training data](007-reproducible-training-data.md) | Complete; merged | Share seeded split manifests and correct answer-only batches. |
| [008: Gate-training runner](008-gate-training-runner.md) | Complete; merged | Train only gates with HF Trainer, logging, and checkpoint/resume. |
| [009: Shared evaluation](009-shared-gate-evaluation.md) | Complete; merged | Evaluate base, LASER, and learned gates with identical scoring. |
| [010: Qwen controlled recovery](010-qwen-controlled-recovery.md) | Accepted learnability scope; merged | One passing fit per gate formulation and objective under revised absolute-error scope; individual failures remain documented. |
| [011: One-batch task learning](011-one-batch-task-learning.md) | Complete; merged | Tiny-batch diagnostics and full-fitting learning; independent gates outperform the LASER search winner on validation. |
| [012: Bounded training pilot](012-bounded-gate-training-pilot.md) | Superseded by 011's full-data extensions | Retain the original pilot plan; no duplicate experiment. |
| [013: Second-matrix learning](013-second-matrix-gate-learning.md) | Complete; merged | Independent gates reach 27.71% validation accuracy at layer 27 up_proj; cutoff reaches 19.88%, with verified artifacts for composition. |
| [014: Combine separate interventions](014-combine-independent-interventions.md) | Complete; merged | Unchanged independent/cutoff pairs reach 31.13%/21.02% validation accuracy; both improve CE and accuracy over their singles, with exact reload and removal checks. |
| [015: Joint two-matrix learning](015-joint-two-matrix-gate-learning.md) | Complete; merged | Joint independent/cutoff pairs reach 32.04%/21.51%; verified comparison, standalone controls and gate-value RMSE are recorded. |
| [016: All-MLP gate learning](016-all-mlp-gate-learning.md) | Experiments complete; awaiting PR review | Fitting-selected independent/cutoff gates reach 48.19%/25.92% validation accuracy; independent stops at owner request, cutoff at its fitting plateau. |
| [017: Evaluation suite and FineWeb data](017-evaluation-suite-and-fineweb-data.md) | Prepared; CPU verified; awaiting review | Frozen eight-task protocols and grouped monitoring pools; 32,768/2,048 document-disjoint FineWeb train/validation documents. |
| [018: Base-model suite baseline](018-base-model-evaluation-suite.md) | Measured; verified; awaiting review | Eight-task macro score 46.95824; FineWeb CE 3.06071 on all 1,430,285 targets; immutable baseline and reusable LM evaluator. |
| [019: Multi-dataset callback](019-multidataset-evaluation-callback.md) | Planned; uses 016–018 | Track per-task, aggregate and LM metrics during training. |
| [020: FineWeb next-token training](020-fineweb-next-token-gate-training.md) | Planned; after 016–019 | Train gates on generic text and measure downstream transfer. |
| [021: Supervised training audit](021-supervised-training-audit.md) | Implemented; verification complete, awaiting review | Measured throughput, shared task-validation selection/stopping, and bounded verified CounterFact pilots. |
| [022: Supervised task contracts](022-supervised-task-data-contracts.md) | CPU complete; awaiting review | Shared gold-response adapters and frozen roles, aligned Bios groups, TruthfulQA pointwise CE/MC2 scoring, common transfer exclusions and matched baseline reuse plan. |
| [023: Eight-task gate training](023-supervised-eight-task-gates.md) | Complete; 16/16 fits verified, PR #94 awaiting owner review | Both gate formulations, matched controls, uncertainty/cost and consolidated checkpoint registry; no merge performed. |
| [024: LoRA baseline](024-supervised-lora-baseline.md) | Complete; 8/8 fits verified, PR #95 awaiting owner review | PEFT rank-one LoRA, matched gate comparison, per-evaluation plots, costs and selected-checkpoint registry; no merge performed. |
| [025: Cross-task transfer](025-cross-task-transfer.md) | Planned; after 024 | Evaluate frozen task-trained models across all destinations, measuring transfer, regressions and intervention similarity. |
| [026: Within-layer intervention geometry](026-layerwise-intervention-geometry.md) | Executed; PR #99 awaiting review, unmerged | All 168 fixed comparisons and 336 raw/pattern views, exact distances and projection-fidelity diagnostics; [results](../experiments/intervention-geometry/results.md). |
| [027: Model-configured supervised runner](027-model-configured-supervised-runner.md) | Planned | Reuse one verified runner across 0.6B, 1.7B and 4B, with discovered targets and immutable model identities. |
| [028: Scaling model preparation](028-scaling-model-preparation.md) | Planned | Prepare full SVDs and qualify numerics, precision, memory and throughput for 1.7B/4B. |
| [029: Independent scaling training audit](029-independent-scaling-training-audit.md) | Planned | Independently review correctness, convergence, stopping and practical efficiency throughout both campaigns. |
| [030: Qwen3-1.7B scaling campaign](030-qwen3-1.7b-supervised-scaling.md) | Planned | Run 24 task-specific fits and all three 8×8 transfer matrices with matched controls. |
| [031: Qwen3-4B scaling campaign](031-qwen3-4b-supervised-scaling.md) | Planned | Instantiate the same reviewed protocol at 4B with size-specific qualification and bounded LR pilots. |
| [032: Cross-scale comparison](032-cross-scale-adaptation-comparison.md) | Planned | Compare own-task gains, interference, regressions and costs across three sizes. |
| [033: Shared spectral components](033-shared-spectral-components.md) | CPU analysis executed | [Coordinate agreement and held-out fold candidates](../experiments/shared-spectral-components/results.md). |
| [034: Held-out shared spectral transfer](034-held-out-shared-spectral-transfer.md) | Median folds running | Test donor consensus on each held-out task against matched random placement. |
| [035: CounterFact wider spectral gates](035-counterfact-wider-spectral-gates.md) | Planned; on hold | Isolate amplification and sign reversal against a matched attenuation control at 0.6B. |
| [036: Joint eight-task spectral gate](036-joint-eight-task-spectral-gate.md) | Planned | Train one shared [0, 1] gate per size on Qwen3-0.6B and Qwen3-1.7B. |
| [037: Any-donor suppression mask](037-any-donor-suppression-mask.md) | Planned | Zero components below 0.1 in any eligible donor and compare all-task and held-out masks. |
| [038: Sparse majority-consensus gate](038-sparse-majority-consensus-gate.md) | Planned | Test measurable decreases shared by a majority of donors against the full held-out median. |
| [039: FEVER fitting and search compute](039-fever-fitting-search-compute.md) | Results verified | [Four-method FEVER results](../experiments/fever-compute/README.md) and the complete 588-candidate LASER audit. |

## Model scaling: 0.6B → 1.7B → 4B

The owner approved a scaling study with both gate families and rank-1 all-MLP
LoRA, shared infrastructure and an independent training auditor. The sequence is
**027 + 028, reviewed by 029 → 030 → 031 → 032**. Preparation for 1.7B/4B can
overlap runner work once the artifact interface is agreed. One campaign lead owns
the shared queue, one preparation agent owns model/factor artifacts, and one
independent auditor reviews actual code and execution evidence. These roles are
not one agent per GPU.

Qualify 1.7B end to end and audit its first full fits before expanding the method
queues or starting the 4B campaign. Qualified jobs across sizes can then overlap
on separately allocated GPUs; final 1.7B reporting need not block 4B. Reuse the
completed 0.6B scientific results, with a bounded implementation/precision bridge
where needed. There are **48 new full fits and 384 selected transfer cells**
across the two new sizes, plus bounded pilots and matched controls.

Reuse 021–025's data, training/selection and behavioral evaluation protocols.
Do not replay synthetic/MNIST recovery research, single/two-matrix placement
studies, LASER searches or FineWeb training. Observability/geometry is paused.
8B, additional seeds, new ranks/tasks and amplification are outside this phase.
Historical status rows below describe prior plans; verify actual dependency
heads/PR states before implementation rather than assuming they remain current.

These tickets specify the approved direction; this documentation change launches
no agents, claims no GPU leases and runs no experiments. Exact plans and sources
must pass the stated review gates. Never merge dependencies to unblock work,
push main or enable auto-merge; preserve owner review of every PR.

## Follow-up analysis: within-layer intervention geometry

[026](026-layerwise-intervention-geometry.md) provides an exploratory CPU-only
analysis of existing selected checkpoints: compare `gate_proj`, `up_proj` and
`down_proj` across tasks at each of all 28 layers, separately within each gate
family. Raw and RMS-normalized change views
separate strength from pattern; exact-distance checks constrain interpretation
of PCA plots. The [complete navigator](../experiments/intervention-geometry/index.html)
retains every comparison. No new training or model evaluation was performed.

## Next phase: supervised scaling, comparison and transfer

The owner-selected sequence is **021 + 022 → 023 → 024 → 025**. A focused agent
reviewed the existing supervised runner while these tickets were drafted; no GPU
profiling or training was run for that review. The audit found that historical
016 fitting-loss selection deliberately continued after validation peaked.
New supervised runs will use reviewed task-validation policies scaled to dataset
exposure, rather than inherit that historical rule or FineWeb's LM-only rule.

The 017 implementation is merged in
[PR 86](https://github.com/sunildkumar/nyu/pull/86). The 018–020 implementations
are available in unmerged PRs
[87](https://github.com/sunildkumar/nyu/pull/87),
[88](https://github.com/sunildkumar/nyu/pull/88) and
[89](https://github.com/sunildkumar/nyu/pull/89) at planning time. Record reviewed
dependency heads before implementation; this documentation PR does not fold in
their unmerged code or imply a merge. The earlier phase's planned-status text below is
its historical specification, not the current execution queue.

Most task targets are straightforward gold response strings. TruthfulQA fitting
will use the owner's chosen LASER-style true/false statements; MC2 remains its
primary evaluation. Its existing 817-question monitoring pool needs explicit
new fitting/selection/assessment roles. Shared Bios identities also need aligned
splits before cross-task training. See 022 for the full contract and limitations.

Both existing attenuation formulations remain in scope. Suppression versus
amplification is postponed. Creating these tickets does not launch the campaign,
allocate GPUs, merge dependencies or authorize reserved-test scoring.

## Next phase: generic-text learning and transfer

The sequence is **017 → 018 → 019 → 020**. Data/scorer setup in 017 can proceed
while 016 finishes. Callback work extends 016 rather than duplicating it and
uses frozen baselines from 018. Training selects checkpoints by document-disjoint
LM validation loss; downstream task scores remain diagnostics. Pin one primary
metric per task and equal task weights before baseline runs, keeping alternate
TruthfulQA scorings separate. CounterFact's reserved final test stays untouched.
These are planned tickets, not authorization to launch agents or GPU work.

## Next experiments: second matrix, combination, joint learning

Ticket 011's full-fitting extensions covered the pilot originally planned as
012. The sequence is **013 → 014 → 015**: establish learning at the second
matrix, measure composition without updates, then test joint optimization.
Ticket 014's composition and ticket 015's
[joint comparison](../experiments/gates/task-learning/joint/README.md) are merged.
Both learned cutoff and independent gates remain in scope throughout. Review
each result before proceeding; do not presume that composition must improve.
Correct execution with a negative research outcome is distinct from a failed
machinery verification. Keep the existing fitting/validation manifest and
fitting-only checkpoint selection; final-test scoring is a separate decision.
Follow the [shared-server compute guidance](../AGENTS.md#experiment-compute-budgets),
with declared step budgets and no default GPU-hour cap. The remaining tickets
plan work; they do not launch experiments or allocate GPUs.

Following 015, [016](016-all-mlp-gate-learning.md) expands placement to all
MLP projections. It adds near-open initialization with an extended cutoff range,
a reusable callback tracking validation loss/accuracy during training, and a
practical relative fitting-loss plateau rule. Selection and stopping remain
fitting-only, with the owner's final independent stopping decision recorded
separately. Its [completed report](../experiments/gates/task-learning/all-mlp/README.md)
includes the initial/selected/final states, full validation histories, preserved
continuation failure, checkpoint verification and complete ordered gate vectors.

## Completed foundation: dependencies

- 001 (LASER), 002 (modules), and 004 (MNIST reference) were independent workstreams.
- 003 audits the module interface from 002.
- 005 uses 002, passing checks from 003, and the checkpoint from 004.

The module and reference-checkpoint interfaces are implemented and documented.
Reuse them for the next phase rather than designing a general experiment framework.

## Original plan: Qwen gate learning

Tickets 006–012 record the owner's agreed direction on October 24, 2026.
They extend the completed standalone machinery to one Qwen3-0.6B Base matrix
with both gate formulations. Configurable placement supports multiple targets
from the start, while initial learning runs remain single-matrix experiments.

- 006 and 007 can begin independently.
- 008 uses their integration/data interfaces. 009 can proceed alongside 008
  once target loading and partition interfaces are agreed.
- 010 uses 006/008 plus shared manifest conventions from 007. Its implementation
  can proceed alongside 009; both must be ready before the task-learning check.
- Review faithful integration first, controlled recovery second, and one-batch
  task learning third. The bounded pilot was subsequently covered by the
  owner-authorized full-data extension of 011.
- Use explicit data-split manifests across methods, separate split and training
  seeds, and keep the original LASER baseline partition unchanged.
- No gate regularization, larger-model runs, or broad hyperparameter sweeps are
  included. These tickets document work; creating them launches no experiments.

Following review of the completed LASER calibration search, tickets 011/012
start with layer 26 `down_proj` and its beneficial 60%-retained-rank reference.
The first task experiment tests whether a learned cutoff can discover useful
attenuation and whether independent gates can match or improve on that
same-matrix LASER reference. Behavioral improvement, not exact gate recovery,
is the research question; ticket 010 retains its separate controlled-recovery
purpose. Layer 27 `up_proj` is now the selected target for 013.

Implementation status does not imply completed research experiments. Ticket 002
adds module smoke checks; no model training or evaluation was run for that ticket.
Ticket 004 has a completed reference training run; see its linked report for
settings, validation results, and the W&B runs.
Ticket 005 has completed synthetic and MNIST recovery runs; see
[the recovery report](../GATE_RECOVERY.md).
Ticket 001 has [validated calibration and memory checks](../experiments/laser/review-fixes/REPORT.md).
Its full 588-candidate calibration search and final selection are documented in
the [completed run report](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md).
Held-out evaluation remains unrun.
