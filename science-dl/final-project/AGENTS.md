# Science of Deep Learning final project

Before planning, implementing, or running project work, read
[RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md) for the owner's research handoff,
selected scope, hypotheses, related work, interpretation limits, and open decisions.

The handoff records exploratory ideas, not an approved proposal or experimental
plan. Do not treat its candidates or suggested analyses as settled decisions or
authorization to run experiments. Follow the owner's subsequent instructions and
record agreed decisions separately, with links from the README, as the project develops.

Root repository instructions also apply.

## Coordinating agents

When organizing multiple ticket conversations, read [ORCHESTRATION.md](ORCHESTRATION.md)
for thread discovery, remote app-server fallback, question handling, GPU handoffs,
and dependency branches. Record actual thread IDs with their host; temporary
creation IDs cannot be used for monitoring. Follow its dated handoff links for
existing agents, then verify current state before assigning resources.

## Python execution and one-off dependencies

uv is already installed. Use `uv run`, not bare system `python` or standalone
`pip`, for project scripts and checks. A missing import may mean the command used
the wrong environment, not that the project lacks the dependency.

Maintain two durable environment roles: `.venv` for general work and `.venv-laser`
for the original LASER implementation. Avoid permanent ticket-specific
environments; temporary isolated environments for dependency compatibility tests
are allowed as described below.
The owner approved current PyTorch/Transformers for general work while preserving
LASER's validated versions.

From `science-dl/final-project`, the default `.venv` uses the locked `cuda` and
`dev` groups (PyTorch 2.14.1+cu126 on Linux, Transformers 5.20.2):

```sh
uv run --locked python -c "import torch; print(torch.__version__)"
CUDA_VISIBLE_DEVICES='' uv run --locked pytest -q
```

CPU-only CI uses the same `.venv` role with
`uv sync --locked --no-default-groups --group cpu --group dev`; subsequent
commands must repeat those group flags. CPU/CUDA groups are alternative installs,
not extra environments. Never switch groups while an environment is in use.
GPU permission is separate; follow the current owner-approved allocation rather
than treating historical ticket assignments as permanent reservations.

For a one-off script that needs an additional package, use `--with` to supply it
for that invocation without editing `pyproject.toml` or `uv.lock`. Replace
`your_script.py` with the actual script path:

```sh
uv run --locked --with pypdf python your_script.py
uv run --locked --with "pypdf==6.1.1" python your_script.py
```

Record the package/version in reproducible commands. For maintained project
code, declare required dependencies with `uv add` (or `uv add --group dev` for
development tools) and commit both dependency files. Do not use `--with` to
silently override the project's validated PyTorch/Transformers versions.

### Missing dependencies while jobs are running

Protect running jobs from environment changes; do not restrict new work to the
packages already installed. Never synchronize, switch dependency groups, or
install into an environment used by an active job. On shared storage, this
includes jobs on every host using that same environment path.

First verify the intended interpreter and dependency declarations. If a needed
package is absent, check its compatibility using a pinned
`uv run --no-sync --with "package==version"` invocation or a temporary isolated
uv environment.
For the latter, use a unique scratch path with `uv venv` and `uv sync --locked`
against the intended project configuration; set `UV_PROJECT_ENVIRONMENT` to that
path explicitly. Resolve and test additions there rather than modifying the
active environment. Record commands and actual package versions, including the
core ML stack; do not silently upgrade or downgrade it to satisfy an addition.

Temporary compatibility environments are permitted even when another ticket is
running. Clean them up when no longer used, retaining reproducible dependency
declarations and evidence. For maintained code, use `uv add --no-sync` to prepare
dependency and lockfile changes on the feature branch without touching the
active environment. Test them in isolation and defer synchronization of the
active environment until its users release it. Environment isolation does not authorize
GPU execution or a change to the experimental protocol.

LASER's CUDA runtime uses the separate `.venv-laser` and mutually exclusive
`laser` group. From the project directory:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser" \
uv run --locked --no-default-groups --group laser python your_script.py
```

Add `--group dev` for CUDA-environment tests, or `--with <package>` for a one-off
extra. Never synchronize the default general groups into `.venv-laser` or select
multiple PyTorch groups together. LASER retains PyTorch 2.8.0+cu126 and Transformers
4.57.6. From the repository root, use
`--project science-dl/final-project` and adjust script/environment paths.
See [the environment overview](README.md#python-environments) and
[LASER commands](experiments/laser/README.md#commands) for full setup.
These examples explain environment selection; they do not authorize GPU runs.

## Use established implementations for standard methods

Prefer maintained libraries for established algorithms and infrastructure.
For example, implement the LoRA baseline using Hugging Face PEFT and integrate
it with the shared trainer; do not write replacement LoRA adapters merely
because PEFT is missing from the current environment. A missing package is a
dependency setup problem, not evidence that a custom implementation is needed.

Before substantial implementation, identify the library/API, compatibility
requirements, and how missing dependencies will be tested without disrupting
running work. Custom code is appropriate for the novel research contribution,
necessary integration, or an explicitly requested reference implementation. A
replacement for an established library requires a concrete limitation supported
by inspection or a compatibility test, not convenience or an assumption.

If instructions appear to prevent using the appropriate library, report the
specific conflict to the orchestrator (or owner when working directly) and
resolve it before substituting a custom implementation. Continue independent
work where possible. Authors, reviewers, and orchestrators must check this
implementation choice as well as correctness: passing tests alone do not
justify an unnecessary replacement library.

## Experiment compute budgets

The GPU server is owner-operated and shared with other users; GPU hours are not
a scarce purchased quota. Do not impose arbitrary short wall-clock caps or stop
a useful run solely because an agent invented a time limit. By default, declare
an initial optimizer-step budget, measurement frequency and convergence/stopping
rule, then use the evidence to decide whether more work is justified. Report
elapsed GPU time, but require a wall-clock cap only when the owner requests one
or a concrete operational constraint warrants it. State such a constraint.

Coordinate current GPU assignments and avoid contention or changing another
user's processes/environments. An idle GPU alone is not permission to claim it.
Compute availability does not expand the scientific scope: additional sweeps or
experiments still need authorization. Respect explicit owner limits and preserve
historical budgets in reports; this guidance does not rewrite past run settings.

## Durable code documentation

Write module and script docstrings for a future reader who has not seen the
agent conversation or ticket history. Start with what the file does and why it
exists. For diagnostic or experiment scripts, identify what is compared or
measured, what question that answers, and the main inputs and outputs. Scale
the detail to the file; a clear short paragraph is usually enough.

- Describe concrete behavior rather than repeating a vague filename. For
  example, explain which dense and factorized computations are compared and
  which discrepancies the script measures, rather than saying only
  "diagnose reconstruction" or "replay the bounded comparison."
- Do not use docstrings as handoff notes or execution diaries. Phrases such as
  "after verification," "the primary command," "authorized GPU," and
  "tolerances remain unchanged" depend on missing conversational context.
  Keep temporary execution status and approvals in task discussion. Retain a
  method change in a report only when it is needed to interpret the result.
- Include enduring assumptions or limitations when they explain the code.
  State the actual constraint or link to its maintained definition; do not
  imply the reader already knows a previous setting or result.
- Keep reproducible invocation details in CLI help or a linked README when
  lengthy. A useful command example can supplement the purpose description,
  but must not replace it.

Before finishing, check that the opening docstring lets someone explain the
file's purpose and behavior without reconstructing the agent's work session.

## Verification and experiment reports

### Numerical fidelity allows documented roundoff

All-open spectral reconstruction is approximate in floating-point arithmetic;
bitwise equality with the original dense model is not required. Small differences
at valid tokens can be acceptable too, not only differences at masked padding.
A strict elementwise tolerance violation is a diagnostic to investigate, not
automatically a failed scientific verification or merge blocker.

Use source-repeat, dense-SVD versus source, and factorized versus dense controls
to distinguish numerical reconstruction error from implementation defects.
Report absolute and relative errors, frozen-state integrity, and effects on the
actual loss/predictions. Higher-precision factorization can help diagnose the
cause; it is not mandatory solely to make an `allclose` flag pass. Do not change
the saved basis or baseline precision silently. Acceptance requires evidence
that the discrepancy is harmless for the intended experiment, rather than the
word "small" or a low aggregate weight error alone. Unexplained discrepancies,
nonfinite values, incorrect orientation/scaling/masking, backbone changes, or
effects that could confound the measured learning remain blocking.

The owner accepts documented ordinary floating-point reconstruction error under
this policy. Preserve original thresholds and raw pass/fail flags; separately
state the scientific acceptance decision and its evidence. Do not repeatedly
seek permission for an already explained harmless discrepancy. The failed-check
policy below applies to unresolved required checks, not accepted roundoff.

### Failed verification blocks merging

If any required verification or agreed ticket acceptance criterion fails, lead
the PR description, review verdict, and completion/status message with
**DO NOT MERGE — required verification failed.** Name the failed check and
state the expected result, observed result, evidence location, and next step.
Do not bury this warning beneath passing test counts or implementation progress.
Required checks that were not run, were interrupted, or lack evidence also block
a ready-to-merge recommendation; explicitly report them as unverified.

This applies to authors, reviewers, and orchestrators. Passing unit tests, green
CI, a successful rebase, working infrastructure, or partial experimental success
does not compensate for a failed required recovery or scientific verification.
For example, if four recovery runs are required and only one passes, the ticket
remains incomplete and the PR must not be recommended for merging.

Keep the PR in draft (or return it to draft), mark the ticket blocked/incomplete,
and keep the PR description and result report consistent with the latest
evidence. Preserve the failed measurements and original acceptance criteria.
Do not proceed past a dependent verification gate or describe the work as
"ready," "complete," or having "no blocking issues" while a required check is
unresolved. A valid negative research result can be informative and still fail
the ticket's agreed completion criteria.

Investigate failures rather than dismissing them as floating-point error,
insufficient training, or an overly strict threshold without evidence. Do not
silently relax criteria, substitute an easier fixture, or reclassify a required
check as optional. Propose any change to the owner explicitly. Only the owner's
explicit approval of a revised requirement or a specific exception can lift that
block; document the decision and retain the original failed result. Approval to
investigate or continue training is not approval to merge. Root PR approval
requirements still apply.

### Writing reports

Write for future researchers and maintainers. State the question, expected
behavior and its rationale, method, measured result, and limits of the conclusion.
For example, explain why all-open full-rank spectral gates should reproduce the
base model before reporting whether the comparison passed.

Preserve reproducible settings, acceptance criteria and links to raw evidence,
including failures. Keep API contracts and usage in the maintained guide, results
in the report, and a short problem/change/validation summary in the PR. Link
between them instead of repeating the same narrative. Omit agent handoffs,
permission history, obsolete blockers and intermediate test-count diaries.

### Explaining figures in the final blog post

The owner writes the post. When asked to suggest or review prose, read the
figure and the surrounding section first. Write for a reader seeing the figure
for the first time. Explain what is being counted or compared, point to the
pattern that answers the section's question, and say what it means. Explain an
axis or reference line when it changes how the reader interprets that pattern.
Use the level of detail and vocabulary in the owner's surrounding paragraphs.

For the learned-gate figures, each histogram panel is one task, with a pooled
panel at the end. The independent gates form an uneven U shape. Most components
retain nearly all their strength, while a much smaller group is almost fully
suppressed. The log scale makes that smaller bump visible. The cutoff figure
counts matrices by cutoff position. Its initialization line and the 100% mark
help translate a position into how strongly the components are attenuated.
Check that a reader can follow those two interpretations from the prose and
figures alone.

### Keep research PRs readable without losing evidence

Before requesting review, inspect `git diff --stat` and `git diff --numstat`
against the PR base. Identify whether code, generated JSON/JSONL, or repeated
prose dominates the diff. Reduce review noise before deleting scientific data.

- Store long numeric vectors (for example, gates and gate logits) as one array
  per line inside otherwise readable JSON, rather than one scalar per line.
  For trajectories, consider one record per line in a separate JSONL file,
  following existing archive conventions. Keep component order, numeric
  precision, identifiers, configurations, measurements and failed results.
  Prefer generating this compact representation initially.
- For existing evidence, prefer whitespace-only compaction. Parse every changed
  JSON file and each JSONL record, and verify equality with the pre-change data;
  formatting must not round, drop, reorder or recompute measurements. For a
  format/layout migration, verify equivalent records and update consumers and
  links. Report the actual line-count reduction, not an assumed size reduction.
- Preserve provenance: record original and reformatted file byte hashes and a
  canonical parsed-data digest, with the digest's serialization method stated.
  Historical raw-evidence and executed-source hashes retain their original
  meaning; do not relabel them as hashes of reformatted archives. See ticket
  011's [lossless compaction record](experiments/gates/task-learning/archive-formatting.json)
  for an example of distinguishing these identities.
- Keep one short outcome table and interpretation in the main report, then
  link to detailed studies, per-run evidence and reproduction commands. Keep
  ticket status to outcome and evidence links. The PR description should explain
  the final change, key results/figures, validation and material limitations,
  rather than repeat every report or narrate the agent session.
- Clearly label retained historical configurations, provisional initialization
  labels and obsolete execution blockers. They must not appear to describe
  current behavior or readiness.
- Prioritize archive compaction and documentation deduplication over unrelated
  refactoring of already executed scripts. Moving runtime, plotting or reporting
  helpers can be useful later, but complicates comparison with recorded source
  hashes. Keep such changes separate when they are unnecessary for this PR.

Never make a PR appear smaller by concealing failed checks, removing necessary
evidence, replacing readable artifacts with opaque encodings, or changing
executed source merely to match historical hashes. Summarize the cleanup and
its fidelity checks in the PR; retain substantive code, evidence and figures.

## Proposal authorship

The owner writes the proposal's substantive content in [PROPOSAL.md](PROPOSAL.md).
Agents may advise, brainstorm in chat, audit, and perform administrative work, but
must not draft or rewrite proposal prose. Preserve the owner's wording when
performing requested formatting or later LaTeX typesetting. The final proposal
must fit within 1–2 PDF pages. Do not render or typeset it before the owner asks.

For LASER source evidence, use the local [paper archive](papers/laser/README.md).
Search its page-marked text to find passages, and verify equations, figures, and
numerical or tabular claims against the corresponding original PDF pages.
