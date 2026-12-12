# Pilot input proposal preflight

The sealed CPU proposal's identities, 72-candidate search and half-epoch fresh
training bounds verify. Configuration and cost declarations need reconciliation
before final-plan approval. This is a proposal review, not a failed pilot run;
no pilot GPU work is authorized.

The proposal binds the accepted `6ef72ee…` basis, `c075ee9` source/runtime,
contract, full selection roles and bounded325 length audit. The four hardware/
microbatch variants are mutually exclusive placement inputs, not288 launches.
No final queue or execution plan exists. Each task/method has three fresh starts,
the same seeds and effective128, full selection scoring, no assessment scoring,
and primary/CE/earliest-step/lower-LR ranking.

| Item | Sealed declaration / actual behavior | Required final-plan action |
| --- | --- | --- |
| Warmup | Proposal says1; the unchanged sealed planner produces0. `make_plan` uses `RunConfig`'s zero default, and `configure_model_plan` supplies no warmup override. Preview preparation does not check this field. | Explicitly choose/document the policy and verify the actual generated `run_config`. Do not infer a full-fit warmup change. |
| Update cost |3069 main updates; existing worker additionally performs one recovery optimizer update per candidate. | Declare3069fresh+72replay=3141total if preserving worker behavior. The half-epoch bound applies to fresh main training, not duplicated replay work. |
| Fitting diagnostics | No prefix limit is supplied. Initial/final/selected fitting CE each scans the complete fitting role. | Disclose approximately2,384,100 extra forward examples, beyond full selection evaluations, or explicitly freeze the existing diagnostic prefix option. Training/full selection must remain unchanged. |
| Rate rationale | Cutoff is described as position units. Its trained parameter is a scalar logit, with `c=C*sigmoid(q)` and rank gates `sigmoid((c-i)/T)`. | Explain the actual parameterization and the chosen grid; do not imply LR directly measures component-position displacement. |

The rate changes must remain explicit proposals:

| Method | Historical proposal | New proposal |
| --- | --- | --- |
| Independent |0.1,0.3,1.0|0.03,0.1,0.3|
| Cutoff |0.1,0.3,1.0|0.3,1.0,3.0|
| LoRA |0.0001,0.0003,0.001|Unchanged|

Historical warmup was0; advertised new warmup1 is a separate policy choice, not
an inherited setting. Document that these changes are predeclared parameter-grid
choices, without assessment-based tuning or adaptive candidate expansion.
Equal candidate/exposure access does not make numerical learning rates directly
comparable between parameterizations.

Fresh update ceilings per candidate are34/40/35/108/52/5/51/16 for
CounterFact/HotpotQA/FEVER/BiosGender/BiosProfession/epistemic/WikidataQA/
TruthfulQA. Their sum times nine method/rate combinations is3069.
TruthfulQA uses4150 pointwise fitting rows and122 MC2 selection examples,
with877 supervised selection rows; these roles remain distinct.

[Machine findings](pilot-proposal-review-r1.json) bind proposal SHA-256
`6e97f2e3a39a15602abd19db0da6c455076a59d7a6ab4c53b1f8647d5fb56875`,
receipt/source references, exact counts and inspected planner behavior.
Shared evidence: `scaling/audit/review-v23/`.
No model load, tokenization scan, worker change or GPU operation was performed.
Final pilot approval still requires the resolved proposal, completed
qualification, measured hardware/microbatch choice and exact root-reviewed plan.
