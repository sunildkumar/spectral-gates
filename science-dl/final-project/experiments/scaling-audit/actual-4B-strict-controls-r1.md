# Fresh 4B basis: actual strict controls pass

Independent CPU review of all seven completed forms passes the original required scientific criteria for basis `529d3e42e24332d3f232eea50a31d1786a59b7c3991691fafb6ff1f09adadb98`. The exact reviewed command, model, fixture and source identities match. All210 sealed source files and108 factor files were rehashed after the controls; prior independent source-weight/layout/CPU architecture review remains bound.

The raw review covers280 scored rows across eight tasks, four numerical batches and108 projections in every form. Membership, masks, answer counts, tokenizer identity, scorer arithmetic, MC2 versus supervised-CE accounting, finite tensors/losses/adapters, gate profiles, frozen source/adapter state, zero gradients/updates and final CPU restoration pass. Source-repeat and zero-LoRA tensors and task scores are exact. Dense/factorized reconstructed predictions all match source.

| Required comparison | Maximum valid relative error | Maximum numerical CE difference | Maximum task-row CE difference |
| --- | ---: | ---: | ---: |
| Dense/source | 7.906e-6 | 1.585e-5 | 3.242e-5 |
| Factorized/source | 7.670e-6 | 2.599e-5 | 3.147e-5 |
| Factorized/dense | 9.554e-6 | 3.982e-5 | 2.670e-5 |

The relative limits remain1e-4 for reconstruction/source and1e-5 for factorized/dense; all numerical, row and selection CE limits remain strictly below1e-4. The largest selection-CE difference is1.483e-5. Original strict-allclose diagnostic failures remain10/11/12, and raw `accepted_roundoff=false` remains unchanged. Near-open attenuation effects remain distinct from reconstruction identity checks.

Observed maximum allocated memory is19,520,387,584 bytes (18.18GiB) during factorized/independent forms. This short zero-update observation establishes no training or long-context memory feasibility.

Under root's explicit conditional delegation, a separate immutable [basis-only scientific acceptance](scientific-numerical-acceptance-4B-r1.json) is issued only after this successful raw review. It binds all108 factor paths/hashes, source/model/fixture identities, raw evidence and independent readers. Root must review the actual artifact before dependent GPU work; no4B training/campaign is approved, and the first1.7B full-fit audit remains a campaign gate. Prior4B factors remain unaccepted and unchanged.

[Raw review](actual-4B-strict-controls-r1.json), readers/logs/hash proof and acceptance receipt: shared `scaling/audit/review-v34/`.
