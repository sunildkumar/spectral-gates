# Exact 4B strict-control plan review

CPU review passes for plan SHA256 `d5c7c100fed642209e7ba484f3230fa22fb3a9d7dda3c473dabc3365a04c2330`. All nine referenced files and 210 sealed source files match. The previously reviewed fresh 108-factor basis is reused without another model/factor load. The old and new fixture bundles differ only in basis identities; numerical batches and all 174 tokenizer audit continuations are byte-identical. Shapes, masks, pinned tokenizer, source inputs and scorer protocols remain unchanged.

The exact script requests all seven forms, zero optimizer updates and unchanged strict criteria, with no CE-violation collector. Reviewed helpers retain original matrices and cached factors on CPU, install one execution form at a time, use one-matrix dense reconstruction scratch, and restore CPU residency and source state between forms. Maintained lease and hardware guards remain active.

The static tensor arithmetic, including cutoff temperature/bound buffers, and prior 1.7B measurements verify. Maximum planned device footprint is 24,696,061,952 bytes, leaving 1,061,158,912 bytes below observed nominal capacity. The 3 GiB transient, allocator and context allowances are assumptions, not a GPU measurement or guarantee.

Under root's separate conditional allocation, 028 may launch the exact script once after live device/lease/occupancy, free memory, CPU/NFS admission, input hashes and unique-output checks. Preserve evidence and stop on OOM or a required failure; no automatic retry or precision/rank/sequence change. This review grants no 4B training/campaign or scientific numerical acceptance. The auditor launched no GPU work.

[Machine evidence](4B-strict-plan-review-r1.json) and shared `scaling/audit/review-v28/` bind the exact plan and reader.
