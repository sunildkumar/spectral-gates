# Results to present after the 72-fit sweep

This is a writing outline. The main results end with the same-task gains and
explain why most of the remaining experiments focus on independent gates.

## 1. Transfer the trained edits to other tasks

- Ask whether an edit that improves its own task still helps when installed
  unchanged on a different one. Show the spread of off-task gains and losses
  by method and model size. Use the full matrix as a lookup table if needed.
- The grid contains 576 evaluations, including 72 same-task cells. Use only
  off-task cells for the transfer summary and compute changes against each
  evaluation block's own dense control.
- Lead with one mixed row. The 0.6B CounterFact independent gate lowered Bios
  Profession from 79.32% to 12.77%, while improving WikidataQA by 26.5 points.
  Keep this section about reusing a specialist without target-task fitting.

## 2. Train one independent gate on all eight tasks

- Ask what happens when the fitting data for all eight tasks is available.
  Compare one jointly trained gate with the eight same-task specialists and the
  dense base on matched assessment examples.
- Show the small mean gaps to the specialists, −0.88 points at 0.6B and −1.32
  at 1.7B. Then show the task-level differences. At 1.7B, the joint gate scores
  16.11% on HotpotQA, versus 20.05% for the specialist and 16.42% for the base.
- One shared checkpoint stores one gate's worth of parameters. The joint and
  specialist fits had different training exposures.

## 3. Build an edit from other tasks' gates

- Ask what can be reused when target-task fitting data is unavailable. Use
  the learned-gate histograms and the overlap check to motivate the donor
  experiments. Most values stay close to 1, and strong agreement is rare.
- Compare the median, sparse consensus, and union of the other tasks'
  gates at 0.6B. Their average gains over the dense base were +1.99, +2.78,
  and −0.34 points. Show target-level results and the same-task specialist
  reference so the reader can judge what these modest means represent.
- The shuffled controls test whether placement matters at a similar
  attenuation scale. Use the union's drop on Bios Profession as an example
  of why aggressive pooling can backfire.

## 4. Compare fitting and search compute on FEVER

- Return to the intro's search-cost question. Plot best-so-far validation
  accuracy against cumulative fitting or search FLOPs for independent gates,
  rank-1 LoRA, rank-8 LoRA, and composed LASER. Use the common-budget view in
  the main text and retain the full-range figure for the scale of LASER's search.
- All three learned methods surpassed composed LASER's final validation score
  within 2.5 PFLOPs. Rank-8 LoRA reached 80% validation accuracy first among
  the verified runs, at 0.537 PFLOPs. Rank-1 LoRA had the highest held-out
  accuracy among those runs, at 81.16%.
- Add full fine-tuning once verified. Update the ranking, common-budget plot,
  and time-to-target comparison if its result changes them. State which
  operations count on the FLOP axis and report tuning and SVD setup separately.

## 5. Match the parameter budget on FEVER

- Ask what happens when rank-1 LoRA and independent gates each have 86,016
  trainable parameters. Gates cover all 84 MLP projections and LoRA covers
  21 randomly drawn projections per placement. Present the three placements
  individually in one small table.
- The independent gate scored 80.24% and the LoRA placements averaged 79.02%.
  Every paired FEVER accuracy interval for the gate–LoRA difference included
  zero. Describe the gate's higher point estimate and the uncertainty together.

## 6. Measure the cost on ordinary web text

- End the comparison with what happens away from the training tasks. Reuse the
  specialist checkpoints and compare next-token loss on the same held-out
  FineWeb documents. Both independent gates and full-coverage rank-1 LoRA
  raised loss for all eight tasks, with larger increases for gates each time.
- Add the equal-parameter FEVER comparison immediately below it. Gates raised
  loss by 0.193 nats/token, versus 0.004–0.011 across the matched LoRA placements.
  The paired FineWeb intervals all excluded zero. Say that this loss is
  measured while the edit is active. Removing the edit restores the base.

## Short supporting analyses if space allows

- The single-matrix CounterFact reorder and shuffle test fits after the
  cutoff-versus-independent result. It asks whether the placement of the
  same learned values matters. Its scores are on fitting prompts.
- The LASER and LoRA direction comparison fits after the donor-mask results.
  It asks whether the methods act on the same directions. Use signed
  alignment for LoRA and state the random-overlap reference for LASER.
- The wider gate-range pilot can sit in a brief ablation note. It used one
  model size and one previously monitored task.
- The CounterFact split audit supports the methods and limitations. Put the
  grouping and prior calibration exposure there.
