# Spectral Gates: Fine-Tuning by Attenuation

This project studies how much a language model can learn by weakening selected singular components of its MLP weight matrices. The experiments compare two ways to learn these gates on Qwen3 Base models ranging from 0.6B to 4B parameters.

- [Final report](https://sunildkumar.github.io/spectral-gates/) ([source](report/))
- [Project guide and setup](science-dl/final-project/README.md)
- [Training and evaluation](science-dl/final-project/SUPERVISED_TRAINING.md)
- [Experiment records](science-dl/final-project/experiments/)
- [Research notes](science-dl/final-project/RESEARCH_CONTEXT.md) and [tickets](science-dl/final-project/tickets/)

## Finding the code for an earlier run

The experiment records use the original commit IDs. Exporting the project from a larger repository changed those IDs. Search [revisions.tsv](revisions.tsv) for the original ID in the first column and check out the public ID in the second column. For example, to inspect the FEVER compute revision in a fresh clone, run

```sh
git switch --detach "$(awk '$1 ~ /^8a0d4f8/ {print $2}' revisions.tsv)"
```

Use the run's own manifest for dependencies, data, checkpoints and any files drawn from other revisions. Some records refer to external storage. The repository contains code and reports, not the full training artifacts.

The six `archive/` tags preserve development branches outside the main history. The lookup covers 645 exported revisions and two additional original IDs with identical project trees. Historical reports include failed checks and pending qualifications, including shared-baseline and replay checks. See the individual reports for their status.
