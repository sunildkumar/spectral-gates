# SDL final project blog draft

The [post](./_posts/2026-04-27-spectral-gates.md) follows the official [ICLR 2026
Blog Track starter](https://github.com/iclr-blogposts/2026/blob/2fa70f963f227b82dc499c3cf43c3252149889c0/_posts/2026-04-27-distill-example.md).
The working draft uses the starter's April 27 filenames and the Distill layout.
For course submission, use the December 15 filenames and follow the course
repository's own template and checks.

For a portable HTML reading copy without the Jekyll site, run these commands from
the repository root. The preview needs Pandoc and embeds the figures. The
matplotlib version is pinned for local figure regeneration.

```sh
uv run --isolated --with matplotlib==3.10.8 python science-dl/final-project/blog/make_figures.py
uv run --isolated --with pyyaml==6.0.3 python science-dl/final-project/blog/preview.py .build/sdl-final-blog/preview.html
```

## Course submission

**Deadline is Tuesday, December 15, 2026 at 5:00 p.m. ET.** The report PR must
be open and passing **PR Validation** by then. Course staff merge the PR and
the post appears on the showcase. [Course repository and instructions](https://github.com/Ced3-han/SDL26Fall-FinalProject#readme) · [Published showcase](https://ced3-han.github.io/SDL26Fall-FinalProject/)

Use the [course demo post](https://github.com/Ced3-han/SDL26Fall-FinalProject/blob/main/_posts/2026-12-15-group01-demo-scaling-laws.md)
and the [rendered Distill reference](https://ced3-han.github.io/SDL26Fall-FinalProject/blog/2026/distill-example/).
The course uses the [ICLR 2026 Blogposts](https://iclr.cc/Conferences/2026/CallForBlogPosts)
Distill / al-folio format. Submit the author's final text from a new branch on a
fork of the course repo, with a PR targeting its `main`. Set the PR title to the
exact slug `2026-12-15-<nyu-netid>-<short-topic>`. Use lowercase letters,
digits, and hyphens. Teams use one member's NetID.

The submission can contain only these paths, with each file under 10 MB.

| Path | Use |
| --- | --- |
| `_posts/<slug>.md` | Distill post |
| `assets/bibliography/<slug>.bib` | References if citing papers |
| `assets/img/<slug>/` | Static figures |
| `assets/html/<slug>/` | Optional interactive figures |

Keep course configuration, workflows, shared templates, and other students'
files outside the change. Use the demo's front matter with the final title,
plain-text description, authors, `layout: distill`, `date: 2026-12-15`,
`future: true`, and `categories: final-project`. Set topic tags and the table of
contents to match the final post. Remove `hidden: true` and rename the bibliography
and figure paths to the same slug. Use `figure.liquid` for static figures and
`relative_url` for optional iframes. Keep the implementation and reproduction
scripts with the code deliverable. Verify that course staff can open the code
link and review any private NYU evidence links before submitting.

Stage the slug files before validating so the local checker sees individual
image files instead of an untracked directory. From the course checkout, run
`bash bin/check_local.sh <slug>` with PyYAML available to Python. For a local
Jekyll preview, the course recommends `docker compose up`. Check math, citations,
figures, and navigation in the rendered post. The course PR runs its own full
Jekyll build and checks that the post rendered at
`/blog/2026/<nyu-netid>-<short-topic>/`. The announced check usually takes
one to two minutes. If it fails, read the bot's report and push the fix to the
same branch. [Student guide](https://github.com/Ced3-han/SDL26Fall-FinalProject/blob/main/docs/STUDENT_GUIDE.md) · [PR Validation workflow](https://github.com/Ced3-han/SDL26Fall-FinalProject/blob/main/.github/workflows/pr-check.yml)

### Draft compatibility check

On December 11, the existing draft's Distill markup was tested in a local
course checkout at `0d8ba7b935101a480b83d038700454e82da2e288`. After changing the
date, removing `hidden: true`, adopting the demo's category and tags, and
renaming the assets for a placeholder slug, the course validator passed all ten
files. All eight image paths and four cited BibTeX keys resolved. The largest
asset was 182,288 bytes. The draft contained 16 distinct links into the private
NYU repository. This check covered the packaged draft's paths, metadata, and
references. Full Jekyll rendering and course PR CI remain to be verified on the
final submission.

## Figure evidence

- Figure 1 uses illustrative values for the three gate families.
- Figure 2 and the appendix use `figure-data/specialist-scores.csv`, extracted from
  the three native assessment tables and their flags at
  [55f8627](https://github.com/sunildkumar/nyu/blob/55f862746a27864c1054fba603fa3943786f352c/science-dl/final-project/results/scaling-progress-2026-10-30/main.tex).
  The plot subtracts the published base score from each method score. The
  transfer table uses the separate historical MC2 cohort reported in
  [2f5438d](https://github.com/sunildkumar/nyu/blob/2f5438d705561fd7da7a75da5e74aa8cb3d3bc4f/science-dl/final-project/experiments/scaling/cross-scale/README.md).
- Figure 3 uses `figure-data/transfer-specialists-0.6b.csv`, the 64 independent-gate
  records for 0.6B extracted from the pinned
  [historical transfer grid](https://github.com/sunildkumar/nyu/blob/2f5438d705561fd7da7a75da5e74aa8cb3d3bc4f/science-dl/final-project/experiments/scaling/cross-scale/cells.jsonl).
- Figure 5 is the archived [gate distribution figure](https://github.com/sunildkumar/nyu/blob/461a9e0ef867604aff728b9273859b2a11b7d2d4/science-dl/final-project/experiments/shared-spectral-components/gate-weight-distributions.png).
- `figure-data/joint.csv` contains `paired_joint_minus.specialist` from the two
  [joint paired summaries](https://github.com/sunildkumar/nyu/tree/1bda9b147e4a0a1c4bc26281d90402e473b9de45/science-dl/final-project/experiments/joint-spectral-gate).
- `figure-data/transfer.csv` contains `median_vs_base` from the
  [held-out median summary](https://github.com/sunildkumar/nyu/blob/7c479f750cdac51a4dc9bb1b379d649366c906c4/science-dl/final-project/experiments/held-out-spectral-transfer/paired-summary.json)
  and `minus_base` for `sparse-held-out` and `union-held-out` from the
  [sparse transfer summary](https://github.com/sunildkumar/nyu/blob/01a68208f049a0d780b866849613b75dd7d59704/science-dl/final-project/experiments/sparse-spectral-transfer/paired-summary.json).
  Figures 4 and 6 multiply those stored score differences and interval limits
  by 100 to display percentage points.
- Figures 7 and 8 are the final full-range and common-budget exports from
  [Ticket 039](https://github.com/sunildkumar/nyu/tree/0058fddd2b93f5b307904e17161193ac8195f42b/science-dl/final-project/experiments/fever-compute).
  The pinned report includes the reproduction command, result hashes, and
  an independent replay of the 600 learned updates and 588 LASER candidates.
