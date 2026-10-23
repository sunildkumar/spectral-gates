# LASER source paper

**The Truth is in There: Improving Reasoning in Language Models with
Layer-Selective Rank Reduction**, Pratyusha Sharma, Jordan T. Ash, and Dipendra
Misra. Preserved version: arXiv:2312.13558v1, submitted December 21, 2023;
retrieved October 22, 2026. This is the versioned arXiv preprint, not a separately
retrieved conference proceedings edition.

- [Original PDF](laser-arxiv-2312.13558v1.pdf): unchanged download, 22 pages,
  including references and appendices A-E.
- [Agent-readable text](laser-arxiv-2312.13558v1.txt): UTF-8 extraction of all
  22 PDF pages, with explicit `===== PDF page N / 22 =====` markers. Search this
  file first to locate passages, then inspect the corresponding PDF page for
  equations, plots, numerical comparisons, and table structure.
- Official sources: [version record](https://arxiv.org/abs/2312.13558v1),
  [PDF](https://arxiv.org/pdf/2312.13558v1), and
  [experimental HTML](https://arxiv.org/html/2312.13558v1).

## Extraction and limits

The text is an automatic extraction, not a summary, transcription, or primer.
It retains the extractor's page content and spacing; a provenance header and
numbered page markers were added, and trailing blank space at page ends was
removed. Original prose and extraction errors were not manually rewritten.

Plain text supports direct search and selective reading without depending on
a Markdown renderer. Figure graphics are absent, and mathematical symbols,
equation positioning, reading order, and table alignment can be imperfect.
The experimental HTML was considered but not archived because some figure
graphics are absent there too. The original PDF is the authoritative local
reference for resolving extraction ambiguity.

Extraction command (Xpdf `pdftotext` 4.05):

```sh
pdftotext -layout -enc UTF-8 laser-arxiv-2312.13558v1.pdf extracted.txt
```

Split the resulting text on form-feed characters (`\f`) to recover the 22 page
blocks, then add the header and page markers used in the saved text. No OCR was
used. Validation confirmed nonempty text on every page and the presence of the
main sections, references, and appendices through E.4. PDF pages 1 and 3 were
rendered and visually checked; this is not a manual proofread of the extraction.

## Retrieval integrity

SHA-256 of the unchanged downloaded PDF:

```text
a72b9763181e63affca2f3d62a17fbe6d4d7980fe742e2ae1cd6e90101180ff2
```

SHA-256 of the saved text, including its header and page markers:

```text
0dee921fda5cb0b5db08adb66fda69f7f458e4ab293fe26e43a57ba2a387d939
```
