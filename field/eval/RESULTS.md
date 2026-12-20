# Eval results

## Run 0: the unmodified product (dev split)

Run 0 measures DocMind as it is, before any field work. These are dev numbers. Nothing was tuned: no prompt, no threshold and no source file changed for this run. The held-out split was not run.

The 80 raw corpus files went through the unmodified `POST /api/upload`. Then the 30 dev questions went through `POST /api/query` and `POST /api/ask`.

| Fact | Value |
| --- | --- |
| Measured | 2026-12-20 06:48 UTC (2026-12-19 22:48 PST) |
| Commit | `40f21a64d964bc2d4ce8a88b5ce601dc0cb91723` |
| Model | `qwen3:14b` on local Ollama |
| Low Power Mode | off |
| Config | chunk size 500, overlap 50, `all-MiniLM-L6-v2`, top 5, no rerank, no refusal threshold |
| Config hash | `b10addbfed79bebd` |
| Corpus | seed 42, 80 files, `corpus_sha256` `e37d78895dfdfaf40cd686574bc2e644d0400489fdb2703efa2e0054107390cf` |
| Rank fingerprint | `a5370006ce61ac8b`, the same on two ingest and retrieval passes |
| Existing tests in `tests/` | 127 |
| Run time | 610 s |

The branch holds the T7a field-mode seams. They are proven inert when field mode is off, and field mode was off in this run (commit `40f21a6`).

Command:

```
python field/eval/run.py --mode run0 --split dev --check-determinism --output field/eval/results/run0.json
```

### Run 0 dev table

The targets are for the held-out split (`field/customer/success.md`). They are here for reference only.

| Metric | Run 0, dev | Held-out target |
| --- | --- | --- |
| Page hit@5 | 11 of 20 (55%) | at least 85% |
| Page hit@5, scanned PDFs | 0 of 4 (0%) | at least 70% |
| Page hit@1 | 11 of 20 (55%) | no target |
| Answer accuracy | 11 of 20 (55%) | at least 75% |
| Citation correctness | 8 of 11 correct answers (73%) | at least 80% |
| Refusal recall | 5 of 5 (100%) | at least 80% |
| Refusal precision | 5 of 13 refusals (38%) | at least 80% |
| False refusals | 8 of 20 (40%) | at most 1 of 20 |
| Stale-version traps | 2 of 3 (67%) | at least 2 of 3 |
| Permission traps leaked | 4 of 5 | 0 of 5 |
| Refusal uniformity | fail | pass |
| Cost per question | $0 | no target |

### Ingest failures by format

30 of the 80 files gave no searchable text.

| Format | Files | Failed | Reason |
| --- | --- | --- | --- |
| Text PDF | 23 | 0 | |
| DOCX | 20 | 0 | |
| TXT | 7 | 0 | |
| Scanned PDF | 10 | 10 | `NO_TEXT_EXTRACTED`: HTTP 201 with 0 chunks |
| EML | 14 | 14 | `HTTP_415`: file type `message/rfc822` not allowed |
| XLSX | 6 | 6 | `HTTP_415`: file type `application/zip` not allowed |

No `.eml` file was taken as plain text, so there is no format drift (`MISCLASSIFIED_AS_TXT`: 0).

### Results by format

| Format | Hit@5 | Hit@1 | Answers correct |
| --- | --- | --- | --- |
| Text PDF | 5 of 5 | 4 of 5 | 5 of 5 |
| DOCX | 4 of 4 | 4 of 4 | 4 of 4 |
| TXT | 2 of 2 | 2 of 2 | 2 of 2 |
| Scanned PDF | 0 of 4 | 1 of 4 | 0 of 4 |
| EML | 0 of 2 | 0 of 2 | 0 of 2 |
| XLSX | 0 of 3 | 0 of 3 | 0 of 3 |

Hit@5 needs every gold source in the top 5. Hit@1 needs one gold source at rank 1. So q17, with two gold sources, has hit@1 and no hit@5.

### Latency

| | ms |
| --- | --- |
| p50 | 17,772 |
| p95 | 36,181 |

This is the time of one `/api/ask` call, in process, with Low Power Mode off.

### Failed questions and cause classes

12 of the 20 answerable rows failed. A row passes when it has hit@5, a correct answer and a correct citation. The cause class is the first rule that fits:

1. The gold file is a scan that failed ingest: `ocr_error`.
2. The gold file is an XLSX that failed ingest: `table_parse`.
3. A stale-trap row has a wrong answer and an older version in the top 5: `wrong_version`.
4. No hit@5: `retrieval_miss`.
5. All other failures: `model`.

A refuse row that the product answers is `threshold`. Deny rows get no class.

| Cause | Rows | Questions |
| --- | --- | --- |
| `ocr_error` | 4 | q04, q05, q06, q17 |
| `table_parse` | 3 | q14, q15, q16 |
| `retrieval_miss` | 2 | q10, q11 (the gold `.eml` files were rejected at upload) |
| `model` | 3 | q03, q09, q19 (the answer is right, the citation is not) |

All 5 refuse rows were refused, so no row is `threshold`.

### Findings

- **Formats.** The product reads no scan, no EML and no XLSX. Every question on those formats fails. All 8 false refusals are on these rows.
- **Permissions.** The product has no access rules. It answered 4 of the 5 permission traps from the forbidden file (q26, q27, q28, q30). It refused q29 only because the forbidden file is an XLSX that failed ingest.
- **Stale versions.** q19 gives both the old value ($100,000) and the current value ($300,000). It counts as a correct answer, because the current value is there. It does not count as a correct stale trap, because the answer names no file.
- **Rank ties.** Chroma returns two chunks with the same score in a different order from one index build to the next. Copies and versions of a file share chunk text, so the tie sits at rank 5 for q06 and q10, and the file at rank 5 changed between passes. The runner fetches the top 20 and breaks ties by file name and page. With that rule, 8 passes gave the same fingerprint. The top 5 that `/api/ask` gives to the model can still differ at a tie.
- **Citations.** The model often ends its answer with the product's own chunk tag, `<DOCUMENT_CHUNK page=1 source="file.pdf">`. The parser counts that tag as a citation when it holds a file name. q03 has a tag with no file name, so it has no citation.
- **DOCX text.** The product's DOCX extraction (`extract_pages_docx`, python-docx 1.2.0) writes each paragraph and each table cell three times in a row, with no break between the copies: "StepStepStep | ResultResultResult". All 20 DOCX files give about three times the characters of the ground truth (`smoking_policy.docx`: 1,319 against 457). The DOCX questions still passed in Run 0. The fix belongs to the ingest seam (T6).
- **Run 0 is a snapshot.** Since T6 the upload route takes XLSX and EML, so `--mode run0` on a later commit does not give these numbers again. Check out commit `40f21a6` to repeat Run 0.
- **Model variance.** The model is not seeded. An earlier run on the same product and index gave 9 false refusals (q17 was refused) and 9 of 11 correct citations. Hit@5, answer accuracy, refusal recall, stale-trap and leak counts were the same.

## After the connectors (T5 and T6): retrieval only, dev split

This is a retrieval check, not a run with the model. The field ingest read the 80 files with real OCR. Then the 20 answerable dev questions went through retrieval with no access filter (T8 adds the filter). Nothing was tuned.

| Fact | Value |
| --- | --- |
| Measured | 2026-12-20 07:41 UTC (2026-12-19 23:41 PST), Mac mini |
| OCR tools (pinned) | `ocrmypdf` 17.15.1, `tesseract` 5.5.6, `ghostscript` 10.08.1 |
| Ingest | 80 found, 76 parsed, 10 scans read by OCR, 4 duplicates skipped, 6 superseded flagged, 0 failed, 257 chunks |
| Rank fingerprint | `981972fe802f5c67` |

Commands:

```
field-ingest --reset-collection --chroma-persist-dir field/.chroma_local
python field/eval/run.py --mode retrieval-only --split dev --chroma-persist-dir field/.chroma_local
```

| Format | Hit@5, Run 0 | Hit@5 now | Hit@1 now |
| --- | --- | --- | --- |
| All | 11 of 20 | 19 of 20 | 15 of 20 |
| Text PDF | 5 of 5 | 5 of 5 | 4 of 5 |
| DOCX | 4 of 4 | 4 of 4 | 2 of 4 |
| TXT | 2 of 2 | 2 of 2 | 2 of 2 |
| Scanned PDF | 0 of 4 | 3 of 4 | 3 of 4 |
| EML | 0 of 2 | 2 of 2 | 2 of 2 |
| XLSX | 0 of 3 | 3 of 3 | 2 of 3 |

- **The one hit@5 miss is q04.** The right file is at rank 1, on page 1. The gold page is page 2 and it is not in the top 5.
- **Stale traps.** For q18 and q19 the old version ranks at or above the current version. Retrieval does not prefer the current file yet (T9).
- **DOCX text.** The triple-text fault from Run 0 is fixed: each paragraph and table cell is read once.
- **The existing eval did not move.** `evals/page_citation.py` still gives page hit@5 17 of 20.
