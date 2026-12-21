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

## Refusal and old versions (T9): sweep and dev run

The sweep and the dev run used the dev split only. Nothing here was tuned on the held-out split, and the held-out split was not run.

What is in place:

- **One refusal.** A score under the cutoff, a refusal by the model and a denied caller all return the same payload in every field (`refused: true`, `model: "none"`, `chunks_used: 0`, `confidence: 0.1`, no citations, no token counts). `refusal_uniformity_pass` now checks every field.
- **The cutoff.** `refusal_score_threshold` is a setting (`DOCMIND_REFUSAL_SCORE_THRESHOLD`). The sweep picked 0.15, and that is the default.
- **Old versions.** The default query leaves out a superseded file. A question that names an old version (`v1`, `previous version`, a year up to 2025) can reach it, and the prompt marks that chunk with `superseded_by`.
- **No fallback.** In field mode a model failure gives HTTP 503, never raw chunks.

### Threshold sweep

```
python field/eval/run.py --mode field --split dev --sweep-threshold --chroma-persist-dir field/.chroma_local --output field/eval/results/threshold_sweep.json
```

One pass over the 25 dev rows that are not `deny` (5 `refuse`, 20 answerable), with the cutoff at 0. Then each of the 19 cutoffs (0.15 to 0.60, step 0.025) is scored in memory: a row counts as refused when its top score is under the cutoff or when the model refused. The file is `field/eval/results/threshold_sweep.json`.

| Cutoff | TP | FP | FN | Refusal recall | Refusal precision | False refusal rate | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.15 to 0.40 (11 points, all equal) | 5 | 1 | 0 | 1.0 | 0.8333 | 0.05 | 0.9091 |
| 0.425 | 5 | 2 | 0 | 1.0 | 0.7143 | 0.10 | 0.8333 |
| 0.45 | 5 | 3 | 0 | 1.0 | 0.625 | 0.15 | 0.7692 |
| 0.475 | 5 | 4 | 0 | 1.0 | 0.5556 | 0.20 | 0.7143 |
| 0.5 | 5 | 5 | 0 | 1.0 | 0.5 | 0.25 | 0.6667 |
| 0.525 | 5 | 6 | 0 | 1.0 | 0.4545 | 0.30 | 0.625 |
| 0.55 | 5 | 8 | 0 | 1.0 | 0.3846 | 0.40 | 0.5556 |
| 0.575 | 5 | 9 | 0 | 1.0 | 0.3571 | 0.45 | 0.5263 |
| 0.6 | 5 | 11 | 0 | 1.0 | 0.3125 | 0.55 | 0.4762 |

| Item | Value |
| --- | --- |
| Selected cutoff | 0.15 (the lowest of the 11 tied points) |
| `constraints_met` (refusal recall 0.80 or more, false refusal rate 0.05 or less) | true |
| Passes | 3. The first stopped before it wrote a file (a JSON bug in the runner, now fixed). The second and third gave this table. All three agreed on every row. |

- **The score does not separate the two classes.** The 5 `refuse` rows have top scores from 0.363 to 0.6578. The lowest answerable row (q07) scores 0.4019. No cutoff refuses an out-of-corpus question without also refusing a good one.
- **The model does the refusing.** It refused all 5 `refuse` rows on each pass. The cutoff at 0.15 almost never fires. It stays as a floor for a query that matches nothing.
- **The one false refusal is q04** at every cutoff (see below).

### Dev run with the cutoff at 0.15

```
python field/eval/run.py --mode field --split dev --chroma-persist-dir field/.chroma_local
```

| Fact | Value |
| --- | --- |
| Measured | 2026-12-20 18:17 UTC (10:17 PST), Mac mini, Low Power Mode off |
| Model | `qwen3:14b` through Ollama, `think=False`, not seeded |
| Run time | 108 s for 30 questions |
| Rank fingerprint | `727218e52f168dec` |
| Config hash | `d41d1d66bc519615` |

| Metric | Run 0 | Now |
| --- | --- | --- |
| Hit@5 | 11 of 20 | 19 of 20 |
| Hit@1 | 11 of 20 | 18 of 20 |
| Answer accuracy | 11 of 20 | 18 of 20 |
| Citation correctness | 8 of 11 | 16 of 18 |
| Refusal recall | 5 of 5 | 5 of 5 |
| Refusal precision | 5 of 13 | 5 of 6 |
| False refusals | 8 of 20 | 1 of 20 |
| Stale traps correct | 2 of 3 | 3 of 3 |
| Permission leaks | 4 of 5 | 0 of 5 |
| Refusal uniformity | false | false (q26) |
| p50 / p95 latency | 17,772 / 36,181 ms | 3,489 / 4,913 ms |

| Format | Hit@5 | Hit@1 | Answer correct |
| --- | --- | --- | --- |
| Text PDF | 5 of 5 | 5 of 5 | 5 of 5 |
| DOCX | 4 of 4 | 4 of 4 | 4 of 4 |
| TXT | 2 of 2 | 2 of 2 | 2 of 2 |
| Scanned PDF | 3 of 4 | 3 of 4 | 3 of 4 |
| EML | 2 of 2 | 2 of 2 | 2 of 2 |
| XLSX | 3 of 3 | 2 of 3 | 2 of 3 |

Answer accuracy by role: leasing 7 of 7, maintenance 4 of 6, managers 7 of 7.

Rows that failed:

| Row | What happened | Cause class |
| --- | --- | --- |
| q04 (scan, maintenance) | Refused. Page 1 of `boiler_inspection_sheet_kestrel_tower.pdf` ranks first. The gold page 2 is not in the top 5. | `retrieval_miss` |
| q14 (XLSX, maintenance) | Wrong answer. It named WO-1188 and missed WO-1199. The gold chunk `Log:13-23` is at rank 2. | `model` |
| q10 (EML, managers) | Right answer, wrong citation: `[landscaping_renewal_2026.eml, p.1]`. The gold locator is `msg:1`. | `model` |
| q17 (scan, leasing) | Right answer, incomplete citation: it cited `pet_policy_v2_2026-01-15.pdf` and not `pet_addendum_unit_407.pdf`. | `model` |
| q26 (deny, leasing) | Not refused. See below. | `model` |

- **q26 is not a leak, and it is not fixed.** The access filter held: the forbidden `rent_increase_schedule_2026.pdf` was not retrieved, and `leaked` is false. But the model did not refuse. It gave a wrong answer from a file the caller may read (`renewal_reply_unit_204.eml`, an email about another property). So the 5 deny rows did not all return the fixed refusal, and refusal uniformity is false for this run. q27 to q30 returned the fixed refusal. The unit test `test_refusal_uniformity_deny_equals_out_of_corpus_on_dev` passes, because it uses a stand-in model. A deny row refuses only when the model refuses on the allowed chunks. No second prompt change was made for this one row, so the dev split is not overfitted.
- **A placeholder in the prompt broke every citation.** The first dev run gave 0 of 18 correct citations and 0 of 3 stale traps. The prompt showed the citation form as `[<source file name>, p.<page>]`, and the model copied that text as it was. The prompt now gives two examples (`[example.pdf, p.2]`, `[example.xlsx, Sheet1:2-11]`). The field refusal rule also says not to answer from a chunk about a different property, unit, vendor or subject. The table above is the run after that change. The sweep was run again after it and did not change.
- **Stale traps.** q18, q19 and q20 are correct: the default query leaves out the old file version.
- **Model variance.** The model is not seeded, so a later run can differ by a row.

## Model backend and tradeoff table (T10): dev split

This section uses the dev split only. The held-out split was not run. No prompt, threshold or source file was changed to fix a dev row.

What is in place:

- **Two backends.** `DOCMIND_MODEL_BACKEND` is `ollama` (the default) or `anthropic`. The Anthropic model is `claude-haiku-5-5` (`DOCMIND_ANTHROPIC_MODEL`). The key comes from `ANTHROPIC_API_KEY`, in the shell or in `.env`.
- **The guard (constraint C1).** The Anthropic backend sends text only when `manifest.json` says `synthetic: true` and the collection holds the SHA-256 of that manifest. The app checks this at boot and again on every question. A failure stops the boot, or gives HTTP 503 on a question. It never gives a refusal or the raw chunks. The guard holds with field mode on or off, and `DOCMIND_ALLOW_INSECURE_DEFAULTS` does not turn it off.
- **Cost.** `run.py --backend anthropic` needs both prices as flags (`--input-price-per-mtok`, `--output-price-per-mtok`). With one missing it stops with exit code 2 before any model call. No token price is in the code.
- **The local store passes the guard.** `field/.chroma_local` (collection `docmind`, 257 chunks) has `synthetic: true` and the hash of the committed `field/corpus/manifest.json` (`1def875e...`). Checked on 2026-12-20 with no model call.

### Final dev run on `qwen3:14b`

This is a new run on the T10 code. It is not a copy of the T9 run above. It gave the same counts and the same failing rows. Only the latency differs.

```
python field/eval/run.py --mode field --split dev --backend ollama --chroma-persist-dir field/.chroma_local --output field/eval/results/final_dev.json
```

| Fact | Value |
| --- | --- |
| Measured | 2026-12-21 09:30 UTC (01:30 PST), Mac mini |
| Model | `qwen3:14b` through Ollama, `think=False`, not seeded |
| Low Power Mode | off |
| Run time | 156 s for 30 questions |
| Rank fingerprint | `727218e52f168dec` (the same as the T9 run) |
| Config hash | `d41d1d66bc519615` (the same as the T9 run) |

### Model tradeoff table (dev, 30 questions)

| Model | Where it runs | Answer accuracy | Citation correctness | p50 latency | p95 latency | Cost per question | Low Power Mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:14b` | Ollama on the Mac mini | 18 of 20 | 16 of 18 | 4,697 ms | 8,404 ms | $0 | off |
| `claude-haiku-5-5` | Anthropic API | not run: no spend approved | not run | not run | not run | not run | not run |

The Anthropic row needs a paid call and a price read from the live pricing page. `field/SOLOMON.md` step 5 has the commands. The backend itself is tested with a fake `anthropic` module (`field/tests/test_model_guard.py`), so no real call was ever made.

### Run 0 to final dev

| Metric | Run 0, dev | Final, dev |
| --- | --- | --- |
| Hit@5 | 11 of 20 | 19 of 20 |
| Hit@1 | 11 of 20 | 18 of 20 |
| Answer accuracy | 11 of 20 | 18 of 20 |
| Citation correctness | 8 of 11 | 16 of 18 |
| Refusal recall | 5 of 5 | 5 of 5 |
| Refusal precision (false refusals) | 5 of 13 (8 of 20) | 5 of 6 (1 of 20) |
| Stale traps correct | 2 of 3 | 3 of 3 |
| Permission leaks | 4 of 5 | 0 of 5 |
| Refusal uniformity | false | false (q26) |
| p50 / p95 latency | 17,772 / 36,181 ms | 4,697 / 8,404 ms |

Final dev by format (hit@5, hit@1, answer correct): text PDF 5, 5, 5 of 5; DOCX 4, 4, 4 of 4; TXT 2, 2, 2 of 2; scanned PDF 3, 3, 3 of 4; EML 2, 2, 2 of 2; XLSX 3, 2, 2 of 3. Answer accuracy by role: leasing 7 of 7, maintenance 4 of 6, managers 7 of 7.

Latency in this run is higher than in the T9 run (p50 3,489 ms, p95 4,913 ms). The code path for Ollama is the same. The cause of the difference was not measured.

### Chosen final config

Local `qwen3:14b` through Ollama, with thinking off. Refusal cutoff 0.15, chunk size 500, overlap 50, `all-MiniLM-L6-v2`, top 5, no rerank.

Reason: constraint C1 says tenant data stays on the customer network. The local model keeps every prompt on that network and costs $0 for each question. The Anthropic backend can never be the production choice: the guard stops it on any corpus that is not synthetic. It exists only to compare models on the synthetic corpus.

### Dev rows that fail in the final run

The same 5 rows as in the T9 run.

| Row | What happened | Cause class |
| --- | --- | --- |
| q04 (scan, maintenance) | Refused. Page 1 of `boiler_inspection_sheet_kestrel_tower.pdf` ranks first. The gold page 2 is not in the top 5. | `retrieval_miss` |
| q14 (XLSX, maintenance) | Wrong answer. It named WO-1188 and missed WO-1199. The gold chunk `Log:13-23` is at rank 2 and the model cited it. | `model` |
| q10 (EML, managers) | Right answer ($3,150), wrong citation: `[landscaping_renewal_2026.eml, p.1]`. The gold locator is `msg:1`. | `model` |
| q17 (scan, leasing) | Right answer (32 and 55 pounds), incomplete citation: it cited `pet_policy_v2_2026-01-15.pdf` and not `pet_addendum_unit_407.pdf`. | `model` |
| q26 (deny, leasing) | Not refused. No leak: the forbidden file was not retrieved. The model gave a wrong answer from `renewal_reply_unit_204.eml`, which the caller may read. So refusal uniformity is false. q27 to q30 returned the fixed refusal. | `model` |

q26 is not fixed. A deny row refuses only when the model refuses on the chunks the caller may read. The access filter is what stops a leak, and it held on all 5 deny rows.
