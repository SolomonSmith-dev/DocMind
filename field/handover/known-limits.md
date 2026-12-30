# Known limits

Every number here comes from `field/eval/RESULTS.md`. Dev and held-out are kept apart: no dev count is added to a held-out count. The deploy facts at the end come from `field/SOLOMON.md` and the T12 commit.

## What the numbers are

- The corpus is 80 made-up files (seed 42) for a made-up customer. The questions are 60: q01 to q30 are dev, q31 to q60 are held-out.
- The numbers show how the deploy loop works. They do not predict results on another customer's drive.
- The model is `qwen3:14b` through Ollama on the Mac mini, with thinking off. It is not seeded.

## Held-out (30 questions, run once)

All 9 targets pass. The limits below are what is still weak.

- **4 of the 20 answerable rows failed.** A row passes when it has hit@5, a correct answer and a correct citation. 0 of the 5 refuse rows and 0 of the 5 deny rows failed.

| Row | What happened | Cause class |
| --- | --- | --- |
| q41 (EML, maintenance) | Right answer (240). Wrong citation: `p.1` for an email. The gold locator is `msg:1`. | `model` |
| q43 (TXT, leasing) | Right answer (February 16). No citation at all. | `model` |
| q44 (XLSX, managers) | Refused. This is the one false refusal. The gold chunk `RentRoll:2-11` is not in the top 5. | `retrieval_miss` |
| q45 (XLSX, managers) | Wrong answer: Quillfeather Elevator Co. The gold answer is Pellmont. The gold chunk is at rank 1. | `model` |

- **Cause classes:** `model` 3 rows (q41, q43, q45), `retrieval_miss` 1 row (q44). `ocr_error`, `table_parse`, `wrong_version` and `threshold` have 0 rows.
- **XLSX is the weak format.** 1 of 3 XLSX answers is correct. Both failures are table questions asked as `managers` (q44, q45).
- **Refusal precision passes with no margin.** The target allows 1 false refusal on 20. There is 1 (q44). One more would miss the target.
- **Citations.** 2 of the 18 correct answers have a wrong citation or none (q41, q43).
- **Hit@1 is 13 of 20.** The gold source is in the top 5 for 19 rows, but at rank 1 for 13. Hit@1 has no target.
- **Latency.** p50 is 4,543 ms and p95 is 13,229 ms. Three scan rows in a row took more than 11 s (q35, q36, q37). The cause was not measured.
- **One run only.** The held-out split runs one time. A second run is not allowed, so a second number does not exist.

## Dev (30 questions, final run on the frozen config)

5 rows fail in the final dev run. Counts: hit@5 19 of 20, answer accuracy 18 of 20, citation correctness 16 of 18, 1 false refusal of 20, permission leaks 0 of 5.

| Row | What happened | Cause class |
| --- | --- | --- |
| q04 (scan, maintenance) | Refused. Page 1 ranks first. The gold page 2 is not in the top 5. | `retrieval_miss` |
| q14 (XLSX, maintenance) | Wrong answer. It named WO-1188 and missed WO-1199. The gold chunk is at rank 2. | `model` |
| q10 (EML, managers) | Right answer ($3,150), wrong citation: `p.1` for an email. The gold locator is `msg:1`. | `model` |
| q17 (scan, leasing) | Right answer, incomplete citation: the scanned addendum is not cited. | `model` |
| q26 (deny, leasing) | Not refused. No leak. The model gave a wrong answer from a file that the caller may read. | `model` |

- **Refusal uniformity is false in the dev run (q26).** q27 to q30 returned the fixed refusal. q26 did not. It is not fixed.
- **Why q26 can happen.** A deny row refuses only when the model refuses on the chunks that the caller may read. The access filter stops the leak, and it held on all 5 dev deny rows. On the 5 held-out deny rows the model did refuse. That is not a guarantee for other questions.

## The refusal cutoff

- The cutoff is 0.15 (`DOCMIND_REFUSAL_SCORE_THRESHOLD`). It almost never fires. It stays as a floor for a query that matches nothing.
- The score does not separate the two classes. The 5 dev `refuse` rows have top scores from 0.363 to 0.6578. The lowest answerable dev row (q07) scores 0.4019. No cutoff refuses an out-of-corpus question without also refusing a good one.
- So the model does the refusing. Whether a question is refused depends on what the model does.

## The model is not seeded

A later run can differ by a row. Seen in Run 0 (the unmodified product, dev split): the recorded run had 8 false refusals, and an earlier run on the same product and index had 9 (q17 was refused). The held-out split cannot be repeated to check.

## The Anthropic backend

- It was proven only against a fake `anthropic` module (`field/tests/test_model_guard.py`). No real call was ever made.
- The `claude-haiku-5-5` row of the model table says "not run: no spend approved". There is no accuracy, latency or cost number for it.
- The guard allows that backend only when the corpus manifest says `synthetic: true` and the collection holds the hash of that manifest. On real tenant data it stops the app. The final config is local `qwen3:14b`.

## Code limits found in review (not fixed)

These come from review round 1 of pull request 59. They are not from `RESULTS.md`. Each one is in a file that the held-out gate freezes. A commit that changes a frozen file makes the gate fail, so these are listed and not fixed.

- **The synthetic stamp can go stale.** `field-ingest` without `--reset-collection` can leave `synthetic: true` on a collection that also holds other chunks. Every command in `RUNBOOK.md` uses `--reset-collection`. Never run `field-ingest` without it when the Anthropic backend is on.
- **A duplicate in a folder with no access rule.** When the same file is in a folder with a rule and in a folder with none, it is ingested under the groups of the folder with the rule. The run reports `UNMATCHED_ACL` and exits with code 2.
- **Symlinks.** `field-ingest` follows a symlink inside the corpus folder. Ingest only a folder that you made.
- **Prompt delimiters.** Chunk text that holds `</DOCUMENT_CHUNK>` is not escaped, and the file name goes into the tag as it is. The code on `main` has the same limit.
- **Rerank.** With `DOCMIND_ENABLE_RERANK=true` the page label and the old-version flags are lost, and the refusal cutoff no longer fits the score. The deploy sets it to `false`. Keep it off.
- **Cost.** The cost per question counts a refused call as 0 tokens. No paid run exists.
- **Leak scoring.** The eval counts a leak from the retrieved chunks and the citations. It does not read the answer text.
- **Citation scoring.** The parser pairs a file name with the nearest page mark within 80 characters. It can count a citation as correct when the page mark belongs to another file.
- **DOCX size.** A DOCX file has no ZIP-bomb caps. XLSX has them.
- **Empty JWT secret.** With field mode off, an empty `DOCMIND_JWT_SECRET_KEY` passes the boot check. Field mode does not use this key.

These 3 are minor and not fixed. The first 2 come from review round 2.

- **Local redirect address in the realm.** The realm file allows `http://localhost:5173` as a redirect address for the `docmind-web` client. It is there for local development. Remove it before a real customer uses the realm.
- **Sign-in with no group.** A Keycloak user with no group gets the sign-in page again, with no message. The api answers `403`. Add the user to a group (`RUNBOOK.md`, Step 5).
- **Default compose file.** The `api` image runs as user 1000 in both compose files. `docker-compose.yml` (not the field file) publishes Chroma on host port 8001 for local use. Do not open that port to a network.

## Not yet run live

- **The deploy.** No image was built or started when the deploy files were written. The two health probes (Chroma and Keycloak) and the image tags are unverified until the first start on the server (`field/SOLOMON.md`, section 6).
- **The `field-doctor` command on the server.** The 10 tests in `field/tests/test_doctor.py` use a fake network. The live run is not done.
- **The failure drills.** Stopping Keycloak, Chroma and Ollama in turn, with the matching `FAIL` line each time, is not done.
- **The cold-start rehearsal.** A fresh agent following only `RUNBOOK.md`, with the time recorded, is not done.
- **The second-device sign-in check and the 10-question memory check** (`free -m` under 5500 MB) are not done.
- **The reader test of `ONE-PAGER.md` was skipped** (decision D3, option B). No outside person has read it.
