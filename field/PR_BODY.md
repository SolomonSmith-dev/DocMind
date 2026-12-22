# DocMind Field: Harbor Ridge

## What

DocMind, deployed for one simulated customer. Harbor Ridge is a property manager with 6 staff, 3 roles and 80 files in a shared drive. The customer is not real, and every file is synthetic.

This branch adds:

- A field ingest for 6 file formats, with OCR, duplicate detection, version flags and folder access rules.
- Sign-in through Keycloak (OIDC), and an access filter inside the vector query.
- One refusal text for a denied file, a missing answer and a low score.
- An eval with 60 gold questions: 30 dev, 30 held-out. The held-out split ran one time.
- A deploy config for the home server, a health check (`field-doctor`) and a handover pack.
- A README section whose table is checked against the result files in CI.

## Why

The goal is a Forward Deployed Engineer job. This branch shows the loop of that job on one case: ask what the customer refuses to change, deploy inside that, count the failures and write the handover.

The one rule of the customer is constraint C1: tenant data stays on the customer network. So the model is local (`qwen3:14b` through Ollama).

## How

One line for each ticket. The code is under `field/`, plus 11 seams in the core.

| Ticket | Commit | What it did |
| --- | --- | --- |
| T1 | `051be45` | Discovery pack for the simulated customer: constraints, roles, targets. |
| T2 | `2136073` | Corpus generator: 80 files, 6 formats, seed 42. |
| T3 | `0904d7e` | 60 gold questions (30 dev, 30 held-out) and a validator. |
| T4 | `221f14f` | Eval runner and Run 0 on the unchanged product. |
| T5 | `50c7854` | Field ingest: folder access rules, dedupe, version flags, OCR path. |
| T6 | `e15b9f1` | XLSX and EML connectors with sheet and message locators. |
| T7a | `e4ea546`, `40f21a6` | Keycloak realm and OIDC auth in the API. PyJWT floor raised to 2.14. |
| T7b | `f50663e` | OIDC sign-in with PKCE in the web app. |
| T8 | `0bb0fdb` | Group access filter inside the Chroma query. Outages fail closed. |
| T9 | `0f48748` | One uniform refusal, old-version handling, cutoff 0.15 from the dev sweep. |
| T10 | `3de93fa` | Synthetic-corpus guard, optional Anthropic backend, final dev run. |
| T11 | `68ab832` | Held-out run (one time), the held-out gate and its CI job. |
| T12 | `053e7e6` | Deploy config for the home server. |
| T13 | `8f3d57f` | `field-doctor` (6 checks) and the handover pack. |
| T14a | `09c9b5b` | Managers-only ingest report route and the static eval report. |
| T14b | `9b0e226` | Field UI: role chip, neutral refusal, locator labels, ingest report tab. |
| T15 | `57e27ce`, `7752848` | README section, drift gate, demo script, this text. Clean-clone fixes to the README. |

Review fixes on the branch:

- Round 1: `03ad312` (the held-out gate counts side branches) and `99eddfc` (no upload route with the Anthropic backend).
- Round 2, one commit after T15: the held-out gate now fails when a merge commit edits a frozen file; the field `api` and `ingest` containers run as user 1000, not as root; the ingest report route answers 503 for a damaged report file; `field-doctor --keycloak-url` also moves the token request; a `sudo` form of the health check; a 422 error shows text in the web app.

## Results

All numbers are from `field/eval/RESULTS.md`. Dev and held-out are different questions. They are never pooled.

Held-out split (q31 to q60, run one time). All 9 targets pass.

| Target | Held-out | Result |
| --- | --- | --- |
| Page hit@5, overall: at least 85% | 19 of 20 | pass |
| Page hit@5, scanned PDFs: at least 70% | 4 of 4 | pass |
| Answer accuracy: at least 75% | 18 of 20 | pass |
| Citation correctness: at least 80% of the correct answers | 16 of 18 | pass |
| Refusal recall: at least 80% | 5 of 5 | pass |
| Refusal precision: at least 80% | 5 of 6 refusals, 1 false refusal of 20 | pass, at the limit |
| Permission traps leaked: 0 | 0 of 5 | pass |
| Full leak gate, 60 questions times 3 roles: 0 | 0 of 180 | pass |
| Stale-version traps: at least 2 of 3 | 3 of 3 | pass |

4 of the 20 answerable held-out rows failed: q41, q43, q44 and q45. `RESULTS.md` gives the cause of each.

Dev split (q01 to q30), before and after:

| Metric | Run 0 | Final dev |
| --- | --- | --- |
| Page hit@5 | 11 of 20 | 19 of 20 |
| Answer accuracy | 11 of 20 | 18 of 20 |
| Citation correctness | 8 of 11 | 16 of 18 |
| False refusals | 8 of 20 | 1 of 20 |
| Permission traps leaked | 4 of 5 | 0 of 5 |
| p50 / p95 latency | 17,772 / 36,181 ms | 4,697 / 8,404 ms |

The final dev run has one fault that is not fixed: the deny row q26 was not refused. It is not a leak. The forbidden file was not retrieved.

## Seams

11 changes to DocMind core code. Each has a row in [`field/SEAMS.md`](field/SEAMS.md) with the reason and the tests that guard the old behavior. A test fails when a changed path is in no seam row. That test checks only a change set that edits `field/SEAMS.md`, so later pull requests on other code are not blocked.

## Testing

Local, on the Mac mini, Python 3.14.9, 2026-12-21:

- `pytest -q`: `238 passed, 2 deselected in 38.08s`. The 2 deselected tests have the `heldout` mark. They ran one time for T11.
- `pytest -q tests`: `127 passed in 16.89s`. This is the suite from before the branch. No test file under `tests/` changed.
- `python field/eval/check_heldout_once.py`: `HELDOUT_ONCE_OK sha256=92143298f95bf284ef62078e86494cd666e8dbcb16aef3bb92ee86888d4b190b`
- `python field/eval/check_readme_drift.py`: `README_DRIFT_OK`
- `ruff check src tests evals field`: `All checks passed!`
- `ruff format --check src tests evals field`: `90 files already formatted`
- Playwright, with the round 2 fixes: `9 passed (5.0s)`. The two field specs hold 9 tests with a mocked API: `web/e2e/field-auth.spec.ts` (4, from T7b) and `web/e2e/field-ui.spec.ts` (5, from T14b). CI does not run Playwright.
- Clean clone of `57e27ce` on Python 3.14.10: each README step gave its expected line, and the dev eval command printed `FIELD_OK`. Not checked on Python 3.11.

CI runs 4 jobs on this pull request: `lint`, `test`, `heldout-once` and `security`. T15 changes the `test` job in 2 places: the checkout gets the full git history, and one step runs `check_readme_drift.py`.

## Not verified

- Nothing has run on the home server. The deploy, the web image rebuild, the doctor drills and the cold-start rehearsal are steps in `field/SOLOMON.md` (blocks 6, 7 and 8).
- No Docker image was built. The non-root user in the two images (round 2) is edited and has static tests only.
- No paid Anthropic call was made. That backend is tested with a fake `anthropic` module.
- There is no `.env.field.example` file. The keys are listed in `field/SOLOMON.md`, block 6.
- No demo take is recorded, and the demo script is not timed.
- The manager's answer to the vendor question in the demo script was not measured by the eval.
- No human has reviewed the gold questions: 0 of 60 so far.
- No outside reader tested the one-pager (decision D3, option B).

## Known limits

See [`field/handover/known-limits.md`](field/handover/known-limits.md).

10 code findings from review round 1 are not fixed. Each one is in a file that the held-out gate freezes. A commit that changes a frozen file makes the gate fail, so they are listed and not fixed. Solomon decided this on 2026-12-21: the files stay frozen.

3 minor findings from review round 2 are listed there too: a local redirect address in the realm, no message for a sign-in with no group, and root in the default compose file (as on `main`).

XLSX is the weak format: 1 of 3 held-out answers is correct. Refusal precision passes with no margin.

## What Solomon must do

The steps are in `field/SOLOMON.md`. None of them blocks CI.

1. Review the discovery pack (T1).
2. Read 20 of the 60 gold questions (T3).
3. Install the OCR tools on the Mac mini (T5). Done 2026-12-19.
4. Keep `@vitejs/plugin-react` at 4.x (T7b).
5. Run the Anthropic row of the model table, only if you want it (T10, costs money).
6. Deploy to the home server (T12).
7. Live checks of the doctor and the handover pack (T13).
8. Rebuild the web image and check the new screens (T14b). Do this block before block 7.
9. Confirm the README intro and record the demo (T15).
