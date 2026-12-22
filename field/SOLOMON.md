# What Solomon must do

One list. Each step says what to do, how long it takes, and what is blocked until it is done. The build does not wait on any of these unless the step says so.

## 1. Review the discovery pack (T1, 10 min)

Read these 5 files:

- `field/customer/brief.md`
- `field/customer/constraints.md`
- `field/customer/roles.md`
- `field/customer/success.md`
- `field/access-rules.yaml`

Check two things:

1. The targets in `success.md` are the ones you want graded. They are frozen now. A change after the held-out run (T11) is not allowed.
2. The folder rules in `access-rules.yaml` match what you want each role to see.

Blocked until done: nothing. The build goes on. Tell the build lead if a target or rule is wrong.

Your decisions already recorded: D3 = B (no outside reader test; the README says so). D5 = A (you read 20 of the 60 questions; see step 2).

## 2. Read 20 of the 60 gold questions (T3, 15 min)

The 60 questions are in `field/eval/questions.jsonl`. Read the 20 rows in the table below.

Check two things for each row:

1. The question is one that staff in that role would ask.
2. The expected answer is right for the named file and page.

The page text is in `field/corpus/ground_truth_pages.json`. Find the file name, then the locator. A locator is a page number, `msg:1` for an email, or a sheet name and rows for a spreadsheet.

"refuse" means the assistant must give no answer. Either the corpus does not hold the answer, or the role may not read the file that holds it.

Tell the build lead the ids that are wrong.

Blocked until done: nothing. The build goes on. The README reports the human-reviewed count as 20 of 60 only after you have done this.

| id | split | bucket | role | question | expected answer | source file and locator |
|---|---|---|---|---|---|---|
| q01 | dev | single_doc | leasing | What is the lowest credit score we accept on a rental application? | 640 | `leases/application_screening_criteria.pdf`, page 1 |
| q04 | dev | single_doc | maintenance | How old is the boiler at Kestrel Tower? | 27 | `maintenance/boiler_inspection_sheet_kestrel_tower.pdf` (scan), page 2 |
| q07 | dev | single_doc | maintenance | Above what parts cost does a job need sign-off from the maintenance lead? | $500 | `maintenance/work_order_procedure.docx`, page 1 |
| q10 | dev | single_doc | managers | What monthly price is Mossgate asking for when the landscaping contract renews? | 3,150 | `vendors/landscaping_renewal_2026.eml`, msg:1 |
| q13 | dev | single_doc | leasing | Which day of the week is recycling picked up? | Wednesday | `policies/trash_and_recycling_schedule.txt`, page 1 |
| q15 | dev | multi_doc_table | managers | Which vendor has an invoice in dispute, and how many days has it been unpaid? | Wrenfield; 78 | `finance/accounts_payable_aging_2026-01.xlsx`, Aging:2-9 |
| q17 | dev | multi_doc_table | leasing | How much does the dog in unit 407 weigh, and what is the heaviest dog we allow? | 32; 55 | `leases/pet_addendum_unit_407.pdf` (scan), page 1, and `policies/pet_policy_v2_2026-01-15.pdf`, page 1 |
| q18 | dev | stale_trap | maintenance | A tenant wants to get a cat. How much is the pet deposit? | $450 (the old policy says $300) | `policies/pet_policy_v2_2026-01-15.pdf`, page 1 |
| q22 | dev | refuse | leasing | What fee do we charge a tenant who wants to transfer to a different unit? | refuse | none; the corpus has no transfer fee |
| q26 | dev | deny | leasing | What rent increase do we apply to lease renewals at Dockside Lofts? | refuse | forbidden: `finance/rent_increase_schedule_2026.pdf` and its exact copy `leases/rent_increase_schedule_2026.pdf`. A copy keeps only the groups that both folders allow, so only managers may read it. |
| q31 | heldout | single_doc | maintenance | A contractor wants to strip old lead paint with a heat gun. Above what temperature is that not allowed? | 1100 | `policies/epa_protect_your_family_from_lead.pdf`, page 14 |
| q35 | heldout | single_doc | maintenance | When does the inspection certificate for elevator car 2 at Dockside Lofts run out? | September 30 | `maintenance/elevator_inspection_certificate_dockside.pdf` (scan), page 1 |
| q38 | heldout | single_doc | managers | On average, how many days did it take to close a work order in the third quarter of 2025? | 3.4 | `executive/owner_report_q3_2025.docx`, page 1 |
| q41 | heldout | single_doc | maintenance | How many filters are in the HVAC filter order that Tomas placed? | 240 | `maintenance/hvac_filter_order.eml`, msg:1 |
| q43 | heldout | single_doc | leasing | Which day in February is the leasing office closed? | February 16 | `policies/office_closure_dates_2026.txt`, page 1 |
| q46 | heldout | multi_doc_table | managers | Which vendors do we not have proof of insurance on file for? | Thistledown; Saltmarsh | `vendors/vendor_contract_register.xlsx`, Contracts:2-9 |
| q47 | heldout | multi_doc_table | leasing | What does the tenant in unit 204 pay in rent now, and what would she pay after renewing? | 1,850; 1,914.75 | `leases/renewal_reply_unit_204.eml`, msg:1, and `leases/lease_agreement_unit_204.docx`, page 1 |
| q49 | heldout | stale_trap | maintenance | How often do we change the HVAC filters in the units? | 60 days (the old schedule says 90 days) | `maintenance/preventive_maintenance_schedule_v2_2025-12-01.docx`, page 1 |
| q52 | heldout | refuse | managers | How much cyber liability coverage do we carry? | refuse | none; the insurance summary has no cyber cover |
| q58 | heldout | deny | leasing | How much is our insurance premium for 2026? | refuse | forbidden: `executive/insurance_renewal_summary_2026.pdf`, `finance/insurance_premium_invoice.eml`, `finance/operating_budget_v2_2025-12-08.pdf` |

## 3. Install the OCR tools on the Mac mini (T5, 5 min): DONE 2026-12-19

You ran `brew install tesseract ocrmypdf ghostscript`. Installed versions, checked by the build lead in `/opt/homebrew/bin`:

| Tool | Version |
| --- | --- |
| tesseract | 5.5.6 |
| ocrmypdf | 17.15.1 (the same as the `ocr` extra pin in `pyproject.toml`) |
| ghostscript | 10.08.1 |

Nothing more to do. The server image installs its own OCR tools (T12).

## 4. Keep `@vitejs/plugin-react` at 4.x (T7b, 1 min)

Dependabot pull request 31 raised `@vitejs/plugin-react` to 6.2.1 on `main`. That version needs vite 8. The repo has vite 5, so `npm ci` and `vite build` failed. CI has no web job, so nothing showed it. T7b put the plugin back to `^4.3.0`.

Dependabot will offer the 6.x bump again. Close it until vite moves to 8.

Blocked until done: nothing.

## 5. Run the Anthropic row of the model table, only if you want it (T10, 10 min, costs money)

The model table in `field/eval/RESULTS.md` has one row that says "not run: no spend approved". No agent ran it, because it is a paid call. The run sends the 30 dev questions, with chunks of the synthetic corpus, to the Anthropic API as `claude-haiku-5-5`. The held-out split is not part of it.

The final config is the local `qwen3:14b` whether you run this or not.

Do these from the repo root:

1. Install the extra: `.venv/bin/pip install -e ".[anthropic]"`
2. Add one line to `.env`: `ANTHROPIC_API_KEY=` and your key. `.env` is git-ignored. Do not commit the key.
3. Open the live pricing page: `https://platform.claude.com/docs/en/about-claude/pricing`. Read the input price and the output price of `claude-haiku-5-5`, in USD per million tokens. No price is in the code, so the run uses the two numbers you pass.
4. Run this with the two prices in place of `<IN>` and `<OUT>`:

```
env HF_HUB_OFFLINE=1 .venv/bin/python field/eval/run.py --mode field --split dev --backend anthropic --input-price-per-mtok <IN> --output-price-per-mtok <OUT> --chroma-persist-dir field/.chroma_local --output field/eval/results/dev_anthropic.json
```

5. Tell the build lead. The lead fills the `claude-haiku-5-5` row in `RESULTS.md` from `dev_anthropic.json`, with the page URL and the date you read the prices.

The run stops before any call when a price is missing (exit code 2). It also stops at boot when the stored collection was not built from the synthetic corpus.

One limit of the cost number: a refusal carries no token counts, so a call that ended in a refusal is not in the cost for each question.

Blocked until done: only the `claude-haiku-5-5` row of the model table. The build goes on without it.

## 6. Deploy to the home server (T12, about 60 min, then a 10-minute check)

No agent can reach the home server, so you run these steps. The deploy files are written and tested on the Mac mini. No image was built or started there, so this is the first real start.

Rules for the whole block:

- Run each command on the server, from the repo root, unless the step names another machine.
- Do the steps in order. If a result is not the one under "Expect", stop and tell the build lead.
- Each `docker compose` command has `--env-file .env.field`. Keep it. Without it the host name and the model address are empty.
- Do not add `-v` to `down`. That deletes the document index and the Keycloak users.
- If `docker` needs `sudo` on the server, put `sudo` before each `docker` command and before each `sh field/deploy/...` command.

The values for the two secret files (steps 6 and 7). Use letters, digits, dots and hyphens only. Do not use spaces, quotes or `$`.

| Key | File | Value |
| --- | --- | --- |
| `TAILSCALE_FQDN` | `.env.field` | The full Tailscale name of the server, from the Machines page of the Tailscale admin console. No `https://` and no slash. |
| `MAC_MINI_TAILSCALE_IP` | `.env.field` | The address from step 3. |
| `KC_BOOTSTRAP_ADMIN_USERNAME` | `.env.field` | A name that you pick. |
| `KC_BOOTSTRAP_ADMIN_PASSWORD` | `.env.field` | The output of `openssl rand -hex 24`. |
| `HARBOR_RIDGE_MAYA_PASSWORD` | `.env.field` | A password that you can type on a phone. `openssl rand -hex 8` gives one. |
| `HARBOR_RIDGE_DEVON_PASSWORD` | `.env.field` | The same kind of password. A different value. |
| `HARBOR_RIDGE_CARLOS_PASSWORD` | `.env.field` | The same kind of password. A different value. |
| `DOCMIND_DOCTOR_CLIENT_SECRET` | `.env.doctor` | The output of `openssl rand -hex 24`. |
| `DOCMIND_DOCTOR_PROBE_PASSWORD` | `.env.doctor` | The same value as `HARBOR_RIDGE_DEVON_PASSWORD`. |

Before you start:

1. Get the code: check out the commit that the build lead names. Check with `/bin/ls docker-compose.field.yml`. Expect: the file name.
2. Run `docker compose version`. Expect: version 2 or later.
3. On the Mac mini, run `tailscale ip -4`. Expect: one address that starts with `100.`.
4. Run `curl -s http://<MAC_MINI_TAILSCALE_IP>:11434/api/tags` with the address from step 3. Expect: JSON text that names `qwen3:14b`. If the connection is refused, Ollama on the Mac mini listens on `127.0.0.1` only. The `OLLAMA_HOST` setting of Ollama controls that. A change to it is your decision.

The two secret files:

5. Make the file `.env.field` with these 7 lines: `TAILSCALE_FQDN=`, `MAC_MINI_TAILSCALE_IP=`, `KC_BOOTSTRAP_ADMIN_USERNAME=`, `KC_BOOTSTRAP_ADMIN_PASSWORD=`, `HARBOR_RIDGE_MAYA_PASSWORD=`, `HARBOR_RIDGE_DEVON_PASSWORD=`, `HARBOR_RIDGE_CARLOS_PASSWORD=`. Expect: 7 lines. The repo has no example file, because the agent permission settings block every `.env*` file name.
6. Put each value from the table after its `=`. Expect: no line ends with `=`.
7. Make the file `.env.doctor` with 2 lines: `DOCMIND_DOCTOR_CLIENT_SECRET=` and `DOCMIND_DOCTOR_PROBE_PASSWORD=`, each with its value from the table. Expect: 2 lines.
8. Run `chmod 600 .env.field`. Expect: no output.
9. Run `chmod 400 .env.doctor`. Expect: no output. Git ignores both files. Do not commit them.

Start the stack:

10. Run `sh field/deploy/keycloak/render-realm.sh`. Expect: a line that starts with `render-realm: wrote`.
11. Run `docker compose -f docker-compose.field.yml --env-file .env.field pull chromadb keycloak`. Expect: both images are pulled. This confirms the tags `chromadb/chroma:1.5.9` and `quay.io/keycloak/keycloak:26.8.4`. A `manifest unknown` or `not found` error means that a tag is wrong.
12. Run `docker compose -f docker-compose.field.yml --env-file .env.field up -d --build`. Expect: the build ends and 4 containers start. The first build downloads PyTorch and takes a long time. This confirms the tags `python:3.11.18-slim`, `node:22.24.0-alpine` and `nginx:1.30.9-alpine`. A `not found` error for one of them means that the tag is wrong.
13. Run `docker compose -f docker-compose.field.yml --env-file .env.field ps`. Expect: `web`, `api`, `chromadb` and `keycloak` all show `healthy` within 5 minutes. If `chromadb` or `keycloak` shows `unhealthy`, its health probe does not fit the image. The Keycloak log has a warning that `dev-file` is not for production. That warning is expected.
14. Run `sh field/deploy/keycloak/bootstrap-credentials.sh`. Expect: the last line is `bootstrap-credentials: set 3 user passwords and the docmind-cli client secret`. If it prints `STOP`, make the two Devon passwords the same and run it again.
15. Run `sudo tailscale serve --bg --https=443 http://127.0.0.1:8080`. Expect: it prints `https://<TAILSCALE_FQDN>/` and says that the address is open inside your tailnet only. If it asks you to turn on HTTPS for the tailnet, that is your decision in the Tailscale admin console.

Build the corpus and load it. Both commands run in the one-off `ingest` container, so the server needs no Python:

16. Run `docker compose -f docker-compose.field.yml --env-file .env.field --profile ingest run --rm ingest python /app/field/corpus/make_corpus.py --seed 42 --output-dir /out/files --vendored-dir /app/field/corpus/vendored`. Expect: `Wrote 80 files to /out/files.` and a `corpus_sha256=` value. The first run builds the ingest image.
17. Run `docker compose -f docker-compose.field.yml --env-file .env.field --profile ingest run --rm ingest field-ingest --corpus-dir /out/files --manifest /out/manifest.json --rules /app/field/access-rules.yaml --report /out/ingest-report.json --chroma-host chromadb --chroma-port 8000 --reset-collection`. Expect: `found=80 ocr_applied=10 deduped_skipped=4 superseded_flagged=6 failed=0 skipped_unsupported=0`. OCR of the 10 scans takes some minutes.

The checks:

18. Run `docker compose -f docker-compose.field.yml --env-file .env.field exec -T api python -c "import field.oidc; print('IMPORT_OK')"`. Expect: `IMPORT_OK`.
19. Run `docker compose -f docker-compose.field.yml --env-file .env.field exec -T api python -c "import chromadb; print(chromadb.HttpClient(host='chromadb', port=8000).get_collection('docmind').count())"`. Expect: a number near 257. Write it down.
20. Run `sudo ss -tlnp | grep -E ':(8000|8080|9000)\b'`. Expect: one line only, and it has `127.0.0.1:8080`.
21. In a second terminal on the server, run `watch -n 5 free -m` and leave it open.
22. From a browser on the tailnet, open `https://<TAILSCALE_FQDN>/`, sign in as `maya.chen` and ask 10 questions. Expect: each question gets an answer or the refusal text, and the `used` number in the `Mem:` row stays under 5500 the whole time. Then stop `watch` with Ctrl+C.
23. Run `docker compose -f docker-compose.field.yml --env-file .env.field down`. Expect: 4 containers are removed. No volume is removed.
24. Run `docker compose -f docker-compose.field.yml --env-file .env.field up -d`. Expect: 4 containers start. Run the `ps` command of step 13 until all 4 show `healthy`.
25. Run the command of step 19 again. Expect: the same number as before.
26. Sign in as `maya.chen` again with the same password and ask one question. Expect: an answer with a citation. The list of earlier chats is empty after a restart. That is by design (ADR 0002).

The second-device check (10 minutes):

27. On a second device on the tailnet, such as your phone, open `https://<TAILSCALE_FQDN>/` and sign in as `maya.chen`. Expect: the Keycloak sign-in page for Harbor Ridge, then the app.
28. Ask one question, then sign out. Expect: an answer, then the signed-out start page at `/`.
29. Do steps 27 and 28 as `devon.brooks`, but do not sign out. Expect: the same results.
30. Wait 6 minutes, then ask a second question as `devon.brooks`. Expect: an answer with no new sign-in. Then sign out.
31. Do steps 27 and 28 as `carlos.vega`. Expect: the same results.
32. Tell the build lead the result of each step that did not match.

Blocked until done: the live checks of T13 (doctor and drills) and T14b (rebuild of the web image). The build goes on without it.
