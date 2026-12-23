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
- If `docker` needs `sudo` on the server, put `sudo` before each `docker` command and before each `sh field/deploy/...` command. The doctor command of block 7 is the exception: plain `sudo` drops its two secrets. Use the `sudo sh -c` form from `field/handover/RUNBOOK.md`, section "The health check".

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

First make the data folder: run `mkdir -p field_data`. Expect: no output. The `api` and `ingest` containers run as user 1000, not as root, and `ingest` writes to this folder. Then run `id -u`. If it does not print `1000`, run `sudo chown 1000:1000 field_data`.

10. Run `sh field/deploy/keycloak/render-realm.sh`. Expect: a line that starts with `render-realm: wrote`.
11. Run `docker compose -f docker-compose.field.yml --env-file .env.field pull chromadb keycloak`. Expect: both images are pulled. This confirms the tags `chromadb/chroma:1.5.9` and `quay.io/keycloak/keycloak:26.8.4`. A `manifest unknown` or `not found` error means that a tag is wrong.
12. Run `docker compose -f docker-compose.field.yml --env-file .env.field up -d --build`. Expect: the build ends and 4 containers start. The first build downloads PyTorch and takes a long time. This confirms the tags `python:3.12.16-slim`, `node:22.24.0-alpine` and `nginx:1.30.9-alpine`. The CI workflow `Field stack` builds and starts the same images on a clean runner with the local demo files. It does not use Tailscale, `render-realm.sh` or the HTTPS address, so a failure in those steps can still happen here. A `not found` error for one of them means that the tag is wrong.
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

## 7. Live checks of the doctor and the handover pack (T13, about 90 minutes, an estimate)

No agent can reach the home server, so you run these steps. The doctor and the 3 handover files are written and tested on the Mac mini with a fake network. Nothing here has run on the server yet.

Rules for the whole block:

- The rules of block 6 apply: run on the server from the repo root, keep `--env-file .env.field`, never use `-v` on `down`, add `sudo` if `docker` needs it.
- Start only after block 6 is done. Steps 6 to 9 stop services. Do them when nobody uses the app.
- Tell the build lead the result of each step, one line each: the step number, the line you saw and the exit code. For step 15 add the elapsed minutes.

1. Run `free -m`. Expect: the `used` number in the `Mem:` row is under 5500. If it is not, stop and tell the build lead.
2. Run `docker compose -f docker-compose.field.yml --env-file .env.field up -d --build api`. Expect: the `api` container is rebuilt and started. This puts the `field-doctor` command into the image. Run the `ps` command of block 6, step 13, until all 4 show `healthy`.
3. Run `docker compose -f docker-compose.field.yml --env-file .env.field exec -T api field-doctor --help`. Expect: the first line starts with `usage: field-doctor`.
4. Run the doctor, as JSON. This is the doctor command. Later steps say "the doctor command":

```
( set -a && . ./.env.doctor && set +a && docker compose -f docker-compose.field.yml --env-file .env.field run --rm --no-deps -e DOCMIND_DOCTOR_CLIENT_SECRET -e DOCMIND_DOCTOR_PROBE_PASSWORD api field-doctor --json )
```

Then run `echo $?`. Expect: `"status": "ok"`, 6 checks with `"ok": true`, and exit code `0`. Send the whole output to the build lead. It holds no secret.

5. Run the doctor command again, with no `--json`. Expect: 6 lines that start with `PASS` and the last line `field-doctor: all checks passed`.

The 3 failure drills. In each one, stop a service, run the doctor command, run `echo $?`, start the service again, wait for `healthy`, and run the doctor command once more.

6. Keycloak drill.
   1. Run `docker compose -f docker-compose.field.yml --env-file .env.field stop keycloak`.
   2. Run the doctor command. Expect: a line that starts with `FAIL  keycloak_oidc`. The line `acl_smoke_deny` also shows `FAIL`, because the probe cannot sign in. The other 4 lines show `PASS`. Exit code `1`.
   3. Run `docker compose -f docker-compose.field.yml --env-file .env.field start keycloak`. Run the `ps` command until `keycloak` shows `healthy` (up to 3 minutes).
   4. Run the doctor command. Expect: all checks passed, exit code `0`.
7. Chroma drill.
   1. Run `docker compose -f docker-compose.field.yml --env-file .env.field stop chromadb`.
   2. Run the doctor command. Expect: a line that starts with `FAIL  chromadb`. The line `acl_smoke_deny` also shows `FAIL`, with `ask returned HTTP 503`. Exit code `1`.
   3. Run `docker compose -f docker-compose.field.yml --env-file .env.field start chromadb`. Run the `ps` command until `chromadb` shows `healthy`.
   4. Run the doctor command. Expect: all checks passed, exit code `0`. If `acl_smoke_deny` still fails, wait 1 minute, run it again, and tell the build lead both results.
8. Ollama drill.
   1. On the Mac mini, quit Ollama (quit the app, or stop it the way you started it).
   2. Run the doctor command on the server. Expect: a line that starts with `FAIL  model_host`. Exit code `1`. The line `acl_smoke_deny` can also fail, because the api needs the model to answer. Write down what you see.
   3. On the Mac mini, start Ollama again.
   4. Run the doctor command. Expect: all checks passed, exit code `0`.

The cold-start rehearsal. A fresh agent follows only `field/handover/RUNBOOK.md` on a clean clone. This stops the live stack for the time of the rehearsal.

9. Run `docker compose -f docker-compose.field.yml --env-file .env.field down`. Expect: 4 containers are removed. This frees the web port for the clone.
10. Make a clean clone in a folder whose name is different from the live folder. The folder name sets the Compose project name. The same name would share the live volumes. Run `git clone <REPO_URL> <CLONE_DIR>`, then check out the commit that the build lead names. Expect: the folder `<CLONE_DIR>` holds `docker-compose.field.yml`.
11. Copy the two secret files into the clone: `/bin/cp -f .env.field <CLONE_DIR>/.env.field` and `/bin/cp -f .env.doctor <CLONE_DIR>/.env.doctor`. Then run `chmod 600 <CLONE_DIR>/.env.field` and `chmod 400 <CLONE_DIR>/.env.doctor`. Expect: no output.
12. Run `date`. Write the time down.
13. Open a fresh agent session in `<CLONE_DIR>`. Give it only this: "Follow only field/handover/RUNBOOK.md. Do steps 1 to 7 in order. Report the Expect line you saw for each step." Do not give it any other help.
14. The agent cannot use a browser. When the runbook asks for the Keycloak admin console (steps 5 and 7), do the browser items yourself and tell the agent the result.
15. When the agent has reported step 7, run `date`. The difference is the elapsed time. Expect: each of the 7 steps matched its Expect line. Tell the build lead the elapsed minutes and every step that did not match.
16. Clean up. In `<CLONE_DIR>`, run `docker compose -f docker-compose.field.yml --env-file .env.field down`. Delete `<CLONE_DIR>` when you no longer need it. The clone's volumes stay until you remove them. Removing them is your decision: they have a different name from the live volumes.
17. In the live folder, run `docker compose -f docker-compose.field.yml --env-file .env.field up -d`. Run the `ps` command until all 4 show `healthy`. Run the doctor command. Expect: all checks passed, exit code `0`.

Blocked until done: the T15 README line that says the drills and the rehearsal ran. The build goes on without it.

## 8. Rebuild the web image and check the new screens (T14b, about 20 minutes, an estimate)

No agent can reach the home server, so you run these steps. The new screens are built and tested on the Mac mini with a mocked API. The web image was not rebuilt and nothing here has run on the server yet.

Do block 8 before block 7. Block 7, step 2, rebuilds only `api`. It would leave the old `web` image, so the doctor drills would run against the old screens.

Rules for the whole block:

- The rules of block 6 apply: run on the server from the repo root, keep `--env-file .env.field`, never use `-v` on `down`, add `sudo` if `docker` needs it.
- Start only after block 6 is done.
- Tell the build lead the result of each step, one line each: the step number and the line you saw.

1. Run `free -m`. Expect: the `used` number in the `Mem:` row is under 5500. If it is not, stop and tell the build lead.
2. Run `docker compose -f docker-compose.field.yml --env-file .env.field up -d --build api web`. Expect: the `api` and `web` containers are rebuilt and started. `chromadb` and `keycloak` are not touched.
3. Run `docker compose -f docker-compose.field.yml --env-file .env.field ps`. Run it again every 30 seconds until `web`, `api`, `chromadb` and `keycloak` all show `healthy` (up to 5 minutes). Expect: 4 services, all `healthy`.
4. Run `free -m`. Expect: the `used` number in the `Mem:` row is under 5500.
5. From a browser on the tailnet, open `https://<TAILSCALE_FQDN>/` and sign in as `maya.chen`. Expect: the new design (a serif title, a green accent, a frame inside a frame), with the tabs `Ask` and `Ingest Report` under the top bar.
6. On the `Ask` tab, ask one question about the rent increase for a unit. Expect: a `managers` chip, the model name and the confidence, then a `Sources` list with one card per citation, then the answer. A spreadsheet citation shows a label such as `RentRoll:2-11` and an email shows `msg:1`. No label has a `p.` in front of a sheet range or a message.
7. Click `Ingest Report`. Expect: 6 count blocks (`pdf_text`, `pdf_scan`, `docx`, `eml`, `xlsx`, `txt`), the ledger table, the `Failures` and `ACL conflicts` lists. The numbers match the report that `field-ingest` wrote, and the `all` row equals the sum of the rows above it. If the screen says `No ingest report found`, run `field-ingest` and tell the build lead.
8. Ask one question that the documents cannot answer, such as the salary of the property manager. Expect: the refusal text in grey on a quiet background, with no red and no `(low)` mark.
9. Sign out. Sign in as `devon.brooks`. Expect: the `Ask` tab only. The `Ingest Report` tab is not there. A question still gets an answer or the refusal text. The 403 on the report route is covered by `field/tests/test_report.py` and has no step here.
10. Sign out. Tell the build lead the result of each step that did not match, and add the 2 `used` numbers from steps 1 and 4.

Blocked until done: the T15 README line that says the new screens ran on the server. The build goes on without it.

## 9. Confirm the README intro and record the demo (T15, about 45 minutes, an estimate)

The README section, the demo script and the pull request text are written. No agent recorded a take, and no agent timed the script.

1. Open `README.md`, section "DocMind Field: Harbor Ridge". Read the first paragraph. It is in your voice and it goes out under your name. Expect: each sentence is true and you would sign it. The words "their hardware" are there, and nothing has run on the home server until block 6 is done. Tell the build lead "paragraph is fine", or give the sentence to change.
2. Do the "Before you record" list of `field/demo/SCRIPT.md`. It needs blocks 6, 8 and 7 of this file.
3. Record take 1 with `field/demo/SCRIPT.md` and a timer. Expect: the take ends at 5:00 or before.
4. Do the "After each take" steps of the script. Then record take 2. Expect: the take ends at 5:00 or before.
5. Keep the recording in `field/demo/` as `.mp4` or `.mov`. Git ignores both file types there. Send the recording to nobody until you decide to.
6. Tell the build lead the 2 times and each beat that ran long.
7. After you have done block 2, tell the build lead the number of questions that you read. The build lead then changes the line "Human-reviewed gold questions: 0 of 60 so far" in `README.md`.

Blocked until done: the README intro paragraph is a draft until step 1 is done. Steps 2 to 6 block only the demo recording. Step 7 blocks only the human-reviewed count in the README.
