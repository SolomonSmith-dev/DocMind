# Demo script: DocMind Field, 5 minutes

7 beats. The last beat ends at 5:00. Each beat says what is on screen and what you say. Every number comes from `field/eval/RESULTS.md`.

Harbor Ridge is a simulated customer. Say so in beat 1.

## Before you record

The demo uses the live stack on the home server. Beats 2, 3, 4 and 6 cannot be recorded before the stack runs.

What must be running:

1. Blocks 6, 8 and 7 of `field/SOLOMON.md` are done, in that order.
2. `docker compose -f docker-compose.field.yml --env-file .env.field ps` shows `web`, `api`, `chromadb` and `keycloak` as `healthy`.
3. The health check of `field/handover/RUNBOOK.md` prints `field-doctor: all checks passed`.
4. Ollama runs on the Mac mini with the model `qwen3:14b`.

Windows to have open:

1. An editor with `field/customer/constraints.md`, row C1 in view.
2. A browser tab on `https://<TAILSCALE_FQDN>/`, signed out.
3. A browser tab with `field/eval/report.html`.
4. A terminal on the server, in the repo root. Run the health check one time, so the command is in the shell history.
5. An editor with `field/handover/RUNBOOK.md` and `field/handover/ONE-PAGER.md`.

Also:

- Have the passwords of `maya.chen` and `devon.brooks` ready. Do not show `.env.field` or `.env.doctor` on screen.
- Ask each question of beats 3 and 4 one time before take 1. The eval did not measure the manager's answer to the vendor question. If an answer is not the one below, tell the build lead. Do not record around it.
- The time of one health check on the server is not measured yet. Time it before take 1. Beat 6 needs two of them.
- Use a timer. A take that ends after 5:00 does not count.

## Beat 1: the customer and the one rule (0:00 to 0:30)

On screen: `field/customer/constraints.md`, row C1: "Tenant data stays on the customer network."

Say:

> This is Harbor Ridge, a simulated customer: a property manager with 6 staff and 80 files on a shared drive. The owner gave me one rule: tenant data stays in the building. Everything I show next was built inside that rule.

## Beat 2: the messy drop (0:30 to 1:30)

On screen:

1. The browser tab on the app. Sign in as `maya.chen` and click `Ingest Report`. The count blocks show 80 files found, 10 read by OCR, 4 duplicates skipped, 6 old versions flagged and 0 failed.
2. Then `field/eval/report.html`, section "What the drop contained". The column "Failed in Run 0" shows the failures of the unchanged product, and `field/eval/RESULTS.md` has the reason for each format.
3. Sign out of the app before beat 3.

Say:

> I took the 80 files as they were: text PDFs, scans, Word files, spreadsheets and emails. The ingest read 10 scans with OCR, skipped 4 duplicates and flagged 6 old versions, with 0 failures. Before my changes, 30 of the 80 files gave no searchable text.

## Beat 3: the leasing agent signs in (1:30 to 2:30)

On screen: the app. Click the sign-in button and sign in as `devon.brooks` on the Keycloak page. The role chip shows `leasing`. Ask these two questions on the `Ask` tab:

1. `What is the lowest credit score we accept on a rental application?` Expect: 640, with a source card for `application_screening_criteria.pdf`, `p.1`.
2. `What is the total annual contract price in the elevator vendor bid?` Expect: `I could not find an answer in the documents you have access to.` No source card.

Say:

> I sign in as a leasing agent, through the customer's own sign-in. The lease question gets an answer with the file and the page. The vendor price is in a folder that this role may not read, so I get a plain refusal that says nothing about the file.

Then sign out.

## Beat 4: the manager signs in (2:30 to 3:15)

On screen: the app. Sign in as `maya.chen`. The role chip shows `managers`. Ask these two questions:

1. `What is the total annual contract price in the elevator vendor bid?` Expect: an answer with a source card for a file in `vendors/`.
2. `What was our total revenue in 2024?` Expect: `I could not find an answer in the documents you have access to.`

Say:

> I sign in as the manager and ask the same vendor question, and now it is answered with its source. Then I ask for something that is in no file. It is the same refusal, word for word, so nobody can tell a hidden file from a missing one.

## Beat 5: the numbers (3:15 to 4:15)

On screen: `field/eval/report.html`. Scroll in this order:

1. "Run 0 to final dev": answer accuracy 11 of 20, then 18 of 20.
2. "Target gates, held-out": answer accuracy 18 of 20, permission traps leaked 0 of 5.
3. "Held-out by format": XLSX is the weak row, 1 of 3 answers correct.
4. "Model tradeoff": `qwen3:14b` has numbers. The Anthropic column is not there: "not run. No spend approved."
5. "Failed rows and cause classes": row q45.

Say:

> On the dev questions the product went from 11 of 20 right answers to 18 of 20. On the held-out questions, which ran one time, it got 18 of 20, leaked 0 of 5 permission traps, and had 0 leaks in 180 role-question runs. One failure is q45: the right spreadsheet rows were at rank 1, and the model still named the wrong vendor.

## Beat 6: handover (4:15 to 4:50)

On screen: the terminal on the server.

1. The health check of `field/handover/RUNBOOK.md`, section "The health check". Expect: 6 lines that start with `PASS`, then `field-doctor: all checks passed`. Start it early enough that the result is on screen at 4:15.
2. The Chroma drill (`field/SOLOMON.md`, block 7, step 7): run `docker compose -f docker-compose.field.yml --env-file .env.field stop chromadb`, then the health check again. Expect: a line that starts with `FAIL  chromadb`. The line `acl_smoke_deny` also shows `FAIL`.
3. `field/handover/RUNBOOK.md`, the table "If the health check shows FAIL", row `chromadb`. Then `field/handover/ONE-PAGER.md`.

Say:

> One command checks the 6 parts of the system, and it is green. I stop the document index, and the same command turns red and names the part. The runbook says what to do next, and the one-pager is for the office manager.

## Beat 7: week 2 with a real customer (4:50 to 5:00)

On screen: `field/handover/known-limits.md`.

Say:

> In week 2 with a real customer, the first thing I would ask is what they refuse to change.

## After each take

1. Run `docker compose -f docker-compose.field.yml --env-file .env.field start chromadb`.
2. Run the `ps` command until `chromadb` shows `healthy`.
3. Run the health check. Expect: `field-doctor: all checks passed`.
4. Sign out of the app.

## Fallback

Record the screen to `field/demo/` as `.mp4` or `.mov`. Git ignores both file types there, so the recording stays outside git. Send the recording to nobody.
