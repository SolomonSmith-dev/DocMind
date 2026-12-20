# Harbor Ridge: customer brief

Harbor Ridge is a simulated property manager. It is not a real company. It has 6 staff and 14 buildings, and its shared drive holds 80 files in 6 formats. Every person, tenant, email address and ID number in this project is made up.

## The problem

Staff answer the same questions every day. What does the lease say about pets? Which boiler quote did we accept? What is the late fee this year? The answers sit in a shared drive that grew for years with no owner.

The drive holds:

| Format | Files found | Notes |
| --- | --- | --- |
| Text PDF | 23 | Policies, bids, board papers, three public government guides |
| Scanned PDF | 10 | Photos of paper: signed forms, inspection sheets. No text layer |
| Word (DOCX) | 20 | Leases, memos, procedures |
| Excel (XLSX) | 6 | Rent roll, budgets, work-order logs |
| Email (EML) | 14 | Saved threads with vendors and tenants |
| Plain text | 7 | Notes and checklists |

Four of the 80 files are exact copies of another file. Six files are old versions of a document that has a newer version next to it. Nobody removed either kind.

## Who works there

| Group | Staff | Example user | What they need |
| --- | --- | --- | --- |
| Managers | 2 | `maya.chen` | Everything: finance, vendor bids, board papers |
| Leasing agents | 2 | `devon.brooks` | Leases and policies |
| Maintenance | 2 | `carlos.vega` | Work orders, inspection sheets, policies |

A leasing agent must not see vendor bids or finance files. A maintenance worker must not see leases. `roles.md` and `../access-rules.yaml` hold the exact rules.

## What they asked for

1. Ask a question in plain words and get an answer that names the file and the page.
2. Get a plain "not found" when the answer is not in the files the person may read. The reply must not hint that a hidden file exists.
3. Sign in with the accounts they already have. No new passwords.
4. Keep tenant data inside the building. See `constraints.md`.
5. A handover that the office manager can run without an engineer.

## What done looks like

`success.md` holds the numbers. They were written before any eval file existed, and the git log shows that order.

## What this project does not claim

- Harbor Ridge is not a real customer and no real tenant data is used.
- The numbers come from a made-up corpus of 80 files and 60 questions. They show how the deployment loop works. They do not predict results on another customer's drive.
