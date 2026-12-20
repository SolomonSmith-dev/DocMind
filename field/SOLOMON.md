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

## 3. Install the OCR tools on the Mac mini (T5, 5 min)

The build lead may not install system tools. The coordinator said yes, but the permission check on the Mac mini blocked the command. Run it yourself:

```sh
brew install tesseract ocrmypdf ghostscript
```

Then tell the build lead. It records the 3 versions and runs the live scanned-PDF test.

Blocked until done: the live OCR test on the Mac mini (it skips), and real scanned-PDF numbers in local eval runs. The other tickets go on. The server image installs its own OCR tools (T12).

## 4. Keep `@vitejs/plugin-react` at 4.x (T7b, 1 min)

Dependabot pull request 31 raised `@vitejs/plugin-react` to 6.2.1 on `main`. That version needs vite 8. The repo has vite 5, so `npm ci` and `vite build` failed. CI has no web job, so nothing showed it. T7b put the plugin back to `^4.3.0`.

Dependabot will offer the 6.x bump again. Close it until vite moves to 8.

Blocked until done: nothing.
