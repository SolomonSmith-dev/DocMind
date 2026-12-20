"""Build the simulated Harbor Ridge corpus: 80 files in 6 formats.

Harbor Ridge is not a real company. Every person, tenant, company, email
address and ID number in this file is made up. The only real documents are the
3 public U.S. government PDFs in ``vendored/`` (see ``SOURCES.md``).

Usage::

    python field/corpus/make_corpus.py --seed 42
    python field/corpus/make_corpus.py --seed 42 --check-determinism
    python field/corpus/make_corpus.py --seed 42 --output-dir /some/dir/files \
        --vendored-dir /some/dir/vendored

Where the files go:

- ``--output-dir`` (default ``field/corpus/files``) gets the 80 corpus files.
- ``manifest.json`` and ``ground_truth_pages.json`` always go to the PARENT of
  ``--output-dir``. The default run writes them to ``field/corpus/``.
- ``--vendored-dir`` (default ``field/corpus/vendored``) holds the 3 public PDFs.
- Both defaults are found from this file's place in the repo, not from the
  current directory.

The generator never uses the network. The seed sets the tilt of each scanned
page. The facts in the documents are fixed, so questions can be written once.

Ground truth (``ground_truth_pages.json``) maps ``rel_path -> locator -> text``:

- PDF: one entry per page, ``"1"``, ``"2"``... A generated PDF stores the
  authored text with one line per paragraph. A vendored PDF stores what PyMuPDF
  extracts. Collapse whitespace before you compare.
- DOCX and TXT: the pseudo-pages of ``docmind.core.ingest`` (30 blocks or 60
  lines per page).
- XLSX: ``"{sheet}:{first_row}-{last_row}"``, 10 non-empty data rows per entry,
  with the header line first.
- EML: ``"msg:1"`` with Subject, From, To, Date, Attachments and the body.
"""

import argparse
import hashlib
import io
import json
import random
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from email import message_from_bytes, policy
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path

import docx
import openpyxl
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "field" / "corpus" / "files"
DEFAULT_VENDORED_DIR = REPO_ROOT / "field" / "corpus" / "vendored"

# Superseded pairs are named <family>_v<n>_<YYYY-MM-DD>.<ext>.
VERSION_RE = re.compile(
    r"^(?P<family>.+)_v(?P<n>\d+)_(?P<date>\d{4}-\d{2}-\d{2})\.(?P<ext>\w+)$"
)

# A copy of field/access-rules.yaml (no yaml import here); a test compares them.
FOLDER_GROUPS: dict[str, list[str]] = {
    "executive": ["managers"],
    "finance": ["managers"],
    "vendors": ["managers"],
    "leases": ["managers", "leasing"],
    "maintenance": ["managers", "maintenance"],
    "policies": ["managers", "leasing", "maintenance"],
}
FOLDER_LABEL = {
    "executive": "managers",
    "finance": "managers",
    "vendors": "managers",
    "leases": "leasing",
    "maintenance": "maintenance",
    "policies": "all_staff",
}

# The 3 public PDFs and their SHA-256 (also in SOURCES.md). They go to policies/.
VENDORED = {
    "epa_lead_disclosure_lessor_form.pdf": (
        "abf50bc2bd2dac206f3354e1d5980eb9b769d06cf466e64fb1f17a053d8a3022"
    ),
    "epa_mold_moisture_guide.pdf": (
        "738e541ab270d2eb15d9430f5bce3d21fe5f8225e62699ad46156759fe3f46a6"
    ),
    "epa_protect_your_family_from_lead.pdf": (
        "ab606a293bbbb2c4a4abe95f3471bf9d325c2c7a7fd5f336aef120ffe4c6567c"
    ),
}

# Every made-up name, email address and 9-digit ID in the corpus comes from here.
# Document text uses the keys as {placeholders}.
DECLARED_FAKE_VALUES: dict[str, dict[str, str]] = {
    "staff": {
        "maya": "Maya Chen",
        "priya": "Priya Nair",
        "devon": "Devon Brooks",
        "elena": "Elena Marsh",
        "carlos": "Carlos Vega",
        "tomas": "Tomas Okafor",
    },
    "tenants": {
        "t204": "Odalys Brightwater",
        "t309": "Cornelius Abara",
        "t407": "Henrietta Sandoval",
        "t511": "Thaddeus Kimbrough",
        "t312": "Winifred Osei",
        "t118": "Leopold Varga",
        "t420": "Beatrix Holloway",
        "t215": "Anselm Okoro",
        "t330": "Marguerite Dufresne",
        "t12": "Ignatius Bell",
        "t27": "Rosalind Achterberg",
        "t201": "Fitzgerald Moon",
        "t305": "Calliope Reyes",
        "t8": "Barnaby Thistlewood",
        "t14": "Evander Pike",
    },
    "contacts": {
        "harriet": "Harriet Lindqvist",
        "osgood": "Osgood Pryce",
        "delphine": "Delphine Auclair",
        "gideon": "Gideon Farrow",
        "lucinda": "Lucinda Hale",
        "percival": "Percival Dunmore",
        "noelle": "Noelle Abernathy",
        "silas": "Silas Wren",
        "ottoline": "Ottoline Graves",
        "mirabel": "Mirabel Stroud",
    },
    "companies": {
        "hr": "Harbor Ridge Property Management",
        "brasswick": "Brasswick Boiler Works",
        "quillfeather": "Quillfeather Elevator Co",
        "pellmont": "Pellmont Lift Services",
        "vantro": "Vantro Vertical Systems",
        "thistledown": "Thistledown Roofing",
        "mossgate": "Mossgate Landscaping",
        "wrenfield": "Wrenfield Pest Control",
        "corbel": "Corbel and Vane Fire Protection",
        "dapplegate": "Dapplegate Cleaning",
        "halcyon": "Halcyon Ledger Mutual",
        "saltmarsh": "Saltmarsh Plumbing Supply",
    },
    "emails": {
        "maya_e": "maya.chen@harborridge-sim.example",
        "priya_e": "priya.nair@harborridge-sim.example",
        "devon_e": "devon.brooks@harborridge-sim.example",
        "elena_e": "elena.marsh@harborridge-sim.example",
        "carlos_e": "carlos.vega@harborridge-sim.example",
        "tomas_e": "tomas.okafor@harborridge-sim.example",
        "leasing_e": "leasing@harborridge-sim.example",
        "accounts_e": "accounts@harborridge-sim.example",
        "gideon_e": "gideon.farrow.brasswick@harborridge-sim.example",
        "lucinda_e": "lucinda.hale.quillfeather@harborridge-sim.example",
        "noelle_e": "noelle.abernathy.mossgate@harborridge-sim.example",
        "silas_e": "silas.wren.wrenfield@harborridge-sim.example",
        "ottoline_e": "ottoline.graves.halcyon@harborridge-sim.example",
        "t204_e": "odalys.brightwater.tenant@harborridge-sim.example",
        "t309_e": "cornelius.abara.tenant@harborridge-sim.example",
        "t511_e": "thaddeus.kimbrough.tenant@harborridge-sim.example",
        "t118_e": "leopold.varga.tenant@harborridge-sim.example",
    },
    "ids": {
        "lease_204": "880020401",
        "lease_309": "880030902",
        "lease_407": "880040703",
        "lease_511": "880051104",
        "lease_312": "880031205",
        "lease_118": "880011806",
        "lease_420": "880042007",
        "lease_215": "880021508",
        "lease_330": "880033009",
        "lease_12": "880001210",
        "lease_27": "880002711",
        "lease_201": "880020112",
        "lease_305": "880030513",
        "lease_8": "880000814",
        "lease_14": "880001415",
        "tax_wrenfield": "000418827",
        "tax_hr": "000700142",
    },
}
FAKE = {k: v for group in DECLARED_FAKE_VALUES.values() for k, v in group.items()}
_PII = [
    *DECLARED_FAKE_VALUES["tenants"].values(),
    *DECLARED_FAKE_VALUES["ids"].values(),
]

# --- Authored text -----------------------------------------------------------
# A blank line ends a block. A line that is only "---" starts a new PDF page.
# A line that starts with "- " or holds " | " (a table row) keeps its own line.
# TXT files and EML bodies are written as typed.

DOCS: dict[str, str] = {
    "vendors/elevator_bid_2026.pdf": """\
{quillfeather} - Bid for elevator maintenance, 2026

Prepared for {hr} (a simulated customer). Bid number QE-2026-014.
Bid date: October 6, 2025. Contact: {lucinda}, {lucinda_e}.

Scope. Full maintenance of 6 passenger elevators in 4 buildings:
Kestrel Tower (2 cars), Dockside Lofts (2 cars), Cedar Point (1 car)
and Heron Walk (1 car).

Price. The total annual contract price is $48,600. It is billed in 12
equal monthly payments of $4,050. The price is fixed for the first 24
months of the term.

Term. The contract term is 36 months. It starts on January 1, 2026.
---
Service levels. A technician arrives within 2 hours for a
trapped-passenger call and within 4 hours for any other outage. Each
car gets one maintenance visit every month.

Exclusions. Vandalism, water damage and cab interior finishes are not
covered. Any part that costs more than $1,500 needs written approval
before it is ordered.

Insurance. {quillfeather} carries general liability cover of
$5,000,000 for each occurrence.

Signed for {quillfeather}: {lucinda}, Regional Account Manager.
""",
    "vendors/roof_replacement_bid_cedar_point.pdf": """\
{thistledown} - Roof replacement bid, Cedar Point

Prepared for {hr} (a simulated customer). Bid number TR-0457.
Bid date: November 4, 2025. Estimator: {percival}.

Work. Remove the old built-up roof at Cedar Point and install a 60 mil
TPO membrane over new tapered insulation. The roof area is 14,200
square feet.

Price. The bid total is $212,750. A deposit of 15 percent is due at
signing. The balance is due 30 days after the final inspection.

Schedule. Work starts on April 6, 2026 and takes 18 working days,
weather allowing. Tenants on the top floor get 7 days' notice before
tear-off.

Warranty. The membrane carries a 20-year manufacturer warranty.
{thistledown} adds a 5-year workmanship warranty.

This bid is valid for 60 days.
""",
    "executive/board_meeting_minutes_2025-11.pdf": """\
{hr} (simulated) - Board meeting minutes

Date: November 18, 2025. The meeting opened at 6:30 pm in the Kestrel
Tower community room. Chair: {harriet}. Treasurer: {osgood}. Also
present: {delphine}, two more board members, {maya} (Property Manager)
and {priya} (Finance Manager).

Item 1. Boiler at Kestrel Tower. {maya} presented the revised quote
Q-2291-R1 from {brasswick}. The board approved the revised quote by a
vote of 4 to 1. {delphine} voted against and asked for a second bidder
next time.

Item 2. Elevator maintenance. The board awarded the 2026 elevator
maintenance contract to {quillfeather}, the lowest of three bidders.
The vote was 5 to 0.
---
Item 3. Roof at Cedar Point. The board deferred the roof replacement
decision to the next meeting. {priya} will first confirm how much the
capital reserve can pay.

Item 4. Owner distribution. The board set the 2026 owner distribution
at $310,000, paid in two equal parts in June and December.

Item 5. Budget. The final 2026 operating budget goes to a vote by
email in December.

The next meeting is on February 17, 2026. The meeting closed at
8:05 pm. Minutes taken by {priya}.
""",
    "executive/strategic_plan_2026_2028.pdf": """\
{hr} (simulated) - Strategic plan 2026 to 2028

Approved by the board. Owner of this plan: {maya}, Property Manager.

Goal 1. Occupancy. Raise portfolio occupancy to 96.5 percent by the
end of 2027.

Goal 2. Growth. Grow from 14 buildings to 16 buildings by the end of
2028. The first target is Marlin Quay.

Goal 3. Energy. Cut energy use by 12 percent against the 2024
baseline. Boiler replacements and LED lighting come first.
---
Goal 4. Service. Reach a tenant satisfaction score of 4.4 out of 5 in
the yearly survey. The 2025 score was 3.9.

Goal 5. Records. Move every work order to the digital system by June
30, 2026. Paper inspection sheets are scanned in the same week.

Review. The board reviews progress every 6 months, in February and
August.
""",
    "executive/insurance_renewal_summary_2026.pdf": """\
{hr} (simulated) - Insurance renewal summary, 2026

Carrier: {halcyon}. Broker contact: {ottoline}. Policy number
HL-PKG-2026-0098. Policy period: January 1, 2026 to December 31, 2026.

Premium. The annual premium is $186,300. The 2025 premium was
$171,000, so the increase is 8.9 percent.

Deductibles. The property deductible is $25,000 for each loss. The
flood deductible is $100,000 for each loss.

Limits. The total insured building value is $61,500,000. General
liability is $2,000,000 for each occurrence.

Conditions. The carrier requires a boiler inspection record for every
building each year and proof that fire extinguishers were inspected.
""",
    "finance/annual_financial_summary_2025.pdf": """\
{hr} (simulated) - Annual financial summary, 2025

Prepared by {priya}, Finance Manager, on January 9, 2026. Figures are
unaudited.

Revenue. Total revenue was $6,482,000.

Expenses. Operating expenses were $2,096,000.

Net operating income was $4,386,000.

Occupancy. Average occupancy for the year was 94.6 percent.

Bad debt. Rent written off as bad debt was $38,200.

Capital work. The largest capital project was the facade repair at
Alder Court, which cost $264,000.
""",
    "finance/rent_increase_schedule_2026.pdf": """\
{hr} (simulated) - Rent increase schedule, 2026

Approved by {maya} and {priya}. The increases apply to renewals that
start on or after March 1, 2026.

Building | Increase at renewal
Kestrel Tower | 3.5 percent
Dockside Lofts | 4.0 percent
Cedar Point | 2.5 percent
Alder Court | 3.0 percent
All other buildings | 3.2 percent

Cap. No single renewal increase is more than $120 a month.

Rent-stabilized units. The 11 rent-stabilized units in Juniper Row are
limited to 1.8 percent.

Leasing agents quote the new rent from this schedule. They do not
agree to a lower increase without approval from the Property Manager.
""",
    "leases/lease_renewal_terms_2026.pdf": """\
{hr} (simulated) - Lease renewal terms, 2026

For leasing agents. Owner: {devon}, Leasing Agent.

Timing. The renewal offer is sent 75 days before the lease end date.
The tenant has 30 days to answer.

Options. The tenant may renew for 12 months or 18 months. An 18-month
renewal locks the rent for the whole term.

Credit. A tenant who signs a 12-month renewal within the 30 days gets
a one-time rent credit of $200.

Month to month. A tenant who does not renew and stays pays a
month-to-month premium of $150 a month on top of the new rent.

A renewal is not offered while the tenant has an open lease violation
notice.
""",
    "leases/application_screening_criteria.pdf": """\
{hr} (simulated) - Application screening criteria

The same criteria apply to every applicant.

Fee. The application fee is $45 for each adult.

Income. Gross monthly household income is at least 2.8 times the
monthly rent.

Credit. The minimum credit score is 640. An applicant below 640 may
apply with a co-signer whose income is at least 4 times the rent.

Holding deposit. A holding deposit of $250 takes the unit off the
market. It is applied to the first month's rent.

Decision. The leasing office gives a decision within 2 business days
of a complete application.
""",
    "policies/emergency_contact_procedures.pdf": """\
{hr} (simulated) - Emergency contact procedures

For all staff. Keep a printed copy at each front desk.

After-hours line. The after-hours emergency line is 555-0142. The
on-call technician calls back within 15 minutes and is on site within
45 minutes.

Office line. The management office line is 555-0100. It is staffed on
weekdays from 8:30 am to 5:30 pm.

Fire. Call 911 first. Then call the after-hours line. Do not use an
elevator.

Gas smell. Leave the building, then call the gas utility and the
after-hours line from outside.

Flooding. Close the unit shutoff valve if it is safe. The building
main shutoff is in the meter room on the ground floor.
""",
    "policies/key_and_fob_policy.pdf": """\
{hr} (simulated) - Key and fob policy

Issue. Each unit gets 2 keys and 2 entry fobs at move-in.

Extra and lost items. An extra or replacement fob costs $35. A
replacement key costs $15. A full lock change costs $95.

Limit. A unit may have at most 4 active fobs.

Lost fobs. A lost fob is switched off within 1 business day of the
report.

Lockouts. During office hours a lockout is free. An after-hours
lockout costs $60.

Return. All keys and fobs are returned at the move-out inspection.
""",
    "leases/lease_agreement_unit_204.docx": """\
Residential Lease - Unit 204, Kestrel Tower (simulated)

Landlord: {hr}. Tenant: {t204}. Lease ID: {lease_204}.

Term. The lease runs for 12 months, from August 1, 2025 to July 31,
2026.

Rent. The monthly rent is $1,850. Rent is due on the 1st day of each
month.

Security deposit. The tenant paid a security deposit of $2,775, which
is one and one half months' rent.

Utilities. The tenant pays electricity. The landlord pays water and
heat.

Parking. No parking space comes with this lease.

Signed on July 18, 2025 by {t204} and by {devon}, Leasing Agent.
""",
    "leases/lease_agreement_unit_511.docx": """\
Residential Lease - Unit 511, Kestrel Tower (simulated)

Landlord: {hr}. Tenant: {t511}. Lease ID: {lease_511}.

Term. The lease runs for 18 months, from October 1, 2025 to March 31,
2027. The rent is locked for the whole term.

Rent. The monthly rent is $2,275. Rent is due on the 1st day of each
month.

Security deposit. The tenant paid a security deposit of $3,412.50.

Storage. Storage locker S-14 in the basement comes with the unit at no
extra cost.

Pets. One cat is approved under a separate pet addendum.

Signed on September 12, 2025 by {t511} and by {elena}, Leasing Agent.
""",
    "leases/sublet_request_procedure.docx": """\
Sublet Request Procedure (Harbor Ridge, simulated)

A tenant who wants to sublet sends a written request to the leasing
office at least 45 days before the sublet starts.

The sublet request fee is $125. It is not refunded.

A sublet lasts at most 6 months. It cannot run past the lease end
date.

The subtenant passes the same screening criteria as a new applicant.

The first tenant stays liable for the rent and for any damage.

The leasing office answers within 10 business days.
""",
    "leases/leasing_office_tour_guide.docx": """\
Leasing Office Tour Guide (Harbor Ridge, simulated)

Office hours. The leasing office is open Monday to Friday from 9:00 am
to 6:00 pm and on Saturday from 10:00 am to 2:00 pm.

Tours. A tour takes about 25 minutes. Each visitor shows a photo ID
before the tour. Self-guided tours are not offered.

Model unit. The model unit is unit 102 at Cedar Point.

Follow-up. The agent who gave the tour sends a follow-up message
within 1 business day.

Agents: {devon} and {elena}.
""",
    "policies/noise_and_quiet_hours_policy.docx": """\
Noise and Quiet Hours Policy (Harbor Ridge, simulated)

Quiet hours run from 10:00 pm to 7:00 am from Sunday to Thursday.

On Friday and Saturday, quiet hours run from 11:00 pm to 8:00 am.

Three written warnings within 12 months lead to a lease violation
notice.

Contractors do noisy work only on weekdays between 8:00 am and
5:00 pm.

A tenant reports noise to the leasing office or, at night, to the
after-hours line.
""",
    "policies/smoking_policy.docx": """\
Smoking Policy (Harbor Ridge, simulated)

Effective July 1, 2024. Smoking is not allowed in any unit, balcony or
common area. The rule covers e-cigarettes.

Smoking is allowed outdoors only, at least 25 feet from any entrance,
window or air intake.

Step | Result
First violation | Written warning
Second violation | $150 cleaning charge
Third violation | Lease violation notice

Staff who see a violation report it to the leasing office on the same
day.
""",
    "policies/package_and_mailroom_policy.docx": """\
Package and Mailroom Policy (Harbor Ridge, simulated)

The package room is open every day from 7:00 am to 9:00 pm.

A package is held for 10 days. After that it is returned to the
sender.

A package that weighs more than 50 pounds is not accepted at the front
desk.

Perishable items are held for 24 hours only.

Staff do not sign for certified mail on behalf of a tenant.
""",
    "policies/staff_time_off_policy.docx": """\
Staff Time Off Policy (Harbor Ridge, simulated)

Full-time staff earn 15 paid days off each year. After 5 years of
service the number is 20 days.

A request for time off is sent at least 14 days ahead.

At most 5 unused days carry over to the next year.

The office closes on 9 paid holidays each year. The office closure
list gives the dates.

The on-call technician may not take time off during an on-call week
without a swap.
""",
    "executive/acquisition_memo_marlin_quay.docx": """\
Acquisition Memo - Marlin Quay (simulated)

From {maya}, Property Manager, to the board. Date: December 2, 2025.

The asking price for Marlin Quay is $4,350,000. The building has 28
units and was built in 1998.

At the asking price the capitalization rate is 5.8 percent.

The due diligence period is 45 days. The target closing date is March
31, 2026.

The loan needs a down payment of 30 percent.

Recommendation: proceed to due diligence. The roof and both elevators
need an independent inspection first.
""",
    "executive/staffing_plan_2026.docx": """\
Staffing Plan 2026 (Harbor Ridge, simulated)

Harbor Ridge has 6 staff today: 2 managers, 2 leasing agents and 2
maintenance staff.

Hire 1. One more leasing agent starts in April 2026 at a salary of
$52,000 a year.

Hire 2. One part-time maintenance helper starts in May 2026 at $24 an
hour for 20 hours a week.

The 2026 payroll budget is $612,000.

The training budget is $9,500. Lockout and tagout training comes first.

Owner of this plan: {maya}. Payroll questions go to {priya}.
""",
    "executive/owner_report_q3_2025.docx": """\
Owner Report - Third Quarter 2025 (simulated)

Prepared by {maya} and {priya} for the board.

Measure | Third quarter 2025
Occupancy at quarter end | 94.1 percent
Delinquency, share of billed rent | 2.3 percent
Work orders closed | 212
Average days to close a work order | 3.4
Move-ins | 17
Move-outs | 14

The boiler at Kestrel Tower failed an inspection item in October and
is the main risk for the heating season.

Delinquency fell from 3.1 percent in the second quarter.
""",
    "maintenance/work_order_procedure.docx": """\
Work Order Procedure (Harbor Ridge, simulated)

Every job is logged as a work order before the work starts.

Priority | Respond within
Emergency | 1 hour
Urgent | 24 hours
Routine | 5 business days

The technician takes a photo before the work and a photo after it.

Parts that cost more than $500 need approval from the Maintenance
Lead, {carlos}.

A work order is closed only after the tenant or the front desk
confirms the fix.
""",
    "maintenance/winterization_checklist.docx": """\
Winterization Checklist (Harbor Ridge, simulated)

Finish every item by November 15 each year.

- Drain the irrigation lines at every building.
- Shut and drain every outside hose bib.
- Set the thermostat in each vacant unit to 55 degrees.
- Stock 40 bags of ice melt at each building.
- Test the heat tape on the roof drains.
- Check the door sweeps on every lobby door.

Report each finished building to {carlos}.
""",
    "maintenance/lockout_tagout_procedure.docx": """\
Lockout and Tagout Procedure (Harbor Ridge, simulated)

This procedure applies to boilers, elevator machine rooms and
electrical panels above 50 volts.

- Step 1. Tell the front desk which equipment goes out of service.
- Step 2. Shut the equipment down with its normal controls.
- Step 3. Open the disconnect or close the valve.
- Step 4. Fit a red lock and a tag with your name and the date.
- Step 5. Release stored energy: pressure, heat and springs.
- Step 6. Try to start the equipment to prove that it has no energy.
- Step 7. Do the work. Only the person who fitted a lock removes it.

All maintenance staff repeat this training each January.
""",
    "vendors/boiler_quote_acceptance.eml": """\
Subject: Acceptance of revised boiler quote Q-2291-R1
From: {maya} <{maya_e}>
To: {gideon} <{gideon_e}>
Date: 2025-11-19 09:40

Hello {gideon},

The board approved your revised quote Q-2291-R1 on November 18. We
accept the price of $16,950 for the new boiler at Kestrel Tower.

Please plan to start the work on January 12, 2026. Send the invoice
for the 20 percent deposit to {accounts_e}.

Thank you,
{maya}
Property Manager, {hr} (simulated)
""",
    "vendors/elevator_bid_clarification.eml": """\
Subject: Answers to your questions on bid QE-2026-014
From: {lucinda} <{lucinda_e}>
To: {maya} <{maya_e}>
Date: 2025-10-09 14:05

Hello {maya},

Here are the answers to your three questions.

The five-year load test is not part of the annual price. It costs
$2,900 for each car.

Phone monitoring of the cab emergency phones is included. We do not
bill it apart.

After month 24 the price may rise by at most 3 percent a year.

Regards,
{lucinda}
{quillfeather}
""",
    "vendors/landscaping_renewal_2026.eml": """\
Subject: Landscaping renewal for the 2026 season
From: {noelle} <{noelle_e}>
To: {maya} <{maya_e}>
Date: 2025-12-01 11:20
Attach: renewal_terms.txt

Hello {maya},

Our renewal offer is attached. The monthly price moves from $2,980 to
$3,150 on March 1, 2026.

The price covers 9 properties and 26 visits in the season, from April
to October.

Snow removal is billed apart at $95 an hour for each plow truck.

Regards,
{noelle}
{mossgate}
""",
    "vendors/pest_control_schedule_change.eml": """\
Subject: New pest control visit days from January
From: {silas} <{silas_e}>
To: {maya} <{maya_e}>
Date: 2025-12-08 08:15
Attach: visit_calendar_2026.csv

Hello {maya},

From January 2026 our routine visit moves to the second Tuesday of
each month. The monthly fee stays at $780.

A bed bug treatment is extra. It costs $425 for each unit and needs 2
visits, 14 days apart.

The calendar for the year is attached.

Regards,
{silas}
{wrenfield}
""",
    "leases/renewal_reply_unit_204.eml": """\
Subject: Your renewal question, unit 204
From: {devon} <{devon_e}>
To: {t204} <{t204_e}>
Date: 2026-01-08 10:30

Hello {t204},

Your lease ends on July 31, 2026. We send the renewal offer 75 days
before that date, so you get it on May 17, 2026.

At the 2026 increase for Kestrel Tower your new rent would be
$1,914.75 a month.

You can add your partner to the lease. Each added adult pays the $45
application fee and passes the screening first.

Regards,
{devon}
Leasing Agent, {hr} (simulated)
""",
    "leases/parking_waitlist_reply.eml": """\
Subject: Covered parking waitlist
From: {elena} <{elena_e}>
To: {t511} <{t511_e}>
Date: 2025-12-11 15:45

Hello {t511},

You are number 4 on the waitlist for a covered space at Kestrel
Tower. A covered space costs $130 a month.

We expect a space to open for you by April 2026.

An open-air space is free now at $85 a month if you want one sooner.

Regards,
{elena}
Leasing Agent, {hr} (simulated)
""",
    "leases/noise_warning_unit_309.eml": """\
Subject: Second written noise warning, unit 309
From: {devon} <{devon_e}>
To: {t309} <{t309_e}>
Date: 2025-12-15 09:05

Hello {t309},

This is your second written warning under the noise and quiet hours
policy. We had complaints about loud music after 11:30 pm on December
6 and on December 13.

A third written warning within 12 months leads to a lease violation
notice.

Please call the leasing office if you want to talk about this.

Regards,
{devon}
Leasing Agent, {hr} (simulated)
""",
    "leases/move_out_confirmation_unit_118.eml": """\
Subject: Move-out confirmed, unit 118
From: {elena} <{elena_e}>
To: {t118} <{t118_e}>
Date: 2025-11-03 13:10

Hello {t118},

We got your notice to vacate on October 28. Your move-out date is
November 30, 2025.

The move-out inspection is on November 30 at 10:00 am. Please bring
all 3 keys and both fobs.

We return the deposit within 21 days, less any lawful deductions, to
the forwarding address that you give us.

Regards,
{elena}
Leasing Agent, {hr} (simulated)
""",
    "maintenance/boiler_part_delay.eml": """\
Subject: Kestrel Tower boiler: control module delayed
From: {tomas} <{tomas_e}>
To: {carlos} <{carlos_e}>
Date: 2025-12-04 07:50

{carlos},

The relief valve came with order PO-4471 and is fitted. The burner
control module is on back order until December 19.

Until then the boiler runs at 60 percent output. I put 6 electric
space heaters in the Kestrel Tower lobby and the two stairwells.

I logged this as work order WO-1199.

{tomas}
""",
    "maintenance/after_hours_leak_unit_309.eml": """\
Subject: After-hours leak, Kestrel Tower unit 309
From: {carlos} <{carlos_e}>
To: {maya} <{maya_e}>
Date: 2025-11-22 06:20

{maya},

The tenant in unit 309, {t309}, called the after-hours line at 2:10 am
about water on the kitchen floor. The braided supply line under the
kitchen sink had burst.

I shut the water off at 2:35 am. Unit 209 below has about 12 square
feet of wet ceiling.

The repair is work order WO-1187. The ceiling in unit 209 is work
order WO-1188. Three air movers run in unit 209 for 3 days.

{carlos}
""",
    "maintenance/elevator_outage_notice_dockside.eml": """\
Subject: Dockside Lofts car 1 out of service, January 6 to 9
From: {carlos} <{carlos_e}>
To: {tomas} <{tomas_e}>
Date: 2026-01-02 16:00

{tomas},

Car 1 at Dockside Lofts is out of service from January 6 to January
9, 2026. {quillfeather} replaces the door operator.

Car 2 stays in service. The technician arrives at 8:00 am on January
6 and needs the machine room key.

Put the outage notices on floors 1 to 6 by January 3. A resident who
needs help with stairs calls 555-0142.

{carlos}
""",
    "maintenance/hvac_filter_order.eml": """\
Subject: HVAC filter order placed
From: {tomas} <{tomas_e}>
To: {carlos} <{carlos_e}>
Date: 2025-12-10 12:25

{carlos},

I ordered 240 filters, size 16 by 25 by 1, rated MERV 11. Each filter
costs $3.85, so the order total is $924.

The filters arrive on December 17. They go to the Cedar Point storage
room.

That covers the first two filter changes of 2026.

{tomas}
""",
    "finance/insurance_premium_invoice.eml": """\
Subject: Invoice for the 2026 package policy premium
From: {ottoline} <{ottoline_e}>
To: {priya} <{priya_e}>
Date: 2025-12-12 10:00
Attach: invoice_HL-2026-0098.txt

Hello {priya},

The invoice for the 2026 premium of $186,300 is attached.

You can pay in 4 quarterly instalments of $46,575. The first
instalment is due on January 15, 2026.

If you pay the whole premium by January 10, 2026 you get a 2 percent
discount, which is $3,726.

Regards,
{ottoline}
{halcyon}
""",
    "finance/property_tax_appeal_result.eml": """\
Subject: Alder Court property tax appeal: we won
From: {priya} <{priya_e}>
To: {maya} <{maya_e}>
Date: 2025-12-18 17:15
Attach: assessment_notice.txt

{maya},

The appeal for Alder Court worked. The assessed value drops from
$7,900,000 to $7,350,000.

That saves $8,140 in tax each year. We also get a refund of $4,070 for
2025, which should arrive by February 28, 2026.

The notice is attached. It lists our tax ID {tax_hr}.

{priya}
""",
    "maintenance/on_call_rotation_notes.txt": """\
ON-CALL ROTATION NOTES (Harbor Ridge, simulated)

{carlos} takes odd-numbered weeks. {tomas} takes even-numbered weeks.
The handoff is every Monday at 7:00 am.

On-call pay is $180 for the week.
A callout pays 1.5 times the hourly rate, with a minimum of 2 hours.

Carry the on-call phone and the master key ring K-1.
If a boiler is down, call the {brasswick} emergency line: 555-0177.
If an elevator is stuck with a person inside, call 911 first.

Swap weeks only with a text to {maya} before Friday noon.
""",
    "maintenance/boiler_room_shutdown_checklist.txt": """\
BOILER ROOM SHUTDOWN CHECKLIST - KESTREL TOWER (simulated)

1. Tell the front desk that heat will be off.
2. Switch the burner off at panel BP-2.
3. Close the gas cock with the yellow handle.
4. Wait 20 minutes for the boiler to cool.
5. Check that the pressure gauge reads below 5 psi.
6. Close the supply and return isolation valves.
7. Fit your red lock and tag on panel BP-2.
8. Write the time in the boiler room log.
9. Call {carlos} if the pressure does not drop.
""",
    "maintenance/tool_inventory_notes.txt": """\
TOOL INVENTORY NOTES (Harbor Ridge maintenance shop, simulated)

Count the tools on the first Friday of each month.

3 cordless drills, on the charging shelf
2 drain snakes: one 25 ft and one 50 ft
1 thermal camera, kept in locked cabinet C
4 ladders, the tallest is 28 ft
2 wet vacuums
1 pipe threader, shared with the Cedar Point shop

Sign each tool out on the clipboard by the door.
A lost tool is reported to {carlos} on the same day.
The thermal camera needs a signature from {carlos} or {tomas}.
""",
    "policies/office_closure_dates_2026.txt": """\
OFFICE CLOSURE DATES 2026 (Harbor Ridge, simulated)

The management office and the leasing office close on these 9 days:

January 1
January 19
February 16
May 25
July 3
September 7
November 26
November 27
December 25

The after-hours emergency line stays open on every closure day.
Rent that falls due on a closure day is due on the next business day.
""",
    "policies/trash_and_recycling_schedule.txt": """\
TRASH AND RECYCLING SCHEDULE (Harbor Ridge, simulated)

Trash pickup: Monday and Thursday.
Recycling pickup: Wednesday.
Bins are at the curb by 6:30 am on pickup days.

Bulk pickup: the first Saturday of each month.
Book a bulk pickup at least 48 hours ahead at the leasing office.
The first 2 bulk items are free. Each extra item costs $20.

Do not put cardboard in the trash chute. Flatten it for recycling.
Paint, batteries and motor oil go to the maintenance shop.
""",
}

# Scanned paper: rendered to tilted JPEG pages with no text layer.
SCANS: dict[str, str] = {
    "maintenance/boiler_inspection_sheet_kestrel_tower.pdf": """\
BOILER INSPECTION SHEET (simulated)

Building: Kestrel Tower. Boiler room B1.

Inspection date: October 14, 2025.

Inspector: {tomas}, Maintenance Technician.

Operating pressure: 14 psi.

Supply water temperature: 178 degrees F.

Low-water cutoff test: PASS.

Flame sensor: PASS.

Relief valve: FAIL. The valve weeps at the seat.
---
BOILER INSPECTION SHEET, page 2

Action: replace the relief valve within 10 days.

The heat exchanger shows scale. The boiler is 27 years old.

Advice: replace the boiler before the 2026 heating season.

Signed: {tomas}. Reviewed: {carlos}.
""",
    "maintenance/fire_extinguisher_inspection_log.pdf": """\
FIRE EXTINGUISHER INSPECTION LOG (simulated)

Building: Dockside Lofts.

Inspected by {corbel} on August 21, 2025.

Extinguishers checked: 38.

Replaced: 3. Recharged: 5.

Tag color for this year: green.

Technician license number: FP-7731.

Next inspection due: August 2026.
""",
    "maintenance/elevator_inspection_certificate_dockside.pdf": """\
ELEVATOR INSPECTION CERTIFICATE (simulated)

Issued by the Port Sable Building Department, a made-up office.

Building: Dockside Lofts. Car 2.

Certificate number: EL-55-0932.

Rated capacity: 2,500 pounds.

Inspection date: September 9, 2025.

This certificate expires on September 30, 2026.

Inspector: {mirabel}.
""",
    "maintenance/roof_inspection_report_alder_court.pdf": """\
ROOF INSPECTION REPORT (simulated)

Building: Alder Court. Inspected on May 5, 2025 by {carlos}.

South slope: 6 cracked tiles.

North gutter: detached over a length of 9 feet.

Chimney flashing: good.

Repair estimate: $1,840.

Repair due by June 15, 2025.
""",
    "leases/parking_addendum_unit_312.pdf": """\
PARKING ADDENDUM (simulated)

Tenant: {t312}. Unit 312, Dockside Lofts.

Lease ID: {lease_312}.

Assigned parking space: P-27.

Parking fee: $85 a month, due with the rent.

Start date: February 1, 2026.

One vehicle only. No trailers or boats.

Signed by {t312} and by {devon}, Leasing Agent.
""",
    "leases/move_out_inspection_unit_118.pdf": """\
MOVE-OUT INSPECTION FORM (simulated)

Tenant: {t118}. Unit 118, Dockside Lofts.

Lease ID: {lease_118}.

Move-out date: November 30, 2025. Keys returned: 3.

Carpet cleaning: $140.

Wall repair: $125.

Total deductions: $265.

Deposit held: $1,640. Refund due: $1,375.

Inspected by {elena}, Leasing Agent.
""",
    "leases/pet_addendum_unit_407.pdf": """\
PET ADDENDUM (simulated)

Tenant: {t407}. Unit 407, Kestrel Tower.

Lease ID: {lease_407}.

Pet: one dog, a beagle mix named Biscuit.

Weight: 32 pounds.

Pet deposit paid: $450. Pet rent: $40 a month.

Vaccination record on file: yes.

Signed on January 20, 2026 by {t407} and by {elena}.
""",
    "vendors/vendor_tax_form_wrenfield.pdf": """\
VENDOR TAX INFORMATION FORM (simulated)

Vendor: {wrenfield}.

Tax ID: {tax_wrenfield}.

Contact: {silas}.

Remit address: 42 Lantern Way, Port Sable.

Payment terms: net 30 days.

Signed on March 3, 2025 by {silas}.
""",
    "vendors/cleaning_contract_signature_page.pdf": """\
CLEANING CONTRACT - SIGNATURE PAGE (simulated)

Vendor: {dapplegate}.

Service: common-area cleaning in 5 buildings.

Price: $2,480 a month.

Visits: 5 nights each week.

Start date: July 1, 2025.

Either party may end this contract with 30 days' written notice.

Signed for {hr}: {maya}.
""",
    "vendors/delivery_receipt_boiler_parts.pdf": """\
DELIVERY RECEIPT (simulated)

Supplier: {saltmarsh}.

Purchase order: PO-4471.

Delivered on December 2, 2025 to Kestrel Tower.

2 circulator pumps.

1 relief valve.

4 isolation valves.

Invoice total: $1,312.

Received by {carlos}.
""",
}

_PET_POLICY = """\
{hr} (simulated) - Pet policy

Effective date: {date}. This policy replaces every earlier pet policy.
It applies to every residential unit.

Deposit and pet rent. A refundable pet deposit of {deposit} is due for
each pet before move-in. Monthly pet rent is {pet_rent} for each pet.

Limits. A household may keep at most 2 pets. A dog may weigh at most
{weight} pounds when fully grown. An aquarium larger than 30 gallons
needs written approval from the Property Manager.

Records. The tenant gives the leasing office a vaccination record and
a photo of each pet. The record is renewed every 12 months.

Conduct. Dogs are on a leash in every hallway, lobby and courtyard.
Three verified complaints within 6 months end the pet approval.

Service animals and support animals are not pets. No deposit, pet rent
or weight limit applies to them.

Questions go to the leasing office: {leasing_e}.
"""

_LATE_FEE_POLICY = """\
{hr} (simulated) - Late fee policy

Effective date: {date}. This policy replaces every earlier late fee
policy.

Due date. Rent is due on the 1st day of each month.

Late fee. Rent is late after the {grace} day of the month. The late
fee is {fee}. It is charged once for each late month.

Returned payments. A payment that the bank returns costs the tenant
{returned}.

Waiver. The Property Manager may waive one late fee in any 12 months
for a tenant with no earlier late payment.

Payment plans. A tenant who cannot pay asks the leasing office for a
payment plan before the due date.
"""

_BOILER_QUOTE = """\
{brasswick} - Quote {number}

Prepared for {hr} (a simulated customer). Quote date: {date}.
Contact: {gideon}, {gideon_e}.

Job. Replace the heating boiler in boiler room B1 at Kestrel Tower.

Equipment. {equipment}

Price. The quoted price is {price}. The price covers removal of the
old boiler, the new boiler, piping, controls and start-up.

Schedule. The work takes {days} working days. Heat is off for at most
2 days.

Warranty. The heat exchanger warranty is {warranty} years.

Terms. A deposit of 20 percent is due on acceptance. This quote is
valid for 30 days.
"""

_OPERATING_BUDGET = """\
{hr} (simulated) - Operating budget, 2026 ({status})

Prepared by {priya}, Finance Manager. Budget date: {date}.

Total. The total 2026 operating budget is {total}.

Line | Amount
Payroll | $612,000
Repairs and maintenance | {repairs}
Utilities | $455,000
Insurance | {insurance}
Reserve contribution | {reserve}
All other costs | {other}

Note. {note}
"""

_LEASE_TEMPLATE = """\
Residential Lease Template (Harbor Ridge, simulated)

Template date: {date}. Leasing agents fill in the blanks for each new
lease. Nobody changes a numbered term without approval from the
Property Manager.

1. Parties

The landlord is {hr}. The tenant is each adult named on the first
page.

2. Term

The standard term is 12 months. An 18-month term needs approval from
the Property Manager.

3. Rent

Rent is due on the 1st day of each month. The tenant pays through the
tenant portal or by check at the leasing office.

4. Security deposit

The security deposit equals {deposit}. It is returned within 21 days
after move-out, less lawful deductions.

5. Late rent

The late fee policy in force on the due date applies. This lease does
not repeat the amounts.

6. Utilities

The tenant pays electricity. The landlord pays water, sewer, trash and
heat.

7. Occupancy

At most 2 people for each bedroom may live in the unit. A guest who
stays more than 14 nights in one month needs written approval.

8. Pets

A pet needs a signed pet addendum. The pet policy in force on the
signing date applies.

9. Renter's insurance

The tenant keeps renter's insurance with liability cover of at least
{liability} for the whole term.

10. Maintenance and entry

The tenant reports defects to the leasing office. The landlord may
enter with 24 hours' written notice, or at once in an emergency.

11. Alterations

The tenant does not paint, drill into tile or change a lock without
written approval.

12. Notice to vacate

The tenant gives written notice at least {notice} days before the
lease end date.

13. Early termination

The tenant may end the lease early by paying a fee of 2 months' rent
and giving the same notice.

14. Subletting

A sublet needs written approval under the sublet request procedure.

15. Fees

Fee | Amount
Lock change | $95
Extra fob | $35
Sublet request | $125
Early termination | 2 months' rent

16. Signatures

Each adult tenant and one leasing agent sign and date the last page.
"""

_PM_SCHEDULE = """\
Preventive Maintenance Schedule (Harbor Ridge, simulated)

Issued on {date} by {carlos}, Maintenance Lead. This schedule replaces
every earlier schedule.

Task | Interval | Owner
HVAC filter change in every unit | Every {filter_days} days | {tomas}
Boiler inspection | {boiler} | {carlos}
Fire pump test | Every month | {carlos}
Roof drain clearing | {drains} times a year | {tomas}
Emergency light test | Every 6 months | {tomas}
Elevator machine room check | Every week | {carlos}

Filters. {filter_note}

Boilers. Each boiler inspection uses the boiler inspection sheet. A
failed relief valve is replaced within 10 days.

Records. Each finished task is logged as a work order with the prefix
PM.
"""

# Superseded families: "{}" in the path takes the version tag. v2 supersedes v1.
VERSIONED: dict[str, tuple[str, dict[str, dict[str, str]]]] = {
    "policies/pet_policy_{}.pdf": (
        _PET_POLICY,
        {
            "v1_2025-03-01": {
                "date": "March 1, 2025",
                "deposit": "$300",
                "pet_rent": "$25",
                "weight": "40",
            },
            "v2_2026-01-15": {
                "date": "January 15, 2026",
                "deposit": "$450",
                "pet_rent": "$40",
                "weight": "55",
            },
        },
    ),
    "policies/late_fee_policy_{}.pdf": (
        _LATE_FEE_POLICY,
        {
            "v1_2025-01-01": {
                "date": "January 1, 2025",
                "grace": "5th",
                "fee": "$50",
                "returned": "$30",
            },
            "v2_2026-01-01": {
                "date": "January 1, 2026",
                "grace": "3rd",
                "fee": "$75",
                "returned": "$35",
            },
        },
    ),
    "vendors/boiler_service_quote_{}.pdf": (
        _BOILER_QUOTE,
        {
            "v1_2025-09-12": {
                "number": "Q-2291",
                "date": "September 12, 2025",
                "equipment": "One cast-iron boiler, model BW-900.",
                "price": "$18,400",
                "days": "10",
                "warranty": "5",
            },
            "v2_2025-11-03": {
                "number": "Q-2291-R1 (revised)",
                "date": "November 3, 2025",
                "equipment": "One condensing boiler, model BW-1150C.",
                "price": "$16,950",
                "days": "8",
                "warranty": "10",
            },
        },
    ),
    "finance/operating_budget_{}.pdf": (
        _OPERATING_BUDGET,
        {
            "v1_2025-10-20": {
                "status": "draft",
                "date": "October 20, 2025",
                "total": "$2,140,000",
                "repairs": "$388,000",
                "insurance": "$171,000",
                "reserve": "$120,000",
                "other": "$394,000",
                "note": "This draft uses the 2025 insurance premium.",
            },
            "v2_2025-12-08": {
                "status": "approved",
                "date": "December 8, 2025",
                "total": "$2,215,000",
                "repairs": "$415,000",
                "insurance": "$186,300",
                "reserve": "$150,000",
                "other": "$396,700",
                "note": "The board approved this budget by email on December 8.",
            },
        },
    ),
    "leases/standard_lease_template_{}.docx": (
        _LEASE_TEMPLATE,
        {
            "v1_2024-06-01": {
                "date": "June 1, 2024",
                "deposit": "one month's rent",
                "liability": "$100,000",
                "notice": "30",
            },
            "v2_2025-07-01": {
                "date": "July 1, 2025",
                "deposit": "one and one half months' rent",
                "liability": "$300,000",
                "notice": "60",
            },
        },
    ),
    "maintenance/preventive_maintenance_schedule_{}.docx": (
        _PM_SCHEDULE,
        {
            "v1_2025-02-10": {
                "date": "February 10, 2025",
                "filter_days": "90",
                "boiler": "Twice a year",
                "drains": "2",
                "filter_note": "Filters are rated MERV 8.",
            },
            "v2_2025-12-01": {
                "date": "December 1, 2025",
                "filter_days": "60",
                "boiler": "Every quarter",
                "drains": "4",
                "filter_note": (
                    "Filters are rated MERV 11. The shorter interval follows"
                    " the air-quality complaints of 2025."
                ),
            },
        },
    ),
}

# Exact byte copies: copy path -> original path.
DUPLICATES = {
    "leases/rent_increase_schedule_2026.pdf": "finance/rent_increase_schedule_2026.pdf",
    "policies/smoking_policy_copy.docx": "policies/smoking_policy.docx",
    "maintenance/winterization_checklist_copy.docx": (
        "maintenance/winterization_checklist.docx"
    ),
    "maintenance/boiler_room_shutdown_checklist_copy.txt": (
        "maintenance/boiler_room_shutdown_checklist.txt"
    ),
}

_UTILITIES = [
    ("Alder Court", 41200, 28650, 17300),
    ("Birch Landing", 36750, 24100, 15820),
    ("Cedar Point", 52300, 33900, 21460),
    ("Dockside Lofts", 68900, 41250, 27730),
    ("Eastgate Terrace", 29400, 19800, 12950),
    ("Fernhill Commons", 33150, 22700, 14100),
    ("Gull Harbor House", 27600, 18450, 11380),
    ("Heron Walk", 44800, 30200, 18640),
    ("Ironwood Flats", 31900, 21350, 13270),
    ("Juniper Row", 25700, 17900, 10890),
    ("Kestrel Tower", 81500, 52400, 32100),
    ("Larkspur Place", 30250, 20600, 12480),
    ("Mossbank House", 26900, 18100, 11940),
    ("Northlight Annex", 38400, 0, 9870),  # all-electric: gas is a real 0
]
_WO_HEAD = [
    "Work Order",
    "Date",
    "Building",
    "Unit",
    "Issue",
    "Assigned To",
    "Labor Hours",
    "Parts Cost",
    "Status",
]
_C, _T, _KT, _DL = "{carlos}", "{tomas}", "Kestrel Tower", "Dockside Lofts"

# Workbooks: path -> sheet -> rows. Row 1 is the header. A row of None is blank.
SHEETS: dict[str, dict[str, list[list]]] = {
    "finance/rent_roll_2026-01.xlsx": {
        "RentRoll": [
            [
                "Unit",
                "Building",
                "Tenant",
                "Lease ID",
                "Monthly Rent",
                "Balance Due",
                "Lease End",
            ],
            [204, _KT, "{t204}", "{lease_204}", 1850, 0, "2026-07-31"],
            [309, _KT, "{t309}", "{lease_309}", 1720, 1720, "2026-05-31"],
            [407, _KT, "{t407}", "{lease_407}", 1990, 0, "2027-01-31"],
            [511, _KT, "{t511}", "{lease_511}", 2275, 0, "2027-03-31"],
            [118, _DL, None, None, 1695, 0, None],
            [312, _DL, "{t312}", "{lease_312}", 1905, 0, "2026-09-30"],
            [420, _DL, "{t420}", "{lease_420}", 2040, 0, "2026-11-30"],
            [102, "Cedar Point", None, None, 0, 0, None],
            [215, "Cedar Point", "{t215}", "{lease_215}", 1560, 0, "2026-04-30"],
            [330, "Cedar Point", "{t330}", "{lease_330}", 1610, 75, "2026-08-31"],
            [12, "Alder Court", "{t12}", "{lease_12}", 1480, 0, "2026-06-30"],
            [27, "Alder Court", "{t27}", "{lease_27}", 1525, 0, "2026-10-31"],
            [201, "Heron Walk", "{t201}", "{lease_201}", 1775, 0, "2026-02-28"],
            [305, "Heron Walk", "{t305}", "{lease_305}", 1830, 340.5, "2026-12-31"],
            [8, "Juniper Row", "{t8}", "{lease_8}", 1295, 0, "2026-03-31"],
            [14, "Juniper Row", "{t14}", "{lease_14}", 1310, 0, "2026-06-15"],
        ],
    },
    "finance/utility_costs_2025.xlsx": {
        "Utilities": [
            ["Building", "Electric", "Gas", "Water", "Total"],
            *([b, e, g, w, e + g + w] for b, e, g, w in _UTILITIES),
        ],
    },
    "finance/accounts_payable_aging_2026-01.xlsx": {
        "Aging": [
            [
                "Vendor",
                "Invoice",
                "Invoice Date",
                "Amount",
                "Days Outstanding",
                "Disputed",
            ],
            ["{brasswick}", "BW-8841", "2025-12-20", 3390, 12, False],
            ["{saltmarsh}", "SM-20931", "2025-12-02", 1312, 30, False],
            ["{mossgate}", "MG-1207", "2025-12-01", 2980, 31, False],
            ["{dapplegate}", "DC-0612", "2026-01-01", 2480, 0, False],
            ["{wrenfield}", "WP-3318", "2025-10-15", 425, 78, True],
            ["{corbel}", "CV-5570", "2025-08-25", 1290, 129, False],
            ["{quillfeather}", "QE-0101", "2026-01-01", 4050, 0, False],
            ["{halcyon}", "HL-2026-0098", "2025-12-12", 46575, 20, False],
        ],
    },
    "vendors/vendor_contract_register.xlsx": {
        "Contracts": [
            [
                "Vendor",
                "Service",
                "Annual Value",
                "Start",
                "End",
                "Insurance On File",
                "Contact",
            ],
            [
                "{quillfeather}",
                "Elevator maintenance",
                48600,
                "2026-01-01",
                "2028-12-31",
                True,
                "{lucinda}",
            ],
            [
                "{brasswick}",
                "Boiler service plan",
                7200,
                "2025-07-01",
                "2026-06-30",
                True,
                "{gideon}",
            ],
            [
                "{mossgate}",
                "Landscaping",
                37800,
                "2026-03-01",
                "2027-02-28",
                True,
                "{noelle}",
            ],
            [
                "{wrenfield}",
                "Pest control",
                9360,
                "2025-04-01",
                "2026-03-31",
                True,
                "{silas}",
            ],
            [
                "{dapplegate}",
                "Common-area cleaning",
                29760,
                "2025-07-01",
                "2026-06-30",
                True,
                None,
            ],
            [
                "{corbel}",
                "Fire extinguisher inspection",
                6450,
                "2025-01-01",
                "2026-12-31",
                True,
                None,
            ],
            [
                "{thistledown}",
                "Roof bid, not awarded",
                0,
                None,
                None,
                False,
                "{percival}",
            ],
            ["{saltmarsh}", "Plumbing parts on account", 0, None, None, False, None],
        ],
    },
    "vendors/bid_comparison_elevator_2026.xlsx": {
        "Bids": [
            [
                "Bidder",
                "Annual Price",
                "Monthly Payment",
                "Trapped Passenger Response Hours",
                "Term Months",
                "Price Fixed Months",
                "Selected",
            ],
            ["{quillfeather}", 48600, 4050, 2, 36, 24, True],
            ["{pellmont}", 53900, 4491.67, 1, 36, 12, False],
            ["{vantro}", 51200, 4266.67, 3, 60, 36, False],
        ],
        "Scoring": [
            ["Bidder", "Price Score", "Service Score", "References Score", "Total"],
            ["{quillfeather}", 38, 31, 18, 87],
            ["{pellmont}", 30, 36, 17, 83],
            ["{vantro}", 34, 25, 15, 74],
        ],
    },
    "maintenance/work_order_log_2025_q4.xlsx": {
        "Log": [
            _WO_HEAD,
            ["WO-1142", "2025-10-02", _KT, "511", "Dishwasher will not drain", _T]
            + [1.5, 0, "Closed"],
            ["WO-1145", "2025-10-06", _DL, "Lobby", "Entry door closer leaks oil", _C]
            + [2, 64.5, "Closed"],
            ["WO-1149", "2025-10-09", "Cedar Point", "215", "Bathroom fan is noisy", _T]
            + [1, 38, "Closed"],
            ["WO-1153", "2025-10-14", _KT, "Boiler room", "Relief valve weeps", _T]
            + [3, 212, "Closed"],
            ["WO-1158", "2025-10-20", "Alder Court", "27", "Window will not latch", _C]
            + [0.5, 0, "Closed"],
            ["WO-1161", "2025-10-23", "Heron Walk", "305", "Disposal is jammed", _T]
            + [0.75, 0, "Closed"],
            ["WO-1166", "2025-10-29", "Juniper Row", "8", "Radiator does not heat", _C]
            + [2.5, 47.25, "Closed"],
            [None] * 9,
            ["WO-1170", "2025-11-03", _DL, "420", "Smoke alarm chirps", _T]
            + [0.25, 6, "Closed"],
            ["WO-1174", "2025-11-07", _KT, "204", "Kitchen faucet drips", _T]
            + [1, 22.4, "Closed"],
            ["WO-1179", "2025-11-12", "Cedar Point", "330", "Closet door off track", _C]
            + [0.5, 0, "Closed"],
            ["WO-1183", "2025-11-18", "Heron Walk", "Roof", "Drain full of leaves", _C]
            + [2, 0, "Closed"],
            ["WO-1187", "2025-11-22", _KT, "309", "Supply line burst under sink", _C]
            + [4.5, 86, "Closed"],
            ["WO-1188", "2025-11-22", _KT, "209", "Ceiling water damage", _T]
            + [6, 310, "Open"],
            ["WO-1192", "2025-11-26", "Alder Court", "12", "Oven igniter failed", _T]
            + [1.25, 54, "Closed"],
            [None] * 9,
            ["WO-1196", "2025-12-01", _DL, "118", "Turnover: carpet and wall", _C]
            + [9, 265, "Closed"],
            ["WO-1199", "2025-12-04", _KT, "Boiler room", "Control module delayed", _T]
            + [2, 0, "Waiting on parts"],
            ["WO-1203", "2025-12-09", "Juniper Row", "14", "Hallway light is out", _T]
            + [0.25, 4.5, "Closed"],
            ["WO-1207", "2025-12-12", "Heron Walk", "201", "Thermostat reads wrong", _C]
            + [1, 71, "Closed"],
            ["WO-1211", "2025-12-16", "Cedar Point", "102", "Model unit blinds", _T]
            + [0.5, 29, "Closed"],
            ["WO-1215", "2025-12-19", _DL, "312", "Dryer vent is blocked", _C]
            + [1.5, 0, "Closed"],
            [
                "WO-1219",
                "2025-12-23",
                "Alder Court",
                "Courtyard",
                "Gate latch broke",
                _C,
            ]
            + [1, 18.75, "Open"],
            ["WO-1224", "2025-12-30", _KT, "407", "Bedroom outlet is dead", _T]
            + [1.75, 12, "Closed"],
        ],
        "Summary": [
            ["Month", "Opened", "Closed", "Open At Month End"],
            ["October 2025", 7, 7, 0],
            ["November 2025", 7, 6, 1],
            ["December 2025", 8, 6, 2],
        ],
    },
}

_SHIFT_NOTES = {
    2: "Saltmarsh delivered order PO-4471: pumps and valves.",
    4: "Burner control module on back order. Boiler held at 60 percent.",
    9: "Replaced the hallway light on floor 2 at Juniper Row.",
    15: "Salted all walks. Used 11 bags at Kestrel Tower.",
    19: "Control module fitted. Boiler back to full output at 3:40 pm.",
    24: "Frozen hose bib on the east wall of Alder Court. Thawed and capped.",
    28: "Snow, 7 inches. The plow contractor cleared the lots by 6:15 am.",
    31: "Year-end meter readings taken at all 14 buildings.",
}


def _shift_log() -> str:
    """Two lines per day, so the file runs past 60 lines (2 pseudo-pages)."""
    lines = [
        "MAINTENANCE SHIFT LOG, DECEMBER 2025 (Harbor Ridge, simulated)",
        "One entry per day. Boiler pressure is read at Kestrel Tower.",
        "",
    ]
    for day in range(1, 32):
        lead = "{carlos}" if day % 2 else "{tomas}"
        psi = 12 + day * 7 % 5
        lines.append(f"2025-12-{day:02d} shift lead {lead}. Boiler pressure {psi} psi.")
        note = _SHIFT_NOTES.get(day, "Nothing to report.")
        lines.append(f"2025-12-{day:02d} note: {note}")
    lines += [
        "",
        "MONTH SUMMARY",
        "After-hours callouts: 5.",
        "Ice melt used: 46 bags.",
        "Open work orders at month end: 2.",
        "The boiler replacement at Kestrel Tower starts on January 12, 2026.",
    ]
    return "\n".join(lines) + "\n"


DOCS["maintenance/shift_log_2025-12.txt"] = _shift_log()

# --- Rendering ---------------------------------------------------------------

_PDF_DATE = "D:20260102090000Z"
_ZIP_DATE = (2026, 1, 2, 0, 0, 0)
_CORE_DATES = re.compile(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*")
_PACIFIC = timezone(timedelta(hours=-8))
_PAGE = (612, 792)  # US Letter, in points
_BOX = pymupdf.Rect(72, 72, 540, 720)


def _pages(text: str) -> list[list[str]]:
    """Split authored text into pages of blocks (see the note above DOCS)."""
    pages = []
    for raw_page in text.split("\n---\n"):
        blocks = []
        for raw in raw_page.split("\n\n"):
            lines: list[str] = []
            for line in raw.strip().splitlines():
                if lines and not line.startswith("- ") and " | " not in line:
                    lines[-1] += " " + line.strip()
                else:
                    lines.append(line.strip())
            if lines:
                blocks.append("\n".join(lines))
        pages.append(blocks)
    return pages


def _numbered(pages: list[str]) -> dict[str, str]:
    return {str(number): text for number, text in enumerate(pages, start=1)}


def _text_page(doc: pymupdf.Document, text: str, fontsize: int) -> None:
    page = doc.new_page(width=_PAGE[0], height=_PAGE[1])
    if page.insert_textbox(_BOX, text, fontsize=fontsize, fontname="helv") < 0:
        raise ValueError(f"page text does not fit: {text[:60]!r}")


def _pdf_bytes(doc: pymupdf.Document) -> bytes:
    """Fixed dates and no random /ID, so the same input gives the same bytes."""
    doc.set_metadata(
        {
            "producer": "Harbor Ridge simulation",
            "creationDate": _PDF_DATE,
            "modDate": _PDF_DATE,
        }
    )
    return doc.tobytes(no_new_id=True, deflate=False, garbage=0)


def _text_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        _text_page(doc, text, 11)
    return _pdf_bytes(doc)


def _scan_pdf(pages: list[str], rng: random.Random) -> bytes:
    """Image-only PDF: each page is a tilted 200 dpi grey JPEG of 12 pt text."""
    out = pymupdf.open()
    for text in pages:
        angle = rng.choice((-1, 1)) * rng.uniform(1.0, 2.0)
        source = pymupdf.open()
        _text_page(source, text, 12)
        tilted = pymupdf.open()
        page = tilted.new_page(width=_PAGE[0], height=_PAGE[1])
        page.show_pdf_page(page.rect, source, 0, rotate=angle)
        pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY, alpha=False)
        pix.set_dpi(200, 200)
        jpeg = pymupdf.open(stream=pix.tobytes("jpeg", jpg_quality=70), filetype="jpeg")
        # insert_image would name the image with a per-process counter.
        out.insert_pdf(pymupdf.open("pdf", jpeg.convert_to_pdf()))
    return _pdf_bytes(out)


def _rezip(data: bytes) -> bytes:
    """Rewrite an Office file with fixed entry times and fixed document dates."""
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as source,
        zipfile.ZipFile(buffer, "w") as target,
    ):
        for name in source.namelist():
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            body = source.read(name)
            if name == "docProps/core.xml":  # openpyxl stamps the save time here
                body = _CORE_DATES.sub(rb"\g<1>2026-01-02T09:00:00Z", body)
            target.writestr(info, body)
    return buffer.getvalue()


def _docx(blocks: list[str]) -> bytes:
    document = docx.Document()
    document.add_heading(blocks[0], 0)
    for block in blocks[1:]:
        lines = block.split("\n")
        if all(" | " in line for line in lines):
            rows = [line.split(" | ") for line in lines]
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for r, cells in enumerate(rows):
                for c, cell in enumerate(cells):
                    table.cell(r, c).text = cell
        else:
            for line in lines:
                document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return _rezip(buffer.getvalue())


def _xlsx(sheets: dict[str, list[list]]) -> bytes:
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for title, rows in sheets.items():
        sheet = workbook.create_sheet(title)
        for row in rows:
            sheet.append([c.format_map(FAKE) if isinstance(c, str) else c for c in row])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return _rezip(buffer.getvalue())


def _row_text(row: tuple) -> str:
    return " | ".join("" if c is None else str(c).strip() for c in row)


def _xlsx_truth(data: bytes) -> dict[str, str]:
    """Read the saved workbook back, so the text is what a reader will see."""
    truth = {}
    for sheet in openpyxl.load_workbook(io.BytesIO(data), data_only=True):
        rows = list(sheet.iter_rows(values_only=True))
        kept = [
            (number, _row_text(row))
            for number, row in enumerate(rows[1:], start=2)
            if any(c is not None and str(c).strip() for c in row)
        ]
        for i in range(0, len(kept), 10):
            group = kept[i : i + 10]
            locator = f"{sheet.title}:{group[0][0]}-{group[-1][0]}"
            body = "\n".join(text for _, text in group)
            truth[locator] = _row_text(rows[0]) + "\n" + body
    return truth


def _eml(text: str) -> bytes:
    head, body = text.split("\n\n", 1)
    fields = dict(line.split(": ", 1) for line in head.splitlines())
    sent = datetime.strptime(fields["Date"], "%Y-%m-%d %H:%M")
    message = EmailMessage()
    message["Subject"] = fields["Subject"]
    message["From"] = fields["From"]
    message["To"] = fields["To"]
    message["Date"] = format_datetime(sent.replace(tzinfo=_PACIFIC))
    message.set_content(body, cte="7bit")  # the body keeps its typed line breaks
    for name in filter(None, fields.get("Attach", "").split(", ")):
        message.add_attachment("Simulated attachment. No real data.\n", filename=name)
        message.set_boundary("harbor-ridge-sim-boundary")
    return message.as_bytes()


def _eml_truth(data: bytes) -> dict[str, str]:
    message = message_from_bytes(data, policy=policy.default)
    names = [part.get_filename() for part in message.iter_attachments()]
    body = message.get_body(preferencelist=("plain",)).get_content().strip()
    return {
        "msg:1": (
            f"Subject: {message['Subject']}\nFrom: {message['From']}\n"
            f"To: {message['To']}\nDate: {message['Date']}\n"
            f"Attachments: {', '.join(names) or 'none'}\n\n{body}"
        )
    }


def _render(rel: str, text: str, rng: random.Random) -> tuple[str, bytes, dict]:
    """Return (format, file bytes, ground truth) for one authored document."""
    suffix = Path(rel).suffix
    if suffix == ".txt":
        lines = [line for line in text.splitlines() if line.strip()]
        pages = ["\n".join(lines[i : i + 60]) for i in range(0, len(lines), 60)]
        return "txt", text.encode("ascii"), _numbered(pages)
    if suffix == ".eml":
        data = _eml(text)
        return "eml", data, _eml_truth(data)
    pages = _pages(text)
    if suffix == ".docx":
        lines = [line for block in pages[0] for line in block.split("\n")]
        truth = ["\n\n".join(lines[i : i + 30]) for i in range(0, len(lines), 30)]
        return "docx", _docx(pages[0]), _numbered(truth)
    texts = ["\n\n".join(blocks) for blocks in pages]
    if rel in SCANS:
        return "pdf_scan", _scan_pdf(texts, rng), _numbered(texts)
    return "pdf_text", _text_pdf(texts), _numbered(texts)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_corpus(seed: int, output_dir: Path, vendored_dir: Path) -> dict:
    """Write the 80 files, the manifest and the ground truth. Return the manifest.

    ``manifest.json`` and ``ground_truth_pages.json`` go to the parent of
    ``output_dir``.
    """
    rng = random.Random(seed)
    texts = {**DOCS, **SCANS}
    supersedes: dict[str, str] = {}
    for path, (template, versions) in VERSIONED.items():
        old, new = (path.format(tag) for tag in versions)
        supersedes[new] = old
        for tag, values in versions.items():
            texts[path.format(tag)] = template.format_map({**FAKE, **values})

    files: dict[str, bytes] = {}
    formats: dict[str, str] = {}
    truth: dict[str, dict[str, str]] = {}
    for rel in sorted(texts):  # a fixed order keeps the scan angles repeatable
        text = texts[rel].format_map(FAKE)
        formats[rel], files[rel], truth[rel] = _render(rel, text, rng)
    for rel, sheets in SHEETS.items():
        formats[rel], files[rel] = "xlsx", _xlsx(sheets)
        truth[rel] = _xlsx_truth(files[rel])
    for name, expected in VENDORED.items():
        rel, data = f"policies/{name}", (vendored_dir / name).read_bytes()
        if _sha256(data) != expected:
            raise ValueError(f"{name} does not match the SHA-256 in SOURCES.md")
        formats[rel], files[rel] = "pdf_text", data
        pages = pymupdf.open(stream=data, filetype="pdf")
        truth[rel] = {
            str(page.number + 1): page.get_text().strip()
            for page in pages
            if page.get_text().strip()
        }
    for rel, original in DUPLICATES.items():
        formats[rel], files[rel], truth[rel] = (
            formats[original],
            files[original],
            truth[original],
        )
    if len(files) != 80:
        raise ValueError(f"expected 80 files, built {len(files)}")

    for rel, data in files.items():
        target = output_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    on_disk = {
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    if on_disk != files.keys():
        extra = sorted(on_disk - files.keys())
        raise ValueError(
            f"{output_dir} holds files that are not in the corpus: {extra}"
        )

    hashes = {rel: _sha256(files[rel]) for rel in sorted(files)}
    lines = "".join(f"{digest}  {rel}\n" for rel, digest in hashes.items())
    corpus_sha256 = _sha256(lines.encode())
    manifest = {
        "synthetic": True,
        "seed": seed,
        "corpus_sha256": corpus_sha256,
        "file_count": len(files),
        "files": [
            {
                "rel_path": rel,
                "format": formats[rel],
                "group": FOLDER_LABEL[rel.split("/")[0]],
                "allowed_groups": FOLDER_GROUPS[rel.split("/")[0]],
                "content_sha256": digest,
                "supersedes": supersedes.get(rel),
                "is_duplicate": rel in DUPLICATES,
                "duplicate_of": DUPLICATES.get(rel),
                "has_pii": any(v in "\n".join(truth[rel].values()) for v in _PII),
                "scanned": formats[rel] == "pdf_scan",
            }
            for rel, digest in hashes.items()
        ],
    }
    _write_json(output_dir.parent / "manifest.json", manifest)
    _write_json(
        output_dir.parent / "ground_truth_pages.json",
        {
            "corpus_sha256": corpus_sha256,
            "documents": {rel: truth[rel] for rel in hashes},
        },
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Harbor Ridge corpus.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--vendored-dir", type=Path, default=DEFAULT_VENDORED_DIR)
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="build twice into temp folders, compare, and write nothing else",
    )
    args = parser.parse_args(argv)
    if not args.check_determinism:
        manifest = build_corpus(args.seed, args.output_dir.resolve(), args.vendored_dir)
        sys.stdout.write(
            f"Wrote {manifest['file_count']} files to {args.output_dir}."
            f" corpus_sha256={manifest['corpus_sha256']}\n"
        )
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        runs = []
        for name in ("a", "b"):
            build_corpus(args.seed, Path(tmp) / name / "files", args.vendored_dir)
            runs.append(
                [
                    (Path(tmp) / name / written).read_bytes()
                    for written in ("manifest.json", "ground_truth_pages.json")
                ]
            )
    if runs[0] != runs[1]:
        sys.stdout.write("DETERMINISM FAILED: two runs gave different output.\n")
        return 1
    digest = json.loads(runs[0][0])["corpus_sha256"]
    sys.stdout.write(f"DETERMINISM OK: 80 files, corpus_sha256={digest}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
