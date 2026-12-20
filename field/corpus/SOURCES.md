# Corpus sources

The Harbor Ridge corpus has 80 files. `make_corpus.py` writes 77 of them from made-up text. Harbor Ridge is a simulated customer. Its people, tenants, companies, email addresses and ID numbers are not real.

The other 3 files are public U.S. government PDFs. They sit in `vendored/` and are copied, unchanged, into `policies/` of the corpus. `make_corpus.py` never uses the network. It checks each file against the SHA-256 below and stops if one does not match.

All 3 URLs were read on 2026-12-19 and returned HTTP 200.

| File | Document | Source | Pages | Bytes | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `epa_lead_disclosure_lessor_form.pdf` | U.S. EPA, "Sample Lessor Disclosure Form" (Disclosure of Information on Lead-Based Paint and/or Lead-Based Paint Hazards, EPA Form No. 9600-041) | https://www.epa.gov/sites/default/files/documents/lesr_eng.pdf | 2 | 923705 | `abf50bc2bd2dac206f3354e1d5980eb9b769d06cf466e64fb1f17a053d8a3022` |
| `epa_protect_your_family_from_lead.pdf` | U.S. EPA, CPSC and HUD, "Protect Your Family From Lead in Your Home", March 2021 | https://www.epa.gov/sites/default/files/2020-04/documents/lead-in-your-home-portrait-color-2020-508.pdf | 20 | 1292178 | `ab606a293bbbb2c4a4abe95f3471bf9d325c2c7a7fd5f336aef120ffe4c6567c` |
| `epa_mold_moisture_guide.pdf` | U.S. EPA, "A Brief Guide to Mold, Moisture, and Your Home", EPA 402-K-02-003, September 2010 | https://www.epa.gov/sites/default/files/2016-10/documents/moldguide12.pdf | 20 | 1451929 | `738e541ab270d2eb15d9430f5bce3d21fe5f8225e62699ad46156759fe3f46a6` |

These are works of the U.S. government and are in the public domain in the United States. This folder does not claim a copyright in them. The mold guide credits some photos to other people. The files are used whole and unchanged, as reading material for an eval. Nothing here says that the EPA, the CPSC or HUD approves of this project.
