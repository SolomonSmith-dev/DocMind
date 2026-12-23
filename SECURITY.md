# Security

## Report a problem

Use GitHub's private report: open the **Security** tab of this repository and choose **Report a vulnerability**. Do not put details in a public issue.

If that button is missing, open a public issue titled "security contact request" with no details, and the maintainer will answer with a private way to send them.

This is a one-person project. Expect a first answer within a week, not within a day.

## What is in scope

- The API in `src/docmind/` and the field code in `field/`.
- The upload path: magic-byte and MIME checks, size cap, filename cleaning (`src/docmind/core/security.py`).
- Sign-in and token checks (`src/docmind/core/auth.py`, `field/oidc.py`).
- Folder access rules in the field deploy (`field/access-rules.yaml`, `field/acl.py`). A user who reads a chunk or a citation from a folder that their group may not read is a vulnerability.
- The Docker and compose files, as long as the problem is in this repository's files and not in the base image.

Not in scope: a weakness that needs the maintainer's own `.env` or `.env.field` file, the demo passwords in `field/deploy/local/demo.env` (they are public by design and the demo script refuses to run on a server folder), and the content of the made-up corpus.

## What defends the app

- **Uploads:** magic-byte detection, MIME allowlist, DOCX checked as a ZIP, XLSX ZIP-bomb caps, 25 MB cap, UUID storage paths.
- **Prompt injection:** each retrieved chunk is untrusted. It is wrapped in `<DOCUMENT_CHUNK>` delimiters, six instruction patterns are rewritten, and the system prompt refuses instructions found in a chunk. This lowers the risk. It does not remove it (`README.md`, security notes; `field/handover/known-limits.md`).
- **Access:** every `/api/*` route needs a token, except the sign-in routes (`POST /api/auth/token`, `GET /api/auth/config`) and `/health`. The field deploy checks the token against Keycloak and filters the search by the caller's groups before the model sees any chunk.
- **Secrets:** the app refuses to start with a default JWT secret. CI runs `gitleaks` on every pull request and every push to `main`.
- **Containers:** the api and ingest images run as user 1000, not root.

## Known open advisories

`pip-audit` runs in CI with 8 ignored advisories (4 on chromadb 1.5.9, 4 on orjson 3.13.0). None has a fixed release. Each ignore has its reason in `.github/workflows/ci.yml`, and a test fails an ignore with no reason.

The Chroma advisories are about the Chroma **server**. `docker-compose.field.yml` publishes no Chroma port. `docker-compose.yml` publishes port 8001 for local use: do not open that port to a network.

The code limits that are known and not fixed are in `field/handover/known-limits.md`.
