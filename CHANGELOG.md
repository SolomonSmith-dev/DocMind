# Changelog

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No version has been tagged yet. The first tag, 1.0.0, waits for the maintainer.

## [Unreleased]

### Added

- `SECURITY.md`: how to report a problem, what is in scope, what defends the app, which advisories are open.
- CI job `web`: `npm ci`, then `tsc` and `vite build`. A broken front end now fails CI. Before this, CI had no web job.
- CI step `python evals/page_citation.py --check-only`: a bad gold page in the page-citation eval fails CI. No model loads.
- Workflow `Field stack` (`.github/workflows/field-stack.yml`): builds the three field images, starts web, api, chromadb and keycloak to healthy on a clean runner, loads the synthetic corpus through the ingest image with OCR, and checks that the api runs as user 1000. It runs when a deploy file changes, and by hand.
- `tests/test_repo_hygiene.py`: one Python version in `pyproject.toml`, ruff, CI and both Python Dockerfiles; every field image and Dockerfile base image pinned; every `pip-audit` ignore has a reason.

### Changed

- Python 3.12 everywhere (it was 3.11 in `pyproject.toml`, CI and the Dockerfiles). `requires-python` is now `>=3.12`.
- The api image runs as user `docmind` (uid 1000), not root. In `docker-compose.yml` the uploads folder is now the named volume `uploads_data`, not the host folder `./data/uploads`. The api cannot write to a host folder that root owns. Files in `./data/uploads` stay on disk and are not read by the new volume. Documents were never listed after a restart, because the store is in memory.
- `pip-audit` ignores cut from 37 to 8. The other 29 matched no installed package on 2026-12-23. Each remaining ignore has a reason next to it.

### Not done

- mypy in CI (ticket 49). 24 type errors sit in `src/docmind/core/`, `src/docmind/api/ask.py` and `field/acl.py`. The held-out gate freezes those files, so the errors cannot be fixed without a failing gate. This needs a decision from the maintainer.
