# Seams

A seam is a change to DocMind core code for field mode. Each seam is off when `DOCMIND_FIELD_MODE` is false. The last column names the test that proves DocMind keeps its old behavior then.

| Seam | File | What changed | Why | Ticket | Non-field test |
| --- | --- | --- | --- | --- | --- |
| 1 | `src/docmind/config.py` | Added `field_mode`, the `oidc_*` settings and `chroma_persist_dir`. In field mode, `check_boot_secrets()` needs the issuer, JWKS URL and audience, then skips the local secret checks. This check runs before the `allow_insecure_defaults` return. | Field mode has no local passwords. The insecure-defaults flag must never turn off the OIDC check. | T7a | `tests/test_hardening.py::test_boot_refuses_default_jwt_secret`, `::test_boot_refuses_default_passwords`, `::test_explicit_opt_in_allows_defaults` |
| 2 | `src/docmind/app.py` | In field mode, `app.state.users = {}` and `upload.router` is not mounted. `POST /api/upload` and `GET /api/documents` give 404. | Keycloak owns identity. Files enter only through `field-ingest`. | T7a | `tests/test_hardening.py::test_list_documents_is_owner_scoped`, `field/tests/test_oidc_auth.py::test_non_field_mode_keeps_local_login_and_upload` |
| 3 | `src/docmind/core/auth.py` | Added `Principal` and the sync dependency `get_current_principal`. In field mode it calls `field.oidc.verify_oidc_token`. `get_current_user_id` now returns `principal.sub`. | One identity type for both modes. Routes that use `get_current_user_id` stay unchanged. | T7a | `tests/test_auth.py::TestProtectedEndpoints`, `tests/test_auth.py::TestUserScopedDocumentIsolation` |
| 4 | `src/docmind/api/auth.py` | `POST /api/auth/token` gives 403 in field mode. Added `GET /api/me` and the unauthenticated `GET /api/auth/config`. | Field mode signs in only through SSO. The web app reads its login settings at run time. | T7a | `tests/test_auth.py::TestTokenEndpoint`, `field/tests/test_oidc_auth.py::test_non_field_mode_keeps_local_login_and_upload` |
