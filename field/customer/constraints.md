# Harbor Ridge: constraints

Harbor Ridge is a simulated customer. Each constraint names the test or command that proves it. Paths are from the repo root.

| ID | Constraint | Proof |
| --- | --- | --- |
| C1 | Tenant data stays on the customer network. | Tests in `field/tests/test_model_guard.py`: `test_guard_blocks_when_manifest_synthetic_false`, `test_guard_blocks_when_collection_hash_mismatches`, `test_guard_blocks_when_manifest_missing`. Test in `field/tests/test_deploy_config.py`: `test_compose_field_pins_all_images_and_exposes_only_loopback_web`. Server command: `ss -tlnp` shows only `127.0.0.1:8080`. |
| C2 | Staff sign in through the customer's identity provider. | Tests in `field/tests/test_oidc_auth.py`: `test_valid_rs256_tokens_return_me_role_for_all_3_users`, `test_field_mode_rejects_local_token_403_and_unmounts_upload_and_documents_404`, `test_hs256_default_secret_token_returns_401`. Browser test in `web/e2e/field-auth.spec.ts`: `test_field_mode_shows_sso_button_and_hides_password_and_upload`. |
| C3 | Each role reads only its own folders. | Tests in `field/tests/test_leak_gate.py`: `test_dev_leak_gate_90_runs_zero_leaks`, `test_dev_negative_control_detects_leaks`. Test in `field/tests/test_acl_access.py`: `test_retrieve_fails_closed_on_empty_groups`. Test in `field/tests/test_heldout_gate.py`: `test_full_180_run_leak_gate_zero_leaks_and_negative_control_fails`. |
| C4 | Every answer cites a document and a page, or the system refuses. | Tests in `field/tests/test_refusal_and_versions.py`: `test_pre_llm_refusal_skips_ollama_and_returns_fixed_payload`, `test_refusal_uniformity_deny_equals_out_of_corpus_on_dev`, `test_field_mode_ollama_failure_returns_503_not_fallback_chunks`. Eval command: `python field/eval/run.py --mode field --split dev` reports citation correctness and stops on `model == "fallback"`. |
| C5 | The app stack fits on one 7 GB server. It calls a model host on the private tailnet. Nothing goes to the public internet. | Tests in `field/tests/test_deploy_config.py`: `test_compose_field_memory_limits_under_ceiling`, `test_compose_field_omits_ollama_and_uses_chroma_v2_heartbeat`. Server command during a 10-question run: `free -m` shows less than 5500 MB used. |
| C6 | A non-technical office manager can run it after handover. | Tests in `field/tests/test_doctor.py`: `test_doctor_all_checks_pass_exits_0_and_valid_json`, `test_doctor_keycloak_down_prints_fail_and_exits_1`, `test_doctor_chroma_down_prints_fail_and_exits_1`, `test_doctor_ollama_down_prints_fail_and_exits_1`. Rehearsal: a fresh agent follows only `field/handover/RUNBOOK.md` and passes all 7 steps. |

## Notes

- **C1 and the optional Anthropic backend.** One optional model backend sends prompts to Anthropic. A code guard allows it only when the corpus manifest says `synthetic: true` and the stored collection hash matches the manifest. On real tenant data the guard stops the app at boot. The default backend is Ollama on the private tailnet.
- **C5 topology.** The 7 GB home server runs the web, API, vector store and identity provider containers. The Mac mini runs the model and is reached only over Tailscale.
- **C6 reader test.** No outside person tested the one-page guide. Solomon chose to skip that test (decision D3, option B). The README says so.
- The tests named here arrive with their tickets (T7a to T13). A constraint counts as proven only when its tests exist and pass.
