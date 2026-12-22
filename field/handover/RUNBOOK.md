# Runbook: DocMind Field on the home server

This runbook has 7 operator steps: start, stop, backup, restore, add a user, re-ingest and rotate the Keycloak signing key. Each step has the command and the line that shows it worked.

## Rules for every step

- Run each command on the server, from the repo root, in the same terminal window.
- Each `docker compose` command has `--env-file .env.field`. Keep it. Without it the host name and the model address are empty and compose stops.
- Never add `-v` to `docker compose down`. That deletes the document index and the Keycloak users.
- If `docker` needs `sudo` on your server, put `sudo` before each `docker` command and before each `sh field/deploy/...` command. The health check has its own `sudo` form (below).
- If a result is not the one under "Expect", stop. Run the health check (below) and read the table at the end.
- Never paste a password into a chat, an email or a ticket.

## What you need before step 1

1. The code, checked out at the commit that the build lead named.
2. Docker with Compose version 2 or later. Check with `docker compose version`.
3. The file `.env.field` in the repo root. It holds these 7 keys: `TAILSCALE_FQDN`, `MAC_MINI_TAILSCALE_IP`, `KC_BOOTSTRAP_ADMIN_USERNAME`, `KC_BOOTSTRAP_ADMIN_PASSWORD`, `HARBOR_RIDGE_MAYA_PASSWORD`, `HARBOR_RIDGE_DEVON_PASSWORD`, `HARBOR_RIDGE_CARLOS_PASSWORD`.
4. The file `.env.doctor` in the repo root. It holds 2 keys: `DOCMIND_DOCTOR_CLIENT_SECRET` and `DOCMIND_DOCTOR_PROBE_PASSWORD`. The probe password must equal `HARBOR_RIDGE_DEVON_PASSWORD`.
5. The model host (the Mac mini) must be on the tailnet, and Ollama there must have the model `qwen3:14b`. The runbook does not install it. No other model was tested. The health check shows the line `model_host` and says if the model is missing.

6. The folder `field_data` in the repo root. Make it with `mkdir -p field_data`. The `api` and `ingest` containers run as user 1000, not as root, and `ingest` writes to this folder. Check your user number with `id -u`. If it does not print `1000`, run `sudo chown 1000:1000 field_data`.

The values for the keys are in `field/SOLOMON.md`, section 6, in the table before "Before you start". Git ignores both files. Do not commit them.

## The health check

The steps use this command. It starts one short container on the stack network, runs 6 checks and removes the container. The two secrets are in that container only.

```
( set -a && . ./.env.doctor && set +a && docker compose -f docker-compose.field.yml --env-file .env.field run --rm --no-deps -e DOCMIND_DOCTOR_CLIENT_SECRET -e DOCMIND_DOCTOR_PROBE_PASSWORD api field-doctor )
```

Expect: 6 lines that start with `PASS`, then the line `field-doctor: all checks passed`.

If `docker` needs `sudo`, use this form. Plain `sudo` before `docker` drops the two secrets, and the line `acl_smoke_deny` then fails with `not set`.

```
sudo sh -c 'set -a && . ./.env.doctor && set +a && docker compose -f docker-compose.field.yml --env-file .env.field run --rm --no-deps -e DOCMIND_DOCTOR_CLIENT_SECRET -e DOCMIND_DOCTOR_PROBE_PASSWORD api field-doctor'
```

To see the exit code, run this right after it:

```
echo $?
```

Expect: `0`. A `FAIL` line gives `1`.

Add `--json` after `field-doctor` for machine-readable output.

## Step 1: Start

1. Check that both secret files are there.

```
ls -l .env.field .env.doctor
```

Expect: both file names are listed.

2. Make the Keycloak realm file.

```
sh field/deploy/keycloak/render-realm.sh
```

Expect: a line that starts with `render-realm: wrote`.

3. Build and start the 4 containers. The first build downloads PyTorch and takes a long time.

```
docker compose -f docker-compose.field.yml --env-file .env.field up -d --build
```

Expect: the build ends and 4 containers start.

4. Wait for the containers to be healthy. Run this again until all 4 show `healthy`. It takes up to 5 minutes.

```
docker compose -f docker-compose.field.yml --env-file .env.field ps
```

Expect: `web`, `api`, `chromadb` and `keycloak` all show `healthy`.

5. Set the user passwords and the doctor client secret in Keycloak. It is safe to run again.

```
sh field/deploy/keycloak/bootstrap-credentials.sh
```

Expect: the last line is `bootstrap-credentials: set 3 user passwords and the docmind-cli client secret`. If it prints `STOP`, make `HARBOR_RIDGE_DEVON_PASSWORD` and `DOCMIND_DOCTOR_PROBE_PASSWORD` the same, then run it again.

6. First start on a new server only. Put HTTPS in front of the web port.

```
sudo tailscale serve --bg --https=443 http://127.0.0.1:8080
```

Expect: it prints `https://<TAILSCALE_FQDN>/` and says the address is open inside your tailnet only. The setting stays after a reboot.

7. First start on a new server only. Do Step 6 (Re-ingest) now. The index is empty until you do.

8. Run the health check.

Expect: `field-doctor: all checks passed` and exit code `0`.

## Step 2: Stop

1. Stop and remove the containers. The data stays in the volumes.

```
docker compose -f docker-compose.field.yml --env-file .env.field down
```

Expect: 4 containers are removed. No volume is removed.

2. To start again, do items 3, 4 and 8 of Step 1. Items 2, 5, 6 and 7 of Step 1 are not needed again.

## Step 3: Backup

The backup stops the api, the index and Keycloak for a short time. Do it when nobody is asking questions. The backup files go to `docmind-backups` in your home folder, outside the repo.

1. Find the two volume names. Each command must print exactly one name.

```
CHROMA_VOL=$(docker volume ls -q --filter label=com.docker.compose.volume=chroma_data) && echo "$CHROMA_VOL"
```

```
KC_VOL=$(docker volume ls -q --filter label=com.docker.compose.volume=keycloak_data) && echo "$KC_VOL"
```

Expect: one name that ends in `_chroma_data`, and one that ends in `_keycloak_data`. If a command prints 2 names or none, stop.

2. Stop the 3 services.

```
docker compose -f docker-compose.field.yml --env-file .env.field stop api chromadb keycloak
```

Expect: 3 containers stop.

3. Make the backup folder and the time stamp.

```
mkdir -p "$HOME/docmind-backups" && STAMP=$(date +%Y%m%d-%H%M%S) && echo "$STAMP"
```

Expect: a stamp such as `20261221-093000`.

4. Archive the index.

```
docker run --rm -v "$CHROMA_VOL":/volume:ro -v "$HOME/docmind-backups":/backup alpine:3.20 tar czf "/backup/chroma_data-$STAMP.tar.gz" -C /volume .
```

Expect: no output.

5. Archive the Keycloak data.

```
docker run --rm -v "$KC_VOL":/volume:ro -v "$HOME/docmind-backups":/backup alpine:3.20 tar czf "/backup/keycloak_data-$STAMP.tar.gz" -C /volume .
```

Expect: no output.

6. Check the files.

```
ls -l "$HOME/docmind-backups"
```

Expect: `chroma_data-<stamp>.tar.gz` and `keycloak_data-<stamp>.tar.gz`, both larger than 0 bytes.

7. Start the services again.

```
docker compose -f docker-compose.field.yml --env-file .env.field up -d
```

Expect: the 3 containers start. Run the `ps` command of Step 1 until all 4 show `healthy`.

8. Run the health check.

Expect: `field-doctor: all checks passed`.

The backup holds Keycloak users and password hashes. Keep the folder private. Copy it to another machine you trust.

## Step 4: Restore

A restore replaces the current index and the current Keycloak data with the backup. Do it only when you mean to.

1. Pick the backup. List the files and choose one stamp.

```
ls "$HOME/docmind-backups"
```

Expect: pairs of `chroma_data-<stamp>.tar.gz` and `keycloak_data-<stamp>.tar.gz`.

2. Set the stamp. Replace `YYYYMMDD-HHMMSS` with your stamp.

```
STAMP=YYYYMMDD-HHMMSS
```

Expect: no output.

3. Find the two volume names.

```
CHROMA_VOL=$(docker volume ls -q --filter label=com.docker.compose.volume=chroma_data) && echo "$CHROMA_VOL"
```

```
KC_VOL=$(docker volume ls -q --filter label=com.docker.compose.volume=keycloak_data) && echo "$KC_VOL"
```

Expect: one name for each, as in Step 3.

4. Stop the stack. Do not add `-v`.

```
docker compose -f docker-compose.field.yml --env-file .env.field down
```

Expect: 4 containers are removed.

5. Delete the two old volumes. This is the point of no return for the current data.

```
docker volume rm "$CHROMA_VOL" "$KC_VOL"
```

Expect: the two names are printed.

6. Make the containers and two new empty volumes. This does not start anything.

```
docker compose -f docker-compose.field.yml --env-file .env.field create chromadb keycloak
```

Expect: `chromadb` and `keycloak` are created.

7. Put the index back.

```
docker run --rm -v "$CHROMA_VOL":/volume -v "$HOME/docmind-backups":/backup:ro alpine:3.20 tar xzf "/backup/chroma_data-$STAMP.tar.gz" -C /volume
```

Expect: no output.

8. Put the Keycloak data back.

```
docker run --rm -v "$KC_VOL":/volume -v "$HOME/docmind-backups":/backup:ro alpine:3.20 tar xzf "/backup/keycloak_data-$STAMP.tar.gz" -C /volume
```

Expect: no output.

9. Start the stack.

```
docker compose -f docker-compose.field.yml --env-file .env.field up -d
```

Expect: 4 containers start. Run the `ps` command of Step 1 until all 4 show `healthy`.

10. Run the health check.

Expect: `field-doctor: all checks passed`. The `chromadb` line shows the chunk count of the backup. Do not run `bootstrap-credentials.sh`: the passwords are in the restored Keycloak data.

## Step 5: Add a user in Keycloak

Every user must be in exactly one of the groups `managers`, `leasing` or `maintenance`. A person in no group is rejected at sign-in. The group sets what the person may read. The table is in `field/customer/roles.md`.

1. Read the host name and the admin name from `.env.field`. The keys are `TAILSCALE_FQDN` and `KC_BOOTSTRAP_ADMIN_USERNAME`. The admin password is the key `KC_BOOTSTRAP_ADMIN_PASSWORD`.
2. In a browser on the tailnet, open `https://<TAILSCALE_FQDN>/auth/admin/`.
3. Sign in with the admin name and password.
4. At the top left, choose the realm `harbor-ridge`.
5. Click `Users`, then `Add user`.
6. Type the user name. Click `Create`.
7. Open the `Credentials` tab. Click `Set password`.
8. Type a password that the person can enter on a phone. Turn `Temporary` off. Click `Save`.
9. Open the `Groups` tab. Click `Join Group`. Choose one group. Click `Join`.
10. Open a private browser window at `https://<TAILSCALE_FQDN>/`. Sign in as the new user and ask one question.

Expect: the sign-in works, the app shows the role of the group, and the question gets an answer or the refusal text.

The menu labels of the admin console can differ a little between Keycloak versions.

## Step 6: Re-ingest

This rebuilds the made-up Harbor Ridge files inside the `ingest` container, then replaces the whole document index. The server needs no Python. The OCR of the 10 scans takes some minutes.

1. Build the files. The first run builds the ingest image.

```
docker compose -f docker-compose.field.yml --env-file .env.field --profile ingest run --rm ingest python /app/field/corpus/make_corpus.py --seed 42 --output-dir /out/files --vendored-dir /app/field/corpus/vendored
```

Expect: `Wrote 80 files to /out/files.` and a `corpus_sha256=` value.

2. Load the files into the index.

```
docker compose -f docker-compose.field.yml --env-file .env.field --profile ingest run --rm ingest field-ingest --corpus-dir /out/files --manifest /out/manifest.json --rules /app/field/access-rules.yaml --report /out/ingest-report.json --chroma-host chromadb --chroma-port 8000 --reset-collection
```

Expect: `found=80 ocr_applied=10 deduped_skipped=4 superseded_flagged=6 failed=0 skipped_unsupported=0`.

3. Run the health check.

Expect: `field-doctor: all checks passed`. The `ingest_age` line shows `0.0 days ago`.

The files are written to `field_data` in the repo root. The api reads the manifest and the report from there.

## Step 7: Rotate the Keycloak signing key

Keycloak signs each sign-in token with a key. This step adds a new key and keeps the old one for tokens that are already out. The api needs no restart: it fetches the new key list when it sees an unknown key.

1. Run the health check. Note the number of signing keys in the `keycloak_oidc` line.
2. Open `https://<TAILSCALE_FQDN>/auth/admin/` in a browser on the tailnet and sign in as in Step 5.
3. Choose the realm `harbor-ridge`. Click `Realm settings`, then the `Keys` tab, then `Providers`.
4. Click `Add provider`. Choose `rsa-generated`.
5. Give it the name `rsa-rotated` and a priority higher than the old key (the old key shows its priority in the list). Click `Save`.
6. Open the old `rsa-generated` provider. Turn `Active` off. The old key is then passive: it signs nothing, but it still checks old tokens. Click `Save`.
7. Run the health check.

Expect: all checks pass, and the signing key count in the `keycloak_oidc` line is one more than in item 1.

8. Open a private browser window at `https://<TAILSCALE_FQDN>/`, sign in and ask one question.

Expect: an answer or the refusal text. If you get a sign-in error at once, wait 10 seconds and try again. The api allows one key refresh each 10 seconds.

Do not delete the old key on the same day. Tokens signed with it stay valid until they expire.

## If the health check shows FAIL

| Line | What it means | Do this first |
| --- | --- | --- |
| `keycloak_oidc` | Keycloak does not answer, or its key list is empty. | Run the `ps` command of Step 1. Then `docker compose -f docker-compose.field.yml --env-file .env.field logs --tail 50 keycloak`. |
| `chromadb` | The index store does not answer, or it holds 0 chunks. | Run the `ps` command. For 0 chunks, do Step 6. |
| `model_host` | The Mac mini does not answer, or it lacks `qwen3:14b`. | Check that the Mac mini is on and on the tailnet, and that Ollama runs there with `qwen3:14b`. |
| `ingest_age` | The last ingest is older than 30 days, or the report file is missing. | Do Step 6. |
| `acl_smoke_deny` | The probe user (a leasing agent) did not get the plain refusal for a managers-only question. | Stop. Tell the build lead at once. Do not let staff use the app until this is understood. If the detail says a variable is not set, the secret file is missing a key. |
| `disk_free` | The disk has less than 2 GB free. | Free disk space. Old files in `docmind-backups` are a good place to start. |

Several lines can fail from one cause. If Keycloak is down, `acl_smoke_deny` fails too, because the probe cannot sign in. Fix the first line first.
