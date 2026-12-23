#!/bin/sh
# Local demo of the field stack on one Mac, at http://localhost:8080.
# Demo passwords only (demo.env, in git). Never use this on a server.
# Needs a running Docker and Ollama with qwen3:14b on this Mac.
# Use: sh field/deploy/local/demo.sh up | down
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$here/../../.." && pwd)
env_file="$here/demo.env"
keycloak="$root/field/deploy/keycloak"
# The demo has its own data folder, so it and a server stack in the same
# folder never read each other's corpus, manifest or ingest report.
data="$root/field_data/local-demo"

# Homebrew installs Compose as "docker-compose". The form "docker compose"
# needs a line in ~/.docker/config.json. Use the form that this machine has.
if docker compose version > /dev/null 2>&1; then
    DOCKER_COMPOSE="docker compose"
else
    DOCKER_COMPOSE="docker-compose"
fi
# Its own Compose project: the demo users and the demo admin go into volumes
# that a server stack in the same folder never mounts.
COMPOSE_PROJECT_NAME=docmind-field-local
export DOCKER_COMPOSE COMPOSE_PROJECT_NAME  # bootstrap-credentials.sh reads both

compose() {
    $DOCKER_COMPOSE -f "$root/docker-compose.field.yml" \
        -f "$root/docker-compose.field.local.yml" --env-file "$env_file" "$@"
}

case "${1:-}" in
up)
    # A folder with a server secret file is a server. "tailscale serve" there
    # would put the public demo passwords on the tailnet.
    for server_file in "$root/.env.field" "$root/.env.doctor"; do
        if [ -e "$server_file" ]; then
            echo "demo: STOP. $server_file exists, so this folder is a server deploy. The demo passwords are public. Nothing was started." >&2
            exit 1
        fi
    done
    mkdir -p "$data" "$keycloak/.rendered"
    # The server realm allows https://<host> only. The local copy allows
    # http://localhost:8080 in its place.
    sed 's#https://__TAILSCALE_FQDN__#http://localhost:8080#g' \
        "$keycloak/harbor-ridge-realm.json" \
        > "$keycloak/.rendered/harbor-ridge-realm.local.json"
    compose up -d --build --wait
    sh "$keycloak/bootstrap-credentials.sh" "$env_file" "$env_file"
    # The marker is written only after a full ingest, so a failed ingest runs
    # again. shortcut: the marker does not see a removed chroma_data volume;
    # delete field_data/local-demo to load the index again.
    if [ ! -f "$data/.ingest-ok" ]; then
        compose --profile ingest run --rm ingest \
            python /app/field/corpus/make_corpus.py --seed 42 \
            --output-dir /out/files --vendored-dir /app/field/corpus/vendored
        compose --profile ingest run --rm ingest \
            field-ingest --corpus-dir /out/files --manifest /out/manifest.json \
            --rules /app/field/access-rules.yaml --report /out/ingest-report.json \
            --chroma-host chromadb --chroma-port 8000 --reset-collection
        : > "$data/.ingest-ok"
    fi
    echo "demo: open http://localhost:8080 and sign in as maya.chen, devon.brooks or carlos.vega"
    ;;
down)
    # The profile is named so that an ingest container left by a killed "up"
    # goes too. No -v: the index and the users stay.
    compose --profile ingest down
    ;;
*)
    echo "use: sh field/deploy/local/demo.sh up | down" >&2
    exit 2
    ;;
esac
