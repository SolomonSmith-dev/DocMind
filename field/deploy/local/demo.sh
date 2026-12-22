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
    mkdir -p "$root/field_data" "$keycloak/.rendered"
    # The server realm allows https://<host> only. The local copy allows
    # http://localhost:8080 in its place.
    sed 's#https://__TAILSCALE_FQDN__#http://localhost:8080#g' \
        "$keycloak/harbor-ridge-realm.json" \
        > "$keycloak/.rendered/harbor-ridge-realm.local.json"
    compose up -d --build --wait
    sh "$keycloak/bootstrap-credentials.sh" "$env_file" "$env_file"
    # shortcut: the report file marks a loaded index; delete field_data to load
    # again after the chroma_data volume is removed.
    if [ ! -f "$root/field_data/ingest-report.json" ]; then
        compose --profile ingest run --rm ingest \
            python /app/field/corpus/make_corpus.py --seed 42 \
            --output-dir /out/files --vendored-dir /app/field/corpus/vendored
        compose --profile ingest run --rm ingest \
            field-ingest --corpus-dir /out/files --manifest /out/manifest.json \
            --rules /app/field/access-rules.yaml --report /out/ingest-report.json \
            --chroma-host chromadb --chroma-port 8000 --reset-collection
    fi
    echo "demo: open http://localhost:8080 and sign in as maya.chen, devon.brooks or carlos.vega"
    ;;
down)
    compose down
    ;;
*)
    echo "use: sh field/deploy/local/demo.sh up | down" >&2
    exit 2
    ;;
esac
