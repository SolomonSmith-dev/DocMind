#!/bin/sh
# Sets the 3 user passwords and the docmind-cli client secret in Keycloak.
# Safe to run again. Run it after "up", when keycloak is healthy.
# Use: sh field/deploy/keycloak/bootstrap-credentials.sh [field-env-file] [doctor-env-file]
#      (defaults: .env.field and .env.doctor at the repo root)
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$here/../../.." && pwd)
env_field=${1:-"$root/.env.field"}
env_doctor=${2:-"$root/.env.doctor"}
# "." looks in PATH for a name with no slash.
case "$env_field" in */*) ;; *) env_field="./$env_field" ;; esac
case "$env_doctor" in */*) ;; *) env_doctor="./$env_doctor" ;; esac

for file in "$env_field" "$env_doctor"; do
    if [ ! -r "$file" ]; then
        echo "bootstrap-credentials: cannot read $file" >&2
        exit 1
    fi
done

set -a
. "$env_field"
. "$env_doctor"
set +a

: "${HARBOR_RIDGE_MAYA_PASSWORD:?is empty or missing in the field env file}"
: "${HARBOR_RIDGE_DEVON_PASSWORD:?is empty or missing in the field env file}"
: "${HARBOR_RIDGE_CARLOS_PASSWORD:?is empty or missing in the field env file}"
: "${DOCMIND_DOCTOR_CLIENT_SECRET:?is empty or missing in the doctor env file}"
: "${DOCMIND_DOCTOR_PROBE_PASSWORD:?is empty or missing in the doctor env file}"

# field-doctor signs in as devon.brooks with the password in the doctor file.
if [ "$HARBOR_RIDGE_DEVON_PASSWORD" != "$DOCMIND_DOCTOR_PROBE_PASSWORD" ]; then
    echo "bootstrap-credentials: STOP. HARBOR_RIDGE_DEVON_PASSWORD in $env_field and DOCMIND_DOCTOR_PROBE_PASSWORD in $env_doctor differ. Make them the same, then run this again. Nothing was changed." >&2
    exit 1
fi

# This runs inside the keycloak container. The admin name and password are
# already in that container's environment (from the field env file at "up").
# shortcut: kcadm gets each user password and the client secret as an argument
# inside the container for a moment; send JSON on stdin ("-f -") if other
# people have a shell on this server.
inner='set -eu
kc=/opt/keycloak/bin/kcadm.sh
cfg=/tmp/kcadm-bootstrap.config
trap "rm -f $cfg" EXIT
KC_CLI_PASSWORD="$KC_BOOTSTRAP_ADMIN_PASSWORD" "$kc" config credentials --config "$cfg" --server http://127.0.0.1:8080/auth --realm master --user "$KC_BOOTSTRAP_ADMIN_USERNAME"
"$kc" set-password --config "$cfg" -r harbor-ridge --username maya.chen --new-password "$HARBOR_RIDGE_MAYA_PASSWORD"
"$kc" set-password --config "$cfg" -r harbor-ridge --username devon.brooks --new-password "$HARBOR_RIDGE_DEVON_PASSWORD"
"$kc" set-password --config "$cfg" -r harbor-ridge --username carlos.vega --new-password "$HARBOR_RIDGE_CARLOS_PASSWORD"
cid=$("$kc" get clients --config "$cfg" -r harbor-ridge -q clientId=docmind-cli --fields id --format csv --noquotes)
if [ -z "$cid" ]; then
    echo "bootstrap-credentials: client docmind-cli is not in realm harbor-ridge" >&2
    exit 1
fi
"$kc" update "clients/$cid" --config "$cfg" -r harbor-ridge -s "secret=$DOCMIND_DOCTOR_CLIENT_SECRET"'

# DOCKER_COMPOSE: the local demo sets it to "docker-compose" on a Mac that has
# no "docker compose" plugin. No other value may run.
case "${DOCKER_COMPOSE:-docker compose}" in
    "docker compose" | docker-compose) ;;
    *)
        echo "bootstrap-credentials: STOP. DOCKER_COMPOSE must be 'docker compose' or 'docker-compose'. Nothing was changed." >&2
        exit 1
        ;;
esac

# The 4 values go by name (-e NAME), so no secret is on this command line.
${DOCKER_COMPOSE:-docker compose} -f "$root/docker-compose.field.yml" --env-file "$env_field" exec -T \
    -e HARBOR_RIDGE_MAYA_PASSWORD \
    -e HARBOR_RIDGE_DEVON_PASSWORD \
    -e HARBOR_RIDGE_CARLOS_PASSWORD \
    -e DOCMIND_DOCTOR_CLIENT_SECRET \
    keycloak sh -c "$inner"

echo "bootstrap-credentials: set 3 user passwords and the docmind-cli client secret"
