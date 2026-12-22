#!/bin/sh
# Writes .rendered/harbor-ridge-realm.json: the realm file with the server's
# Tailscale name in place of every __TAILSCALE_FQDN__.
# Use: sh field/deploy/keycloak/render-realm.sh [env-file]
#      (default: .env.field at the repo root)
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
env_file=${1:-"$here/../../../.env.field"}
# "." looks in PATH for a name with no slash.
case "$env_file" in */*) ;; *) env_file="./$env_file" ;; esac

if [ ! -r "$env_file" ]; then
    echo "render-realm: cannot read $env_file" >&2
    exit 1
fi
. "$env_file"

fqdn=${TAILSCALE_FQDN:-}
# The name goes into a sed pattern, so only host name characters may pass.
case "$fqdn" in
    '' | *[!A-Za-z0-9.-]*)
        echo "render-realm: TAILSCALE_FQDN must be a bare host name (letters, digits, dots, hyphens). No https:// and no slash." >&2
        exit 1
        ;;
esac

mkdir -p "$here/.rendered"
sed "s/__TAILSCALE_FQDN__/$fqdn/g" "$here/harbor-ridge-realm.json" \
    > "$here/.rendered/harbor-ridge-realm.json"
echo "render-realm: wrote $here/.rendered/harbor-ridge-realm.json"
