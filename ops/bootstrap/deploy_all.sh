#!/usr/bin/env bash
# deploy_all.sh
#
# Deploys the OpenHydra bootstrap service to all three nodes in parallel.
#
# Environment variables (set before running):
#   BOOTSTRAP_US_IP   — IPv4 of the US-East Nanode
#   BOOTSTRAP_EU_IP   — IPv4 of the EU-West Nanode
#   BOOTSTRAP_AP_IP   — IPv4 of the AP-South Nanode
#   BOOTSTRAP_US_DOMAIN — hostname for US node (e.g. bootstrap-us.openhydra.example)
#   BOOTSTRAP_EU_DOMAIN — hostname for EU node
#   BOOTSTRAP_AP_DOMAIN — hostname for AP node
#   OPENHYDRA_REPO_URL  — git clone URL for the repo

set -euo pipefail

: "${BOOTSTRAP_US_IP:?set BOOTSTRAP_US_IP}"
: "${BOOTSTRAP_EU_IP:?set BOOTSTRAP_EU_IP}"
: "${BOOTSTRAP_AP_IP:?set BOOTSTRAP_AP_IP}"
: "${BOOTSTRAP_US_DOMAIN:?set BOOTSTRAP_US_DOMAIN}"
: "${BOOTSTRAP_EU_DOMAIN:?set BOOTSTRAP_EU_DOMAIN}"
: "${BOOTSTRAP_AP_DOMAIN:?set BOOTSTRAP_AP_DOMAIN}"
# OPENHYDRA_REPO_URL is optional. When omitted, the files of the last commit are copied to
# /opt/openhydra on each node instead of git-cloned.
#
# Only committed files are ever sent, straight from git and never from the folder on disk: a
# checkout can hold keys, build output and notes that git ignores, and none of them may reach a
# public server. An edit that isn't committed isn't sent either.
REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" \
    || { echo "Run this from a git checkout of OpenHydra." >&2; exit 1; }
COPY_TREE=false
if [ -z "${OPENHYDRA_REPO_URL:-}" ]; then
    COPY_TREE=true
    echo "OPENHYDRA_REPO_URL not set — will copy the last commit ($(git -C "$REPO_ROOT" rev-parse --short HEAD)) to the nodes."
fi

# send_commit <ip> <what> <folder on the node>: unpack one committed folder there ("HEAD" is all of it)
send_commit() {
    git -C "$REPO_ROOT" archive --format=tar "$2" \
        | ssh -o StrictHostKeyChecking=accept-new root@"$1" "mkdir -p '$3' && tar -xf - --no-same-owner -C '$3'"
}

# send_to_all <what> <folder on the nodes>: to every node at once; stops the deploy if one fails
send_to_all() {
    local ip pids=()
    for ip in "$BOOTSTRAP_US_IP" "$BOOTSTRAP_EU_IP" "$BOOTSTRAP_AP_IP"; do
        send_commit "$ip" "$1" "$2" &
        pids+=("$!")
    done
    for ip in "${pids[@]}"; do wait "$ip" || { echo "Copying to a node failed." >&2; exit 1; }; done
}

deploy_node() {
    local ip="$1"
    local domain="$2"
    echo "[${domain}] Starting deploy..."
    # setup_nanode.sh was staged to /tmp/openhydra-bootstrap on the remote so that
    # git clone /opt/openhydra finds an empty directory (clone fails into non-empty dirs).
    ssh -o StrictHostKeyChecking=accept-new root@"$ip" \
        "OPENHYDRA_REPO_URL='${OPENHYDRA_REPO_URL:-RSYNCED}' bash /tmp/openhydra-bootstrap/setup_nanode.sh '${domain}'"
    echo "[${domain}] Deploy complete."
}

# Stage ops scripts to a temp location on each remote node.
# We deliberately do NOT pre-populate /opt/openhydra because setup_nanode.sh
# runs `git clone $REPO_URL /opt/openhydra`, which fails if the directory is
# already non-empty.
send_to_all HEAD:ops/bootstrap /tmp/openhydra-bootstrap

# If no git URL was provided, copy the committed files directly.
# setup_nanode.sh will skip the git clone step when code is already present.
if [ "$COPY_TREE" = "true" ]; then
    echo "Copying the committed files to /opt/openhydra on all nodes..."
    send_to_all HEAD /opt/openhydra
    echo "Files copied."
fi

# Run setup in parallel (each invocation clones the full repo, then the
# production ops files from the repo supersede the staged copies in /tmp).
deploy_node "$BOOTSTRAP_US_IP" "$BOOTSTRAP_US_DOMAIN" &
deploy_node "$BOOTSTRAP_EU_IP" "$BOOTSTRAP_EU_DOMAIN" &
deploy_node "$BOOTSTRAP_AP_IP" "$BOOTSTRAP_AP_DOMAIN" &
wait

echo ""
echo "All nodes deployed. Checking health..."
sleep 3
for DOMAIN in "$BOOTSTRAP_US_DOMAIN" "$BOOTSTRAP_EU_DOMAIN" "$BOOTSTRAP_AP_DOMAIN"; do
    echo -n "  $DOMAIN: "
    curl -sf "https://${DOMAIN}/health" \
        || echo "UNREACHABLE (DNS/TLS may still be propagating)"
done
