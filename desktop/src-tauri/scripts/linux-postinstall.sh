#!/bin/sh
# OpenHydra .deb/.rpm post-install (Layer 3): expose the bundled `openhydra-agent` sidecar as an
# `openhydra` command on PATH, so the Connectors terminal snippets and `openhydra launch` work out of
# the box for package installs — no in-app "Install CLI" step needed. See docs/CLI_ON_PATH_PLAN_v1.md.
#
# Idempotent; never fails the install (a missing sidecar just skips the link).
set -e

# Prefer PATH resolution (Tauri installs the sidecar into /usr/bin, so it's usually already there as
# `openhydra-agent`); fall back to the other locations Tauri may use.
AGENT="$(command -v openhydra-agent 2>/dev/null || true)"
if [ -z "$AGENT" ]; then
  for p in /usr/bin/openhydra-agent /usr/lib/openhydra/openhydra-agent /usr/lib/OpenHydra/openhydra-agent; do
    if [ -x "$p" ]; then AGENT="$p"; break; fi
  done
fi

if [ -n "$AGENT" ]; then
  # Only create/refresh a symlink — never clobber a user's own regular /usr/bin/openhydra binary.
  if [ ! -e /usr/bin/openhydra ] || [ -L /usr/bin/openhydra ]; then
    ln -sf "$AGENT" /usr/bin/openhydra
  fi
fi

# The `.openhydra` card type (/usr/share/mime/packages/openhydra.xml) and the launcher's file and
# link types (Linux run 10 Dec, B7). Distribution triggers usually refresh these databases; this is a
# best-effort refresh for those that don't. Never fails the install.
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database /usr/share/mime >/dev/null 2>&1 || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
fi

exit 0
