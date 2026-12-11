#!/bin/sh
# Ledger backup sidecar (Phase 7). Runs in the official postgres:17 image so pg_dump
# matches the server. Daily at BACKUP_AT (UTC, HH:MM), and once at start when no dump is
# younger than a day. Writes ledger-YYYYmmddTHHMMSSZ.dump, verifies it with
# pg_restore --list, then keeps the BACKUP_KEEP newest. A failed dump deletes nothing.
# Connection: PGHOST, PGPORT, PGUSER, PGPASSWORD, PGDATABASE from the environment.
set -eu
DEST=${BACKUP_DIR:-/backups}
KEEP=${BACKUP_KEEP:-14}
AT=${BACKUP_AT:-01:00}

dump() {
  now=$(date -u +%Y%m%dT%H%M%SZ)
  tmp="$DEST/.ledger-$now.tmp"
  final="$DEST/ledger-$now.dump"
  if pg_dump --format=custom --file="$tmp" && pg_restore --list "$tmp" >/dev/null; then
    mv "$tmp" "$final"
    ls -1 "$DEST"/ledger-*.dump | sort | head -n "-$KEEP" | while read -r old; do rm -f -- "$old"; done
    echo "backup ok: $final"
  else
    rm -f -- "$tmp"
    echo "backup FAILED at $now" >&2
    return 1
  fi
}

mkdir -p "$DEST"
if [ "${BACKUP_ONCE:-0}" = "1" ]; then
  dump
  exit $?
fi
if [ -z "$(find "$DEST" -maxdepth 1 -name 'ledger-*.dump' -mmin -1440 2>/dev/null)" ]; then
  dump || true
fi
while true; do
  next=$(date -u -d "today $AT" +%s)
  [ "$next" -le "$(date -u +%s)" ] && next=$(date -u -d "tomorrow $AT" +%s)
  sleep $((next - $(date -u +%s)))
  dump || true
done
