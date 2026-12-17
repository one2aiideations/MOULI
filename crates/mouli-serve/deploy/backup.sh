#!/bin/sh
# Back up what mouli-serve keeps: the key file, the agent state (sessions, approvals, audit log)
# and the agent's files. Models are not included (they can be downloaded again).
#
#   deploy/backup.sh OUT.tgz PATH...          e.g. OUT.tgz /var/lib/mouli-serve /etc/mouli-serve
#
# The server must be stopped first: the audit log is appended to as it runs, and a copy taken in
# the middle of a write ends in a cut-off line that the server rightly refuses to start on.
# ADDR (default 127.0.0.1:8080) is where the server would be listening; FORCE=1 skips the check
# (use it for a snapshot you took of the disk).
#
# Restore: stop the server, `tar -xzpf OUT.tgz -C /` (paths are stored without the leading /),
# start it. It checks the audit chain on the way up and says so if anything was damaged.
set -eu
[ "$#" -ge 2 ] || { echo "usage: $0 OUT.tgz PATH..." >&2; exit 2; }
OUT="$1"; shift
BIN="${BIN:-mouli-serve}"
ADDR="${ADDR:-127.0.0.1:8080}"
if [ "${FORCE:-}" != 1 ] && "$BIN" healthcheck "$ADDR" >/dev/null 2>&1; then
  echo "backup: a server answers at $ADDR; stop it first (or FORCE=1 for a disk snapshot)" >&2
  exit 1
fi
for p in "$@"; do [ -e "$p" ] || { echo "backup: $p does not exist" >&2; exit 1; }; done
[ ! -e "$OUT" ] || { echo "backup: $OUT already exists" >&2; exit 1; }
umask 077
tar -czpf "$OUT" "$@"
tar -tzf "$OUT" > /dev/null
echo "wrote $OUT ($(wc -c < "$OUT") bytes); it holds key hashes and the audit log, keep it private"
