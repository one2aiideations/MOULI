#!/bin/sh
# A governed agent in two minutes: two people, one risky action, a second person's approval, and a
# tamper-evident audit log. It starts its own server in a temporary folder and stops it at the end.
#
#   MODEL=/path/to/any.gguf ./examples/governed.sh
#
# BIN is the mouli-serve program (default: mouli-serve on PATH). Nothing is sent anywhere else.
set -eu
: "${MODEL:?set MODEL to a .gguf file (it is only listed; this demo never asks it anything)}"
: "${BIN:=mouli-serve}" "${PORT:=8197}"
work=$(mktemp -d)
pid=""
stop() { [ -z "$pid" ] || kill "$pid" 2>/dev/null || true; rm -rf "$work"; }
trap stop EXIT
mkdir -p "$work/models" "$work/files"
ln -s "$(readlink -f "$MODEL")" "$work/models/model.gguf"
base="http://127.0.0.1:$PORT"

start() {
  "$BIN" serve --models "$work/models" --keys "$work/keys" --bind "127.0.0.1:$PORT" \
    --agent --files "$work/files" --state "$work/state" > "$work/server.log" 2>&1 &
  pid=$!
  n=0
  until curl -s "$base/health" > /dev/null 2>&1; do
    n=$((n + 1))
    if [ "$n" -gt 60 ] || ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    sleep 1
  done
}

# Keys are shown once; the first line of the output is the key itself.
alice=$("$BIN" keygen alice "$work/keys" --tenant acme --user alice --role user | head -1)
bob=$("$BIN" keygen bob "$work/keys" --tenant acme --user bob --role approver | head -1)
start

echo "--- alice (role: user) opens a session and writes a file"
id=$(curl -s -H "Authorization: Bearer $alice" -d '{}' "$base/v1/agent/sessions" |
  sed -n 's/.*"session":"\([^"]*\)".*/\1/p')
turn="$base/v1/agent/sessions/$id/messages"
curl -s -H "Authorization: Bearer $alice" -d '{"text":"/files.write path=notes.txt text=hello"}' "$turn"; echo

echo "--- alice asks to delete it: that cannot be undone, so it waits for someone else"
reply=$(curl -s -H "Authorization: Bearer $alice" -d '{"text":"/files.delete path=notes.txt"}' "$turn")
echo "$reply"
apr=$(echo "$reply" | sed -n 's/.*"approval":"\([^"]*\)".*/\1/p')
decide="$base/v1/agent/approvals/$apr/decision"

echo "--- alice tries to approve her own request: refused"
curl -s -H "Authorization: Bearer $alice" -d '{"approve":true}' "$decide"; echo

echo "--- bob (role: approver) approves; the delete runs"
curl -s -H "Authorization: Bearer $bob" -d '{"approve":true}' "$decide"; echo

echo "--- the audit chain: each line carries the hash of the one before"
cut -f1,3,4,5,6 "$work/state/audit.log"

echo "--- someone edits the log (alice's name becomes mallory) and the server restarts"
kill "$pid"; wait "$pid" 2>/dev/null || true; pid=""
sed '2s/alice/mallory/' "$work/state/audit.log" > "$work/audit.edited"
mv "$work/audit.edited" "$work/state/audit.log"
if start; then
  echo "unexpected: the server started on a changed log"; exit 1
fi
echo "refused to start:"; head -3 "$work/server.log"
pid=""
