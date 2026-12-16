#!/bin/sh
# The governed tools over MCP, in a minute: an MCP client (here: curl) connects as a person, lists
# the tools, writes a file, asks for a delete that waits for a second person, and the second person
# approves. It starts its own server in a temporary folder and stops it at the end.
#
#   MODEL=/path/to/any.gguf ./examples/mcp.sh
#
# BIN is the mouli-serve program (default: mouli-serve on PATH). Nothing is sent anywhere else.
set -eu
: "${MODEL:?set MODEL to a .gguf file (it is only listed; this demo never asks it anything)}"
: "${BIN:=mouli-serve}" "${PORT:=8198}"
work=$(mktemp -d)
pid=""
stop() { [ -z "$pid" ] || kill "$pid" 2>/dev/null || true; rm -rf "$work"; }
trap stop EXIT
mkdir -p "$work/models" "$work/files"
ln -s "$(readlink -f "$MODEL")" "$work/models/model.gguf"
base="http://127.0.0.1:$PORT"

alice=$("$BIN" keygen alice "$work/keys" --tenant acme --user alice --role user | head -1)
bob=$("$BIN" keygen bob "$work/keys" --tenant acme --user bob --role approver | head -1)
"$BIN" serve --models "$work/models" --keys "$work/keys" --bind "127.0.0.1:$PORT" \
  --agent --files "$work/files" --state "$work/state" > "$work/server.log" 2>&1 &
pid=$!
n=0
until curl -s "$base/health" > /dev/null 2>&1; do
  n=$((n + 1))
  if [ "$n" -gt 60 ] || ! kill -0 "$pid" 2>/dev/null; then echo "the server did not start"; exit 1; fi
  sleep 1
done

rpc() { # rpc KEY SESSION JSON
  curl -s -H "Authorization: Bearer $1" ${2:+-H "Mcp-Session-Id: $2"} -d "$3" "$base/mcp"; echo
}

echo "--- alice's client says hello and gets a session"
sid=$(curl -s -i -H "Authorization: Bearer $alice" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  "$base/mcp" | sed -n 's/^[Mm]cp-[Ss]ession-[Ii]d: *\([^[:space:]]*\).*/\1/p')
echo "session $sid"

echo "--- the tools it can use (names only)"
rpc "$alice" "$sid" '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' | grep -o '"name":"[^"]*"' | tr '\n' ' '; echo

echo "--- write a file"
rpc "$alice" "$sid" '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"files.write","arguments":{"path":"notes.txt","text":"hello"}}}'

echo "--- delete it: that cannot be undone, so the result says it is held"
held=$(rpc "$alice" "$sid" '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"files.delete","arguments":{"path":"notes.txt"}}}')
echo "$held"
apr=$(echo "$held" | sed -n 's/.*approval id \([^)]*\)).*/\1/p')

echo "--- bob approves at the agent endpoint; the delete runs"
curl -s -H "Authorization: Bearer $bob" -d '{"approve":true}' "$base/v1/agent/approvals/$apr/decision"; echo
ls "$work/files/acme" 2>/dev/null | sed 's/^/left in the folder: /'; echo "(nothing left means it was deleted)"
