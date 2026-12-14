#!/bin/sh
# The governed agent. Start the server with:  mouli-serve serve ... --agent --files ./files --state ./state
# Every action goes through one gateway: your key decides who you are and what you may do.
set -eu
: "${BASE:=http://127.0.0.1:8080}" "${KEY:?set KEY}"
auth="Authorization: Bearer $KEY"

echo "--- open a session"
reply=$(curl -s -H "$auth" -d '{}' "$BASE/v1/agent/sessions")
echo "$reply"
id=$(echo "$reply" | sed -n 's/.*"session":"\([^"]*\)".*/\1/p')
turn="$BASE/v1/agent/sessions/$id/messages"

echo "--- call a capability directly: /name key=value ..."
curl -s -H "$auth" -d '{"text":"/files.write path=notes.txt text=hello"}' "$turn"; echo
curl -s -H "$auth" -d '{"text":"/files.list"}' "$turn"; echo
curl -s -H "$auth" -d '{"text":"/files.read path=notes.txt"}' "$turn"; echo

echo "--- chat with the model in the same session"
curl -s -H "$auth" -d '{"text":"Say hello in five words."}' "$turn"; echo

echo "--- something consequential waits for a second person to approve it"
curl -s -H "$auth" -d '{"text":"/files.delete path=notes.txt"}' "$turn"; echo
echo "(another person with an approver role then calls POST /v1/agent/approvals/APR-ID/decision {\"approve\":true})"

echo "--- the conversation so far"
curl -s -H "$auth" "$BASE/v1/agent/sessions/$id/history"; echo
