#!/bin/sh
# Talks to a running mouli-serve with curl only. See examples/README.md for BASE, KEY and MODEL.
set -eu
: "${BASE:=http://127.0.0.1:8080}" "${KEY:?set KEY}" "${MODEL:?set MODEL}"
auth="Authorization: Bearer $KEY"

echo "--- health (no key needed)"
curl -s "$BASE/health"; echo

echo "--- models"
curl -s -H "$auth" "$BASE/v1/models"; echo

echo "--- one answer"
curl -s -H "$auth" -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 12 times 12? Number only.\"}],\"max_tokens\":16,\"temperature\":0}" \
  "$BASE/v1/chat/completions"; echo

echo "--- streamed (server-sent events)"
curl -sN -H "$auth" -d "{\"model\":\"$MODEL\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Name three fruits.\"}],\"max_tokens\":40}" \
  "$BASE/v1/chat/completions"; echo

echo "--- JSON mode: the answer is always one valid JSON object"
curl -s -H "$auth" -d "{\"model\":\"$MODEL\",\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"Describe a fictional person: name and age.\"}],\"max_tokens\":120,\"temperature\":0}" \
  "$BASE/v1/chat/completions"; echo

echo "--- stop: the answer ends before the first '5'"
curl -s -H "$auth" -d "{\"model\":\"$MODEL\",\"stop\":[\"5\"],\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 10 separated by spaces.\"}],\"max_tokens\":40,\"temperature\":0}" \
  "$BASE/v1/chat/completions"; echo

echo "--- what this key has used today"
curl -s -H "$auth" "$BASE/v1/usage"; echo
