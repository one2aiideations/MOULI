# mouli-serve HTTP API

Everything is JSON over HTTP/1.1. Send `Authorization: Bearer KEY` (not needed with `--no-auth`). Errors
look like `{"error":{"message":"...","type":"..."}}` with the usual status codes: 400 invalid request,
401 no or wrong key, 403 not allowed (a key limited to other models, or the agent endpoints without an identity), 404 unknown model or endpoint, 405 wrong method, 429 too many
requests or the daily allowance used (`Retry-After` says when), 503 the model is busy (`Retry-After`),
500 the model failed (details are in the server log, never in the answer). The examples below were
run against Llama-3.2-1B; see `examples/` for scripts.

A machine-readable description of every call is in [`openapi.yaml`](openapi.yaml) (OpenAPI 3.0), for client generators and API tools; a test keeps it, this page and the server's routes in step.
Every answer carries an `X-Request-Id` header (the request's own `X-Request-Id` is kept when it is 1 to 64 letters, digits, `-`, `_` or `.`; otherwise the server makes one), and the `--log` line for the request has the same `id`, so an error a client reports can be found in the log.

## Models

| Call | What it does |
|---|---|
| `GET /v1/models` | The model names (local files and `--upstream` names). |
| `GET /v1/models/{id}` | One model, or 404. |

## Generating

| Call | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat. `model`, `messages` (roles `system`, `user`, `assistant`, `tool`; content a string or a list of `{"type":"text"}` parts), `max_tokens`, `temperature`, `top_p`, `seed`, `stop` (string or list), `stream` (+ `stream_options.include_usage`), `tools` / `tool_choice` (function calling), `response_format: {"type":"json_object"}`. |
| `POST /v1/completions` | Plain text continuation: `prompt` (a string), the same sampling fields, `stream`. |
| `POST /v1/embeddings` | `input` (a string or up to 64 strings) gives one vector of length 1 each: the mean of the model's final hidden states. |

```sh
curl -s localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"temperature":0}'
# {"id":"chatcmpl-1","object":"chat.completion","model":"...","choices":[{"index":0,"message":{"role":"assistant","content":"Hello, it's nice to meet you."},"finish_reason":"stop"}],"usage":{"prompt_tokens":16,"completion_tokens":10,"total_tokens":26}}
```

Streaming sends `data: {...}` lines (`chat.completion.chunk`, or `text_completion` for `/v1/completions`)
and ends with `data: [DONE]`. With temperature 0 the server guesses ahead from text that already
appeared and checks the guesses in one pass; the answer is the same, repeated text comes out faster
(`MOULI_NO_SPECULATE=1` turns it off).

## Looking at the server

| Call | What it does |
|---|---|
| `GET /health` | `{"status":"ok"}`; no key needed. `mouli-serve healthcheck ADDR` calls it. |
| `GET /v1/usage` | The calling key's tokens used today and its allowance. |
| `GET /v1/fit` | Which models fit this machine's memory, and the expected speed. |
| `GET /metrics` | Prometheus text: requests, tokens, queue wait, refusals. |
| `GET /` | The chat page (off with `--no-ui`). |

## The governed agent (`--agent`)

A key made with `--tenant`, `--user` and `--role` acts as that person. Every action goes through one
gateway: roles decide what is allowed, consequential actions wait for a second person, and everything
lands in a hash-chained audit log (`--state DIR`).

| Call | What it does |
|---|---|
| `POST /v1/agent/sessions` | Opens a session: `{"events":[{"event":"session","session":"ses-000001"}]}`. |
| `POST /v1/agent/sessions/{id}/messages` | `{"text":"..."}`: chat, or `/capability key=value ...` to call a tool (`files.write`, `files.read`, `files.list`, `files.delete`, `web.fetch`, `browser.open`, `browser.click`, `browser.fill`). Replies are `output`, `approval` (waiting for someone else) or `error` events. |
| `DELETE /v1/agent/sessions/{id}` | Closes a session you own. Refused (`400`) while an approval for it is pending. A person may have 32 open at once; the 33rd `POST /v1/agent/sessions` is `429` until one is closed. |
| `GET /v1/agent/sessions/{id}/history` | The conversation so far. |
| `POST /v1/agent/approvals/{id}/decision` | `{"approve":true}` by a person with the approver role who is not the requester. |
| `POST /v1/agent/jobs`, `GET /v1/agent/jobs`, `DELETE /v1/agent/jobs/{id}` | Scheduled jobs that run as the person. |

`examples/governed.sh` runs the whole story, including a tampered audit log that stops the server
from starting.

## The same tools over MCP (`POST /mcp`, with `--agent`)

Any client that speaks the [Model Context Protocol](https://modelcontextprotocol.io) can use the
agent's tools: an assistant, an editor, an agent framework. Use the same API key as for
`/v1/agent/`; the client is that person, and each call goes through the same gateway (roles,
approval, audit).

- Send JSON-RPC 2.0 messages with `POST /mcp`. `initialize` opens a session and returns its id in
  the `Mcp-Session-Id` header; send that header on every later request. A missing header is `400`;
  another person's session is `404` (start again with `initialize`).
- Offered: `initialize`, `ping`, `tools/list`, `tools/call`. Resources, prompts, sampling and batches
  are not. Answers are plain JSON, so `GET` is `405`.
- Each capability is a tool with the same name (`files.write`, `notes.delete`, ...). Arguments are
  text. A tool that only reads is marked `readOnlyHint`; one that cannot be undone is marked
  `destructiveHint` and waits for a second person: the result says it is held and gives the approval
  id, and the approver decides it at `/v1/agent/approvals/{id}/decision`.
- Text that comes back from a tool is data. The server tells the client so in its `instructions`.

```
curl -s localhost:8080/mcp -H "Authorization: Bearer $KEY" -i \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}'
curl -s localhost:8080/mcp -H "Authorization: Bearer $KEY" -H "Mcp-Session-Id: $SID" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"files.list","arguments":{}}}'
```

## Limits worth knowing

`--per-minute` requests per key, `--daily-tokens` per key, a fair queue for the model (one answer at a
time), `max_tokens` capped by the server, prompts limited in size. Browser pages need
`--cors-origin`. Chats for `--upstream` models leave this computer; the server says so at start.
