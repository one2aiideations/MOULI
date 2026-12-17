# MOULI Server: what is built, what is required (2026-12-13)

## Built (all in crates/mouli-serve, merged unless stated)
- OpenAI-compatible API: /health, /v1/models, /v1/chat/completions (+ streaming). #63
- Agent endpoints bound to the API key's tenant/user/role; session ownership; approvals. #65
- Interface Caller (tenant + requester reach an application): PR #66, waiting for CI.
- Files tool (per tenant, sandboxed, delete needs approval): branch tools-files-app, PR after #66.
- Deploy files + guide: crates/mouli-serve/deploy (this branch, server-deploy).

## Required from the owner (my defaults in brackets)
1. A real model to test on (small Qwen/Gemma ~1-2 GB). Needs explicit OK to download.   [ask]
2. TLS: reverse proxy (Caddy) for v1.                                                    [default: yes]
3. Next tools: web fetch (per-tenant domain approval), then scheduled agents.            [default: yes]
4. Deploy target: plain Linux VPS binary + systemd first, bootable image later.          [default: yes]
5. Security housekeeping, needs the owner:
   - revoke the OpenAI key named in a file in ~/.local/share/Trash/files (not opened);
   - OK to delete that file; OK to delete ~3 GB of duplicate zips.
6. Older questions: paritharaya in Rust; Governance app merge; Browser as app; memory wording.

## Not verified
- Engine backend on a real model. Caddyfile and systemd unit not run on a real server.
  (systemd-analyze accepted the unit apart from the missing binary.)
- Agent requests are serialised on one thread.

## Next work, in order
1. Merge #64, #66; rebase and PR the Files tool.
2. Web fetch tool (needs network policy per tenant).
3. Server OS image profile (after the VPS binary path is proven).
4. Real-model run.
