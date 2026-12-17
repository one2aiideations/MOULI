# Security

MOULI is early software and nothing here is production-ready. It is still built to be safe by default, and we want
to hear about problems.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub's private reporting: on the repository
page choose **Security**, then **Report a vulnerability**. Include what you found, how to reproduce it, and which
version or commit. We aim to answer within a week.

## What the server does today

- API keys are kept only as SHA-256 hashes; a key is shown once when it is made. Keys can expire (`--days`), be
  revoked while the server runs (`revoke`), and be limited to some models (`--models`). `list` shows who has a key
  and never a key or hash.
- Every request is checked for a key, rate-limited per key, and bounded in size and time. Requests that wait for
  the model are queued fairly per key and refused with 503 when the queue is full. Every answer carries an
  `X-Request-Id`, and the optional request log (never message text) has the same id.
- Agent actions run as the person the key stands for. Consequential actions need approval from a different person.
  Every action is written to a hash-chained audit log that can be signed and checked.
- Tenants cannot see each other's sessions, files or approvals. A person may have 32 open agent sessions.
- `web.fetch` and the `browser.*` tools are off until an operator lists the hosts a tenant may read; they refuse
  private, loopback, link-local and cloud-metadata addresses and connect only to addresses they have checked. The
  agent sees a page as numbered data, never a real browser. Passwords and file fields are never filled by the
  agent. `--egress-log` records every outbound request (host and result, never the path or body).
- Secrets the agent uses (`--secrets`) are used by name; the agent never sees the value, it is removed from page
  text, and it can only be sent in a second-person-approved POST to a host the secret is tied to.
- `--sandbox` (Linux, Landlock): after start the server can write only in the folders it was given.
- The server speaks plain HTTP. For the internet, put it behind a TLS proxy (see `crates/mouli-serve/deploy/`).
- The server crate forbids `unsafe` Rust. The only `unsafe` in the model engine is the AVX2 kernel module.

## Not yet done

- No TLS in the server itself (use a proxy); the key file and secrets file are protected only by file permissions.
- `--sandbox` limits where the server can write; it does not limit what it can read or which network addresses it
  can reach.
- The HTTP and JSON parsers were attacked by hand with 26 kinds of bad request (`crates/mouli-serve/tests/abuse.py`)
  and survived, and a one-hour soak (4 clients on 2 slots, abuse every 5 minutes) gave 1334 of 1334 answers and 12 clean abuse rounds, with threads and file descriptors steady. Memory grew from 942 MB to 1034 MB over the hour (10%), levelling off; that may be the caches filling, and a longer run is needed to rule out a slow leak. There is no continuous fuzzing, and the model-file reader has unit tests but has not been fuzzed
  against hostile files.
- A whole request must arrive within 30 s and at most 128 connections are open at once, but there is no limit per
  client address; do that at the proxy.
- The server has been run on a development laptop and in a container, not yet in production. The GPU path (`--gpu`) has run only on an integrated Intel GPU, where it is slower than the CPU.
- Pipeline stages (`--pipeline`) encrypt and authenticate every message with ChaCha20-Poly1305 under a key from a shared-secret handshake, with no forward secrecy. The wire code has unit tests and a loopback run, not an outside review; run stages on a private network.

Treat the first releases as a preview: run them behind a proxy, on a machine you can afford to rebuild, and tell us
what you find.
