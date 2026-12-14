# Security

MOULI is early software and nothing here is production-ready. It is still built to be safe by default, and we want
to hear about problems.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub's private reporting: on the repository
page choose **Security**, then **Report a vulnerability**. Include what you found, how to reproduce it, and which
version or commit. We aim to answer within a week.

## What the server does today

- API keys are kept only as SHA-256 hashes; a key is shown once when it is made.
- Every request is checked for a key, rate-limited per key, and bounded in size and time. Requests that wait for
  the model are queued fairly per key and refused with 503 when the queue is full.
- Agent actions run as the person the key stands for. Consequential actions need approval from a different person.
  Every action is written to a hash-chained audit log that can be signed and checked.
- Tenants cannot see each other's sessions, files or approvals.
- `web.fetch` is off until an operator lists the hosts a tenant may read; it refuses private, loopback,
  link-local and cloud-metadata addresses and connects only to addresses it has checked.
- The server speaks plain HTTP. For the internet, put it behind a TLS proxy (see `crates/mouli-serve/deploy/`).
- The server crate forbids `unsafe` Rust. The only `unsafe` in the model engine is the AVX2 kernel module.

## Not yet done

- No TLS server side; no key revocation or expiry yet; no tool sandbox beyond the file store's own checks.
- The engine has not been fuzzed against hostile model files.
