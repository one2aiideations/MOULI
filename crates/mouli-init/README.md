# mouli-init

A small service supervisor, written in Rust with no unsafe code. It starts services in order,
restarts them when they fail (with growing pauses, and gives up on one that keeps dying at once),
and stops them cleanly: a polite TERM first, KILL after a grace period.

```sh
cargo build --release -p mouli-init
target/release/mouli-init check crates/mouli-init/examples/services   # read the files, print the start order
target/release/mouli-init run   crates/mouli-init/examples/services   # start everything; Ctrl-C stops it in reverse order
```

A service is one file, `NAME.service`, of `key = value` lines (`#` starts a comment):

| Key | Meaning |
|---|---|
| `exec` | the program and its arguments, split on spaces (no quoting: put anything fancier in a script) |
| `after` | a service that must be started first (repeat the line for more) |
| `restart` | `always`, `on-failure` (default) or `never` |
| `env` | `NAME=value`, repeatable |

A missing dependency or a cycle is an error before anything starts. Not yet there: sockets,
readiness checks, resource limits.
