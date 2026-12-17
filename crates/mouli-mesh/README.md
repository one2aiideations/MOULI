# mouli-mesh

What each machine can do, and how to split a model across machines to match. Used with
`mouli-serve stage` and `mouli-serve serve --pipeline` (see `crates/mouli-serve/deploy/README.md`).

- **`profile`**: memory, GPUs (sysfs, and `nvidia-smi` when present), measured memory bandwidth and
  rough GFLOPS. The machine id sent to others is a hash of `/etc/machine-id`, never the id.
- **`registry`**: a profile as signed text (HMAC-SHA-256 under a shared secret) in one UDP
  datagram, and the table of machines heard from. A machine answers a newly heard machine at once,
  so a question from any port gets an answer.
- **`schedule`**: layers split in proportion to speed (memory bandwidth, since a token reads every
  weight once), capped by each machine's memory, largest remainders; and a choice of the fewest
  machines that give the best estimated token time, counting a round trip per hop. A model that
  fits one fast machine stays there.

```text
mouli-meshd run  --secret-file F [--port 8092] [--interval 5] [--stage-port 8090] [--bench]
mouli-meshd plan --secret-file F --layers N --layer-mb MB [--head-mb MB] [--listen 6]
```

`plan` prints the `mouli-serve stage` command for each machine and the `serve --pipeline` line.

What it does not do yet: measure a GPU's own memory bandwidth (the planner weighs a GPU machine by
its RAM bandwidth, which understates it), read layer sizes from a model file (give `--layer-mb`;
`mouli-serve fit MODEL` shows sizes), cross routers (UDP broadcast stays on the local network), or
start the stages itself. The announcements are signed but not encrypted, and a captured one can be
replayed to keep a machine looking present for a while.
