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

`plan` prints the `mouli-serve stage` command for each machine and the `serve --pipeline` line. `up` does it: it sends each machine a signed assignment, and a machine running `run --stage-program mouli-serve --stage-cache DIR` starts that stage (fetching its weights from `--seeds`; see `mouli-serve seed`). `up --watch` plans again as machines come and go. `--peers HOST,...` reaches machines on other networks. Announcements carry a time; ones more than 30 s off are refused (keep clocks in sync), and an older one than already seen is ignored. A stage started by the agent stops when the agent does only if the service manager stops the whole group (`KillMode=control-group`, systemd's default).

What it does not do yet: read layer sizes from a model file (give `--layer-mb`;
`mouli-serve fit MODEL` shows sizes), cross routers on its own (broadcast stays on the local network; use `--peers`), set up a tunnel between sites, or encrypt the announcements (they are signed, and carry a machine's memory and GPU names). Build with `--features gpu` for `profile --bench` to measure the GPU's memory speed.

## Machines on different networks

Broadcast stays on one network. For machines elsewhere, list them: `--peers HOST[:PORT],...` or
`--peers-file FILE` (one address per line, read again every few seconds: adding a line joins a
machine). The announcement is then sent to each address directly and they answer. Stage traffic is
already encrypted and authenticated, so a tunnel is not needed for secrecy, only for reachability
(machines behind NAT or a firewall): run WireGuard or any VPN between the sites and use the
tunnel addresses in `--peers` and `--fetch-from`. Each machine needs its mesh port (UDP 8092), its
stage port (TCP 8090) and, for a seed, its seed port (TCP 8093) reachable. Over the internet every
token crosses the network once per stage, so expect tens of milliseconds per stage per token; see
`MOULI_PIPELINE_SPECULATE` in the server notes for guessing ahead.
