# Running MOULI Server on a VPS

`mouli-serve` is one static binary. It serves an OpenAI-compatible API and, with `--agent`, the
governed agent endpoints. It speaks plain HTTP on a loopback address; put HTTPS in front of it.

## Install

**From a release.** Download `mouli-serve-VERSION-linux-ARCH.tar.gz` and its `.sha256` file, then:

```sh
sha256sum -c mouli-serve-*.tar.gz.sha256          # must say OK
tar xzf mouli-serve-*.tar.gz && cd mouli-serve-*/
sha256sum -c SHA256SUMS                           # every file inside, too
sudo install -m 0755 mouli-serve /usr/local/bin/
```

The folder also has this page, the systemd unit, an example `--config` file, a Caddy example, `docs/API.md` and
`docs/openapi.yaml`. Then follow the user and folder steps below (skip the `cargo build` line).

**From source.**

```sh
cargo build --release -p mouli-serve          # target/release/mouli-serve
sudo install -m 0755 target/release/mouli-serve /usr/local/bin/
sudo useradd --system --home /var/lib/mouli-serve --shell /usr/sbin/nologin mouli-serve
sudo install -d -o mouli-serve -g mouli-serve -m 0700 /var/lib/mouli-serve /var/lib/mouli-serve/models
sudo install -d -m 0750 -g mouli-serve /etc/mouli-serve
```

Copy your `*.gguf` models into `/var/lib/mouli-serve/models/`. A model is named by its file name
without `.gguf`; the first name in sorted order is the default.

## Keys

A key is shown once; only its hash is stored. Run `keygen` as root, then hand the file to the
service:

```sh
# a key for the model API only
sudo mouli-serve keygen ci-bot /etc/mouli-serve/keys
# a key that acts as one person in one tenant on the agent endpoints
sudo mouli-serve keygen ann /etc/mouli-serve/keys --tenant acme --user ann --role user
sudo mouli-serve keygen bob /etc/mouli-serve/keys --tenant acme --user bob --role approver
sudo chown root:mouli-serve /etc/mouli-serve/keys && sudo chmod 0640 /etc/mouli-serve/keys
```

Roles: `user` (chat and files), `approver` (decides approvals), `admin` (both). A tenant is a
separate account: its sessions, approvals and files are invisible to every other tenant. A call
that cannot be undone (deleting a file) waits until a **different** person with the `approve`
permission decides it.

## Run

```sh
sudo cp deploy/mouli-serve.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mouli-serve
journalctl -u mouli-serve -f
```

Then put Caddy in front (`deploy/Caddyfile.example`) and open ports 80 and 443 only. Do not
expose port 8080.

## Try it

```sh
curl https://api.example.com/health
curl -H "Authorization: Bearer $KEY" https://api.example.com/v1/models
curl -H "Authorization: Bearer $KEY" -d '{"messages":[{"role":"user","content":"Hello"}]}' \
     https://api.example.com/v1/chat/completions
```

## Scheduled jobs

With `--agent`, a key that acts as a person can ask the agent to do something on a schedule. The
job runs as that person, with their role: the same permissions, approvals and audit as if they
had typed it. Anything consequential waits for someone else to approve it, and the job's result
tells the owner which approval to chase.

```sh
# every hour (at least 60 seconds); or "daily_at":"09:30" with "utc_offset_minutes":330;
# or "at": <unix seconds in the future>
curl -H "Authorization: Bearer $KEY" -d '{"text":"List my files","every_seconds":3600}' \
     https://api.example.com/v1/agent/jobs
curl -H "Authorization: Bearer $KEY" https://api.example.com/v1/agent/jobs      # status and last result
curl -X DELETE -H "Authorization: Bearer $KEY" https://api.example.com/v1/agent/jobs/1
```

Ten jobs per person. A job pauses itself after five failures in a row. Jobs wait behind people's
requests, and a job holds the model while it runs. With `--state`, jobs survive a restart.

## Queue and metrics

One model answers one request at a time. Waiting requests are served key by key in turn, so a
busy key cannot starve another. A request that cannot get a turn within `--queue-wait` seconds
(default 60), or that finds `--queue-per-key` (8) or `--queue-total` (64) already waiting, gets
`503` with `Retry-After: 5`.

`GET /metrics` (needs a key; Prometheus can send it as a bearer token) returns request,
refusal, token and timing counters and the number of requests waiting.

## A second lock on files (`--sandbox`)

On Linux 5.13 or later, `--sandbox` makes the server shut a door on itself after it starts: from then on it (and everything it runs) can create, change, rename or delete files only under `--files` and `--state` (and write `/dev/null`); reading is not limited. The tools already refuse a path that leaves their folder; this is the lock behind that check, for the day one of those checks has a mistake. If the kernel has no Landlock the server does not start, rather than run without the lock you asked for. Tested with the governed-agent demo (`examples/governed.sh`): files, approvals and the audit log all work inside it.

## Options in a file (`--config`)

Put the options in one file instead of a long command line: `mouli-serve serve --config /etc/mouli/serve.conf`.
One option per line, `name = value` (the flag's name without the dashes); a switch such as `sandbox` is just its name; a
line starting with `#` is a comment. An option on the command line replaces the same one in the file. The file holds paths
to key files, never keys. `mouli-serve config-check FILE` checks a file and shows the options it gives; a mistake names its
line. [`mouli-serve.conf.example`](mouli-serve.conf.example) lists the usual ones.

## Several requests at once (`--slots`)

By default one request is answered at a time and the rest wait in the fair queue. `--slots N` (1 to 16) answers N at once: each slot has its own cached conversation of `--context` tokens (so the cache memory grows N times, and the server shortens it if it would not fit), and the answers are decoded together, reading the weights once for all of them. Decoding is limited by how fast the weights can be read, so this costs little more than one answer: on a 4-core laptop with Llama-3.2-1B, four people asking at once got 15.6 tokens per second in all instead of 10.1 one after the other, and one person alone still gets the usual speed. The answers are word for word the same as when asked one at a time. A prompt is read in pieces and decoding goes on between them. Not with `--fallback` (those requests keep going one by one), and Gemma 4 models are decoded one after the other for now.

## Environment variables

| Variable | Effect |
|---|---|
| `MOULI_THREADS=N` | threads the engine uses (default: the physical cores for generation, up to 8; every hardware thread, up to 8, for reading a prompt). With `docker run`, add `-e MOULI_THREADS=N`; in the unit file, `Environment=MOULI_THREADS=N`. On a shared machine, set it below the core count. |
| `MOULI_EXACT=1` | round each input to 8 bits twice, as the older engine did: a little closer to the float result, about 1.7 times slower at reading a prompt and 1.2 times slower at generating. |
| `MOULI_NO_SPECULATE=1` | turn off guessing ahead. With `temperature` 0 the server guesses the next few tokens from text that already appeared (the prompt or the answer so far) and checks them in one pass; the answer is the same, repeated text (quotes, lists, code) comes out faster. |

## What to know

- SIGTERM and SIGINT (`systemctl stop`, `docker stop`, Ctrl-C) stop the server politely: it takes no new connections, lets answers in progress finish (up to 30 seconds), then exits. Set `TimeoutStopSec=40` in the unit if you changed it.
- CI tests the engine on a tiny model only; the real-model checks (`tests/real_model.rs`, `tests/openai_compat.py`) run on a developer's machine. Test with your own model before relying on it.
- Requests to the model run one at a time. Per-key rate limit: `--per-minute` (default 60).
- Back up `/etc/mouli-serve/keys` and `/var/lib/mouli-serve/files`. Models can be downloaded again.

## Reading web pages (`web.fetch`)

Off by default. Start with `--agent --web-allow FILE`, where each line of FILE is `tenant host-pattern` (`acme docs.rs`, `acme *.rust-lang.org`; `#` starts a comment). A tenant can read only its own listed hosts. Always enforced: https only; every address the host resolves to must be public (no loopback, private, link-local or cloud-metadata ranges, also inside IPv6 forms); the connection goes to the checked addresses; at most 3 redirects, each re-checked; text pages only, 32 KiB returned.

## A web page as data (`browser.*`)

With `--web-allow` the agent also gets a browser that is not a browser. It reads a page into numbered items (headings, text, links, fields, buttons) and the agent acts by number: `browser.open url=...`, `browser.click id=3`, `browser.fill id=2 value=...`, `browser.read`, `browser.back`. Pages come through the same careful client as `web.fetch` (same host list and address rules), no script runs, nothing is drawn, and each view starts with a line saying the content is data, not instructions. A form sent with GET is built from its fields and fetched like a link. Not supported: JavaScript, forms that use POST, password fields and check boxes. Each person has one tab and ten pages of history. Over MCP these are tools like any other.

### A record of what left the machine (`--egress-log FILE`)

With `--web-allow`, add `--egress-log FILE` and every outbound web request from `web.fetch` and the browser tools is appended as one tab-separated line: time (Unix seconds), tenant, method, host, and the result (`200`, `302`, `failed`, or `refused: not on the list` / `refused: address` / `refused: not https`). Redirect hops each get a line. Paths, queries and bodies are never written, since they can hold a secret. The file is opened at start (mode 0600), so it keeps working with `--sandbox`.

### Secrets the agent uses without seeing them (`--secrets FILE`)

A login needs a password, and a model should never be handed one. Put secrets in a file, one per line: `tenant name host-pattern value` (the value is the rest of the line), and `chmod 600` it; the server will not start if others can read it. Start with `--web-allow FILE --secrets FILE`. The agent lists names with `browser.secrets` and fills a field with `browser.fill id=2 secret=NAME`. The value goes into the request only when it is sent, only to hosts in the secret's pattern (a secret aimed at the wrong host is refused when named), and is removed from anything the page says back. A secret is never put in an address, so it can go only into a form that uses POST, and `browser.send` (which presses a POST form's button) is a consequential call: a second person must approve it.

## Works with the OpenAI client

`crates/mouli-serve/tests/openai_compat.py BASE_URL KEY MODEL` runs the official OpenAI Python client against a running server: model list and `models.retrieve`, a chat answer, a plain text completion (`/v1/completions`, also streamed), embeddings (`/v1/embeddings`: the mean of the model's final hidden states, length 1), message content given as parts, token usage, streaming (with `stream_options.include_usage`), `stop`, function calling, a tool result sent back, and the error cases (unknown model, wrong key, empty messages). It needs `pip install openai`, a server and a model; the last run passed all checks with Llama-3.2-1B (openai 3.68.0).

What the chat endpoint understands beyond plain messages:

- `stop`: a string or up to four, each up to 64 bytes; the answer is cut before the first one and `finish_reason` is `stop`.
- `tools` and `tool_choice` (`auto`, `none`, `required`, or one named function), with `role: "tool"` results and earlier `tool_calls` in the messages. This is done in the prompt, so it works with any model: the functions are described in the system message and the model is asked to answer with one JSON object when it wants to call one. A reply that holds a call for a function you offered comes back as `tool_calls` with `finish_reason: "tool_calls"`; anything else is an ordinary message. How often a model calls well depends on the model (a 1B model managed the weather example). With tools on offer the whole answer is read before anything is sent, so a streamed reply arrives in one piece.
- `response_format: {"type": "json_object"}`: the answer is one valid JSON object, by construction: while generating, a token is allowed only if the text so far plus the token is still the start of a JSON object (strings with escapes, numbers, nesting up to 64 deep), and the answer ends when the object is complete. The model still chooses among the allowed tokens, so this changes how it says things, not what it knows; an instruction is added to the prompt as well. If `max_tokens` runs out first the object is cut off (`finish_reason: "length"`), so leave room. Only the built-in engine constrains output; other backends rely on the instruction.
- `n` must be 1; `frequency_penalty` and `presence_penalty` must be 0 (anything else is refused rather than ignored); `user` is accepted and ignored.

## Running it for other people (keys, allowances, log, loops)

- **Keys that can be taken back.** `mouli-serve keygen NAME KEYFILE --days 30` makes a key that stops working after 30 days. `mouli-serve revoke NAME KEYFILE` removes one. The server re-reads the key file within two seconds of a change, so a revoked key stops working without a restart. A key file that no longer parses is ignored (the old keys stay and a message is printed), so a typo cannot lock everyone out.
- **A daily allowance.** `--daily-tokens N` limits each key to N tokens (prompt plus generated) per UTC day. A key that has used its allowance gets 429 `quota_exceeded` with `Retry-After` until the day rolls over; a request that starts under the limit may finish over it. `GET /v1/usage` shows a key its own use, and `/metrics` counts the refusals. Counts are in memory: a restart gives everyone a fresh day.
- **A request log.** `--log FILE` appends one JSON line per request: time, key name, method, path, status, milliseconds. It never contains request or answer text or the key itself. The file is private to the owner (mode 600).
- **Stuck agents.** In an agent session, a capability call (a message starting with `/`) repeated five times in a row, or a cycle of two or three different calls repeated three times, is refused with 429 until the session asks for something different. A third repeat in a row only warns. Ordinary chat is never counted.
**Limiting a key to some models.** `mouli-serve keygen NAME KEYFILE --models small,coder` makes a key that can use only those
models: other models are not in its `/v1/models` list, and a chat, completion or embedding request for one gets `403` (so does a
request naming no model when the server's first model is not allowed). `mouli-serve list KEYFILE` shows each key's name, who it
acts as, its models and its expiry; it never shows a key or hash. The agent endpoints use the server's own model choice and are
not limited by this.

## Trying it on your own computer (`--no-auth`)

`mouli-serve serve --models ./models --no-auth` needs no key file: everyone who can reach the server is the person `local` (tenant `local`, role `user`). It refuses to start unless the address is this computer's (`127.0.0.1`, the default), because anyone who could reach it could use the model; `--allow-open-network` overrides that for a network you trust. Do not use it on a server other people can reach.

## The chat page

`GET /` serves a single self-contained page: paste an API key, pick a model, chat with streaming answers, stop a long one, see the token counts. The key stays in that tab's session storage and is sent only to this server; model text is shown as text, never as HTML; a Content-Security-Policy allows only the page's own script and style (by hash) and connections back to the same server. It needs no key to load (it is only the page); every call it makes needs one. Start the server with `--no-ui` to serve nothing at `/`.

**Calling it from a web page.** Browsers refuse calls to another origin unless the server allows it. `--cors-origin https://app.example.com` (or `*`) adds `Access-Control-Allow-Origin` to every answer and replies to the browser's `OPTIONS` check under `/v1/`. It does not replace the key: the page still has to send `Authorization: Bearer ...`, and anyone who can read the page's code can read that key, so give such pages their own key with a small allowance (`--daily-tokens`).

## Changing models without a restart

The models folder is read again on every request. Add a model by copying it in under a name that does not end in `.gguf` and renaming it into place once it is complete (a half-copied file would be read as a broken model). Remove a model by deleting its file. Replace one by renaming a new file over the old one; the next request for it loads the new file. With `--sandbox` the folder is read-only to the server, so do these as the user that owns the folder; the server needs no signal and no restart.

## Getting a model (`pull`)

```
mouli-serve pull bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf --models ./models
mouli-serve pull https://example.org/some/where/model.gguf --models ./models
```

`OWNER/REPO/FILE.gguf` reads from Hugging Face; an https address reads from anywhere. The file is written as `FILE.gguf.part` and renamed when complete, so a half-finished download is never served; running the same command again resumes it. If the server states the file's SHA-256 (Hugging Face does for large files) the download is checked against it, and the file must start with the GGUF marker. An existing file is never overwritten. No key or cookie is sent.

## Other servers as models (`--upstream`)

```sh
mouli-serve serve --models /srv/models --keys keys \
  --upstream big=https://gpu-box.example.com/v1#llama-70b --upstream-key-file /etc/mouli-serve/upstream.key \
  --fallback big
```

`big` then appears in `/v1/models` next to the local models, and chats that ask for it are sent to
that OpenAI-compatible server (another MOULI machine with a GPU, a hosted service) and streamed
back; its token counts go against the caller's allowance. **Those chats leave this computer**, so
nothing like this is on unless you name a server; the server prints a line for each one at start.
Plain `http` is accepted only for loopback addresses (use `https` otherwise); the key is read from
a file so it does not appear in the process list. A server that fails three times in a row is left
alone for 30 seconds (one quick error instead of a long wait). `--fallback NAME` runs a chat on
upstream `NAME` when the local model fails before it has sent any text. Embeddings stay local.

## Running on a GPU

The default binary is static and runs on the CPU. A build with the `gpu` feature can run the whole model
on a Vulkan device instead (`wgpu`; Metal and DirectX also work in principle but were not tried):

```sh
cargo build --release -p mouli-serve --features gpu     # dynamic, needs the Vulkan loader and your GPU's driver
mouli-serve serve --models /var/lib/mouli-serve/models --keys /etc/mouli-serve/keys --gpu
```

At start the log says where each model runs ("llama1b runs on NVIDIA ..." or "runs on the CPU (the device
cannot run this model whole)"). Weights are copied to the device once; each `--slots` slot has its own key/value
cache there. What runs on the device: Llama and Qwen models whose matrices are Q4_K, Q6_K or Q8_0 (the usual
`Q4_K_M` and `Q8_0` files; `Q5_K_M`, `Q4_0` and others are not yet). Everything else stays on the CPU, and so do
embeddings (`/v1/embeddings`) and the greedy look-ahead, which only exist there. `--sandbox` works with it.

**Measured, honestly.** On a discrete NVIDIA GeForce RTX 3070 (8 GB, Vulkan through the NVIDIA driver) with
Qwen3-8B Q4_K_M (5.0 GB): about 19.5 ms per token (51 tokens/s) against 190 ms on that machine's CPU, about ten
times faster; the card reads its memory at about 350 GB/s (`examples/bench` in `mouli-gpu` prints both). A prompt
runs in batches of 64 tokens, at about 150 tokens/s there: a 1,092-token request took 6.2 s end to end (23 s
before batching). That is still far below what the card could do, so long prompts are the weak spot. On an
Intel UHD 620 laptop GPU, which shares memory with the CPU, Llama-3.2-1B Q4_K_M takes about 210 ms per token
against about 80 ms on its CPU, so there `--gpu` is slower and not worth turning on. The answers match the CPU's
closely (tests compare the logits of four model shapes on the device and on the CPU, including after a batched
prompt, and rewind, replay and prefill) but not bit for bit.

On a discrete GPU the server also reads each input vector as 8-bit blocks and adds up with the integer dot product, as llama.cpp does on CUDA; on an integrated GPU it uses plain floats (an Intel UHD 620 has no such instruction and was the same speed either way). `MOULI_GPU_INT8=1` or `0` forces it on or off (with `docker run`, `-e MOULI_GPU_INT8=1`). The answers differ from the float path by the rounding of the input, as the CPU's 8-bit path does. Prompt batches always use floats.

## Stages with no model file (`seed` and `--fetch-from`)

A machine that holds the model shares it: `mouli-serve seed --models DIR --pipeline-secret-file FILE --bind 0.0.0.0:8093`. A stage then needs nothing on disk:

```
mouli-serve stage --model NAME --layers 0-16 --stage-cache /var/lib/mouli-serve/stage \
  --fetch-from SEED1:8093,SEED2:8093 --pipeline-secret-file FILE --bind 0.0.0.0:8090
```

It downloads the model's header and only the tensors of its own layers (the last stage also gets the output tensors), in 1 MiB chunks checked against a SHA-256 list, from every seed at once. Chunks that are already there and correct are reused, so a stopped download resumes and a stage given more layers later fetches only the difference. The stage prints a root hash; `--weights-sha256 ROOT` on other stages makes them refuse any file that does not hash to it. The cache file has the model's full size but is sparse: do not point `serve` at it. A stage refuses layers that cannot fit in the machine's memory and says how much they need.

## One model on several machines (`stage` and `--pipeline`)

A model too big for one machine's memory can be split by layers. Each machine runs some of the layers; the machine that serves the API sends every token through them in order.

On each machine that holds layers (a 16-layer model split in two):

```
mouli-serve stage --models /srv/models --model llama --layers 0-8  --bind 10.0.0.2:8090 --pipeline-secret-file /etc/mouli/pipe.secret
mouli-serve stage --models /srv/models --model llama --layers 8-16 --bind 10.0.0.3:8090 --pipeline-secret-file /etc/mouli/pipe.secret
```

`--layers 0-8` means layers 0 to 7. The stages together must cover every layer once. A stage maps the model file, so layers it never runs are never read into its memory, and it keeps the keys and values only for its own layers.

On the machine that serves the API:

```
mouli-serve serve --models /srv/models --keys /etc/mouli/keys --pipeline 10.0.0.2:8090,10.0.0.3:8090 --pipeline-secret-file /etc/mouli/pipe.secret
```

It still needs the model file (for the vocabulary and the embedding table) but runs none of the layers. Everything else (keys, limits, tools, `--agent`) works as before. The startup log says `llama runs on pipeline`; if a stage cannot be reached, or serves a different model, the log says so and that model runs on this machine's CPU instead.

### Finding stages by themselves

Instead of listing addresses, start the stages with the same secret and let the API server find them: `serve --pipeline auto --pipeline-secret-file FILE`. Each stage listens for probes on UDP port 8091 (`--discover-port N` changes it, `--no-discover` turns it off). The API server broadcasts a probe when it opens a model and every stage on the same network that knows the secret answers with its address, model and layers. The probe is signed with the secret and a stage answers only a valid one, with an answer no bigger than the probe, so a stranger gets nothing and a probe cannot be used to flood someone else. The list is looked up again when it is more than ten seconds old, so a stage that is started or stopped is noticed by the next new conversation. `auto:8091,8092` probes several ports. Stages of different models can share the network: each model uses the stages that serve it. Broadcasts stay on the local network and are often blocked in cloud networks; there, list the addresses. `pipeline-check auto --pipeline-secret-file FILE` shows what is found.

Check it before and after you start: `mouli-serve pipeline-check 10.0.0.2:8090,10.0.0.3:8090 --pipeline-secret-file /etc/mouli/pipe.secret` asks each stage who it is, and says which layers are missing or served twice, which stage is down, and whether they serve the same model. It exits 0 only when the pipeline is complete. `serve` prints the same report when it starts.

What to know:

- **It does not make one request faster.** The stages work one after another and each token goes through the network to every stage, so it is slower than one machine that could hold the model. It is for models that do not fit. Several requests at once (`--slots`) keep the stages busier. A prompt goes in chunks of up to 64 tokens, so a long prompt costs a few round trips per stage, not one per token.
- **The traffic is encrypted and authenticated.** After a challenge-response on the shared secret, every message is sealed with ChaCha20-Poly1305, so the prompt-derived hidden states are not readable on the wire and a message cannot be altered, replayed or reordered. There is no forward secrecy: someone who has the secret and a recording can read it. Put the secret in a file of at least 16 characters readable only by the server's user, and change it when people or machines change. Still prefer a private network; a stage accepts connections from anyone who can reach its port and knows the secret.
- **A stage that goes away is replaced.** The API server keeps what each stage was sent (for contexts up to 256 MB of hidden states per stage). If a stage stops answering, it waits up to 30 seconds for the same stage to return or for another to serve the same layers (found by address list or by `auto`), replays what the old one had seen, and the reply goes on; the log says `stage ... was replaced`. If none returns, the request fails with a message naming the stage and its layers. A stage restarted between requests is handled the same way.
- **A stage can use a GPU.** `mouli-serve stage ... --gpu` (a build with `--features gpu`, see "Running on a GPU") runs that stage's layers on the device when it can run them (Llama and Qwen families in Q4_K, Q6_K or Q8_0), and says so in its log; otherwise it runs them on the CPU. Stages can differ: one machine with a GPU and one without work together. Only the layers a stage runs are put on its device, so a model larger than one card's memory can be spread over several. `serve --gpu` does not combine with `--pipeline`: the machine that serves the API runs no layers. Gemma 4 models cannot be split yet.
- Written from the layer arithmetic out and checked on one machine (two stages and a coordinator on loopback gave the same text as a single process, including a 319-token prompt, a stage taken away and brought back, and one stage on the integrated GPU with the other on the CPU, found by `auto`); not yet run across real machines.

## Will it fit? (`fit` and `/v1/fit`)

`mouli-serve fit MODEL.gguf|FOLDER [--ram-gb N] [--gpu-gb N] [--gpu-gbps N] [--context N] [--stream]` reads each model's header and prints where it would live (RAM, GPU or streamed from disk), how much memory it needs at the server's default 4096-token cache, and a ceiling on tokens per second worked out from this machine's measured memory speed. It tells you why when a model does not fit. `GET /v1/fit` (API key required) answers the same for the models the server serves, as JSON. The speed is a ceiling for planning, not a promise: real kernels reach part of it, and the measurement varies a little with what else the machine is doing.

## Backup and restore

What to keep: the key file, the `--state` folder (sessions, held approvals, jobs and the audit log) and the
`--files` folder. Models are not part of it; they can be pulled again.

```sh
sudo systemctl stop mouli-serve
sudo deploy/backup.sh /root/mouli-$(date +%F).tgz /var/lib/mouli-serve /etc/mouli-serve
sudo systemctl start mouli-serve
```

`backup.sh` refuses to run while a server answers at `ADDR` (default `127.0.0.1:8080`). That is on purpose:
the audit log is appended to as the server works, and a copy taken mid-write ends in a cut-off line, which the
server refuses to start on ("the last line is cut short"). If you back up from a disk snapshot instead, run it
with `FORCE=1` on the snapshot. The file holds key hashes and the audit log; it is written readable by you only.

To restore: stop the server, `sudo tar -xzpf mouli-DATE.tgz -C /`, start it. On the way up the server checks the
audit chain. If the log was changed or damaged it says where and does not start, so a bad restore cannot go
unnoticed. Tried end to end: a held delete approval survived a backup, wiping the folders and a restore, and was
then approved by the second person.

## Hostile input, load and soak

`crates/mouli-serve/tests/abuse.py PORT KEYFILE MODEL` sends 26 kinds of bad request to a running server
(binary garbage, 200 KB headers, 5000 headers, a 10 GB `Content-Length`, repeated and negative lengths, chunked
bodies, JSON nested 100 000 deep, huge numbers, a 3 MB message, an oversized prompt, 60 idle connections, a
client trickling bytes) and checks that each gets an error or a closed connection and that `/health` still
answers afterwards. `load.py PORT KEYFILE CLIENTS SECONDS MODEL` runs steady chat load and prints status codes,
tokens per second and latency. Both need only Python 3.

## HTTPS

The server speaks plain HTTP on a loopback address on purpose. A TLS server written inside it would be new,
unaudited code facing the internet, and Caddy, nginx or a cloud load balancer already do this well (Caddy gets and
renews a certificate by itself: see `Caddyfile.example`). Keep `--bind 127.0.0.1:8080` and let the proxy take
`:443`. A request must arrive within 30 seconds however slowly it is sent, and the server keeps at most
`--max-connections` (default 128) open; the proxy adds its own limits in front of both.
