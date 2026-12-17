# Changelog

MOULI has no tagged release yet; this lists what is on `main`, newest first, grouped by area.
Numbers in brackets are pull requests.

## Unreleased

### Studio suite
- A Project screen (F18): tasks listed under their kanban column with the critical path starred, a line to add a task (`+ name` makes a project), Up/Down to choose, Left/Right to move a task between columns, PgUp/PgDn to change project. Every change goes through the governed `project.*` capabilities. Like Sheet, Studio and Player it is in the code but moved out of this desktop version.
- Projects are kept with the other application data: `project.json` is saved atomically beside `sheet.mouli` and `document.docx`, loaded back with checks (too large, a dependency into another project, or a loop of dependencies is refused and nothing is half-loaded), and the device saves it when it changes. The Project application is part of `register`, and the Catalog's Project entry owns `project.*`.
- Project is wired into the OS: `mouli-apps` has a Project application (`project.add`, `project.task.add/list/move/depend`, `project.board`, `project.schedule`, `project.progress`) behind the governed gate. `mouli-project` drops `uuid` and `chrono` and puts axum, reqwest, rusqlite and tokio behind a default `server` feature, so the OS uses a serde-only core. Ids are now 16 hex digits that differ from the first digits.
- The suite no longer carries its own governance: its approval, audit, capability, identity, undo, graph, agent and model-chat modules are archived (outside the repo) and the OS owns that through `mouli-interface`. The suite's chat panel is managed from the OS: `mouli_apps::suite_chat` decides what Ask (read), Edit (read and write) and Agent (all, consequential calls held for approval) may call, and runs every call through the workspace gate.
- `mouli-system` (an egui inventory app) is folded into `mouli-utility::inventory`: processes, disks, network counters and a JSON health report, read-only, from `/proc`, with no graphics, chrono or serde dependency. The crate is removed.
- The Sheet and Studio applications (`mouli-apps`, `mouli-device`) now edit the suite's workbook and document. Documents are saved as `document.docx`; an empty document is no file. `mouli-sheet` and `mouli-studio` are removed, their work lives in the suite.
- The spreadsheet formula engine now handles ranges (`SUM(A1:A3)`), `&`, `%`, `^`, text comparison, `IFERROR`, `AND`/`OR`/`NOT`, `LEN`, `UPPER`/`LOWER`, `SQRT`, `PMT`, `CONCAT`/`TEXTJOIN` and reads other sheets (`Budget!A1`, `'My Sheet'!A1:B2`). It is the `mouli-sheet` engine moved in, so that crate can go.
- The workbook keeps what was typed (`raw`, `set_input`), has named ranges that formulas can use (`SUM(rates)`) and an active sheet, so the OS apps can move over from `mouli-sheet`.

### Server (`mouli-serve`)
- A model can be split across machines by layers (pipeline parallelism). `mouli-serve stage --model NAME --layers A-B` runs some layers and `serve --pipeline ADDR,ADDR --pipeline-secret-file FILE` sends each token's hidden state through them. After a challenge-response on a shared secret every message is sealed with ChaCha20-Poly1305 (readable by no one on the wire, and not alterable, replayable or reorderable); prompts go in chunks of up to 64 tokens (`Decoder::advance_many`); `mouli-serve pipeline-check` reports which stages are up, which layers are missing and whether the stages agree on the model, and `serve` prints the same at start; a stage that goes away is replaced (the same one restarted, or another serving the same layers) and brought up to date from what it had been sent, so the reply goes on; if none comes back in 30 seconds the request fails naming the stage. `Session::run_stage` in `mouli-llm` runs a range of layers and gives the same logits as the whole network (tested, including rewinding). Checked with two stages and a coordinator on one machine (same text as one process on 60 tokens and on a 319-token prompt; also with one stage on the integrated GPU and one on the CPU, found by `--pipeline auto`); not yet across real machines. A stage can run its layers on a GPU (`stage --gpu`; the same Vulkan decoder, now for a range of layers with `Backend::stage_decoder`), and stages can be found on the local network (`--pipeline auto`): an authenticated UDP probe that only stages with the same secret answer, with an answer no bigger than the probe.
- A forced function call (`tool_choice` naming a function) is rescued when a small model writes the wrapper badly but the arguments whole: the first complete JSON object that is not a wrapper is used as the arguments. Checked on Llama-3.2-1B with `tests/tools_check.py` (calls, forced call, answer from the tool result, `tool_choice: none`); before this the forced call came back as plain text.
- Models can be added, removed or replaced while the server runs. The folder is read again for every model list and every request, so a new `.gguf` file shows up in `/v1/models` at once. If the loaded model's file is replaced (its size or modified time changes), the next request loads the new file; a removed model is refused as unknown. Copy a file in under another name and rename it into place, so a half-copied file is never read.
- `deploy/backup.sh` backs up keys, state and files (it refuses while the server runs, because a copy of the audit log taken mid-write will not start); the deploy README says how to restore, and the restore was tried end to end. `tests/abuse.py` (26 hostile-input cases) and `tests/load.py` are in the repo; the README explains why TLS stays in a proxy.
- A whole request must arrive within 30 s however slowly it is sent (before, only each read had a timeout, so a client sending a byte every few seconds could hold a connection for ever). The limit ends when the server starts its answer, so a long model reply is not cut. The connection cap is now 128 (was 32, which 32 idle sockets could fill) and can be set with `--max-connections`.
- `--gpu` (build with `--features gpu`): the whole model on a Vulkan device. `mouli-gpu` now keeps weights and the key/value cache on the device and runs a token as one submission (RMSNorm, projections, biases, per-head norms, RoPE, cache write, attention, SwiGLU, output head); Llama and Qwen models in Q4_K, Q6_K or Q8_0, anything else stays on the CPU. The matrix kernels read 32-bit words and four-wide pieces of the input and answer four rows per pass (860 to 213 ms per token on an Intel UHD 620, where the CPU takes about 80 ms: slower there, unmeasured on a discrete GPU). `mouli-llm` gains the `Decoder`/`DevicePlan` interface, `Session::new_cpu` and `Session::on_device`. Tests compare device and CPU logits for Llama, Qwen2 (biases), Qwen3 (query/key norm) and partial RoPE, and rewind, replay and prefill; breaking the RoPE sign or the softmax scale in the shader fails them.
- Every response carries `X-Request-Id` (a plain one from the client is kept) and the `--log` line has the same `id`, so a client's error can be found in the log.
- `mouli-gpu` can read each input vector as 8-bit blocks and add up with the integer dot product (WGSL `dot4I8Packed`; Q4_K, Q6_K and Q8_0 kernels written for it, in `int8.wgsl` and `quant.wgsl`). It is on by default for discrete GPUs, where the hardware has the instruction, and off for integrated ones; `MOULI_GPU_INT8=1` or `0` overrides, and `Gpu::with_int8` sets it in code. Needs `wgpu` 26 (was 22.1; the first release whose shader front-end has the builtin). On the Intel UHD 620 (no hardware dot product) it makes no difference: 188 ms per token with floats, 198 with 8-bit input; the real Llama 3.2 1B gives the same text either way. Its speed on a discrete card is not measured yet.
- `mouli-mesh` (new crate, `mouli-meshd` program): what each machine can do and how to split a model across machines. `profile` reads memory, GPUs (sysfs, `nvidia-smi`) and measures memory bandwidth and GFLOPS; `run` announces the machine as signed UDP datagrams (shared secret, HMAC-SHA-256) and `plan --layers N --layer-mb MB` hears the others and prints the `stage` and `--pipeline` commands. The planner splits layers in proportion to speed, capped by each machine's memory, and keeps a model on one machine when a split would not make tokens faster (a round trip per hop is counted). Unit tests cover the split (proportions, caps, every layer once), the choice of one machine or several, the signed announcements (wrong secret, bent bytes) and the table; run on one machine, `run` and `plan` find it. Not measured: a GPU's own bandwidth, real machines on a network.
- A stage can start with no model file: `mouli-serve seed --models DIR` shares model files, and `mouli-serve stage --fetch-from ADDR,ADDR --stage-cache DIR --layers A-B` fetches the header and the tensors of its own layers (the output tensors for the last stage) in 1 MiB chunks, each checked against a SHA-256 list, from all seeds at once, into a sparse file of the model's full size; correct chunks already there are reused, so a stopped download resumes and a new layer range adds only what is missing. `--weights-sha256 ROOT` (printed by the stage and the seed) refuses any file whose list hashes differently. Traffic uses the pipeline's encrypted channel. Tested: unit tests for the chunk fetch, repair of a damaged chunk, wrong secret, wrong pin and a lying chunk list; on real Llama 3.2 1B two stages fetched 291 MB and 493 MB of the 771 MB file and gave the same text as a single server. A stage now also refuses layers that cannot fit in the machine's memory (weights plus a full key/value cache) with a message saying so, and warns when they do not fit in what is free.
- `deploy/make-release.sh` packs a built binary with its docs, unit file, example config, licence and `SHA256SUMS` into a tarball with its own checksum (the same bytes each time). `SECURITY.md` now says what the server does today (key expiry, revocation and model limits, the sandbox, the egress log, the secrets vault) and what is not done (TLS in the server, fuzzing, GPU).
- `fit` (the command and `/v1/fit`) counts the extra cache each `--slots` slot keeps, so a model that fits with one slot but not with eight is no longer reported as fitting; a refusal says how many slots it was for.
- `serve --config FILE` reads the options from a file (`name = value` lines; the command line wins), and `config-check FILE` checks one and names the line of a mistake. A test keeps the file's option list in step with the flags the server reads.
- Keys can be limited to some models (`keygen --models a,b`): the others are hidden from that key's model list and refused with `403`. `mouli-serve list KEYFILE` shows who has a key, its models and its expiry, never a key or hash.
- `docs/openapi.yaml`: an OpenAPI 3.0 description of the HTTP API. A test fails when it, `docs/API.md` and the server's routes list different calls, or when a reference in the file points at nothing.
- OpenAI-style API: chat completions with streaming, stop sequences, function calling, JSON mode,
  content parts, usage in streams, `GET /v1/models/{id}` (#102, #104), plain `POST /v1/completions` (#111).
- Governed access: hashed API keys that expire and can be revoked without a restart, a daily token
  allowance with `GET /v1/usage`, a request log, an agent loop guard (#96); `--no-auth` for a
  loopback-only trial run (#107).
- Memory planning before a model loads, `--stream` for models bigger than RAM (#76), `fit` command
  and `GET /v1/fit` (#97), a fair queue with 503 when busy and `/metrics` (#82).
- `pull` downloads a model, resuming and checking it (#103); `web.fetch` tool, off by default (#85).
- A built-in chat page at `/` (#105), `--help` and `--version` (#118), `healthcheck` and a Docker
  `HEALTHCHECK` (#117), a polite stop on SIGTERM/SIGINT (#113).
- `--slots N`: answer several requests at once, decoded together in one pass over the weights (15.6 vs 10.1 tokens/s in all for four at once on a laptop), identical answers; a 16-bit key/value cache (#133) and `POST /v1/embeddings` (#124).
- `browser.*` tools (open, read, click, fill, back): a web page as numbered data items, not a window. It goes through the `web.fetch` client (host list, public addresses, redirects re-checked), runs no script, and marks every view as data, not instructions.
- `--secrets FILE`: secrets the agent uses by name (`browser.fill secret=NAME`) without seeing them: tied to hosts, sent only in POST forms through `browser.send` (needs a second person's approval), removed from what pages echo back. The vault file must be `chmod 600`.
- `--egress-log FILE`: one line for every outbound web request (time, tenant, method, host, result), refusals included, never the path or body.
- `DELETE /v1/agent/sessions/{id}` closes a session (sessions used to stay until restart), and a person may have 32 open at once.
- `POST /mcp`: the governed tools over the Model Context Protocol (new crate `mouli-mcp`, written from the public spec). Any MCP client lists and calls the same tools under the same roles, approvals and audit; the gateway gained `tools` and `call` operations.
- `--sandbox` (new crate `mouli-sandbox`, Landlock): after start the server can write only in `--files` and `--state`.
- `--upstream` and `--fallback`: other OpenAI-style servers as models, with a circuit breaker (#129);
  `--cors-origin` for web pages (#125).
- A 1.2 MB static Docker image with a compose file (#90); examples for curl, Python and Node (#106).

### Engine (`mouli-llm`, `mouli-gpu`)
- Own GGUF engine with AVX2 integer kernels; Q2_K to Q6_K, IQ4_NL, IQ4_XS and MXFP4 weights
  (#78, #84); faster decode (#77, #99) and prefill (#93).
- A backend trait for weight-matrix products and a wgpu backend for Vulkan, Metal and DX12 (#80, #81).
- A memory planner that places a model across GPU, RAM and disk (#75).
- Guessing ahead from the text itself for greedy answers (#120); a worker-thread pool, row blocks
  and a branch-free half-to-float (#124): decode 8.6 -> 9.9 tokens/s and a 476-token prompt
  16 s -> 13.7 s on the benchmark laptop.
- `POST /v1/embeddings` (#124).

### Userland (`mouli-coreutils`, `mouli-init`)
- About eighty everyday commands (tar, gzip, kill, df, mount among them) in one small safe-Rust program, and a service supervisor (#98,
  #110, #114, #119, #121, #126-#128, #130).

### OS image
- The image ships `mouli-serve` and `mouli-core` (#101); `mouli.engine=mouli` on the kernel command
  line starts MOULI's own server instead of llama.cpp (#109).

### Project
- Licence AGPL-3.0-or-later with commercial licences (#88); security policy, architecture
  one-pager, issue and pull request templates (#95, #112); ARM test job (#108);
  benchmark harness and first measured numbers (#92, #100).
