# MOULI

**A model server and AI operating system in Rust, with its own inference engine.** Run GGUF models on a laptop,
a GPU-less VPS or a rented GPU machine; every agent action goes through one governed interface (roles, approvals
by a second person, a signed audit chain).

[![CI](https://github.com/one2aiideations/MOULI/actions/workflows/rust.yml/badge.svg)](https://github.com/one2aiideations/MOULI/actions)

## Why look at it

- **Its own engine, no llama.cpp in the server.** `mouli-llm` reads GGUF itself (Llama 3, Gemma 4; Q2_K to Q8_0,
  IQ4_NL, IQ4_XS, MXFP4, F16, BF16) with AVX2 integer kernels.
- **Uses less memory.** Llama-3.2-1B Q4_K_M with a 4096-token context: 911 MiB resident against 1513 MiB for llama.cpp on the same laptop (`bench/`).
- **Fits any model to the machine.** A memory planner places each layer on the GPU, in RAM, or streams it from disk,
  and refuses with a reason rather than crashing. It also gives a ceiling on tokens per second from the machine's
  measured memory speed. `mouli-serve fit MODEL` answers "will it run here, and how fast?" before you load anything;
  a running server answers the same at `GET /v1/fit`.
- **GPU through Vulkan, not CUDA.** `mouli-gpu` (wgpu) runs on Intel, AMD and NVIDIA cards; the CPU path stays
  first-class for servers without one.
- **A server you can put on the internet.** OpenAI-style `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings` with streaming, hashed API keys
  with tenant/user/role that can expire or be revoked without a restart, per-minute rate limits and a daily
  token allowance per key, a fair queue with 503 when busy, `/metrics`, a request log that never contains
  message text, a prefix cache that keeps conversations fast, scheduled jobs, state that survives restarts, an
  agent loop guard, and a `web.fetch` tool that is off until you list the hosts a tenant may read. The official
  OpenAI Python client works against it (`crates/mouli-serve/tests/openai_compat.py`), including `stop`, function
  calling and a JSON mode that constrains decoding so the answer is always a valid JSON object. Runnable
  examples: `examples/`.

## Honest status

Early development; nothing here is production-ready. The engine is **slower than llama.cpp**: on the same laptop
(i5-8350U, 8 threads, Llama-3.2-1B Q4_K_M, `bench/run.py`) generation runs at about 9.9 tokens/s against 14.3, and a
476-token prompt takes about 13.7 s against 8.5 s. The GPU path is correct but not yet fast (about 2.5 s per token on an
integrated GPU). Closing both is the main work. The desktop, the applications and the screens below are tested in
software only and are not yet part of the boot image, which still runs `moulid`'s own console with llama.cpp
(`os/README.md`).

## Try it

With Docker (builds a 1.2 MB static server into an empty image, runs as a non-root user):

```
docker build -t mouli-serve .
mkdir -p models data && cp /path/to/model.gguf models/
docker run --rm --user "$(id -u)" -v "$PWD/data:/data" mouli-serve keygen me /data/keys.txt --tenant acme --user me --role user   # shows the key once
docker compose up                                                                                                                  # serves on 127.0.0.1:8080
```

Or from source:

```
cargo build --release -p mouli-serve
mouli-serve keygen me keys.txt --tenant acme --user me --role user   # shows the key once
mouli-serve pull OWNER/REPO/FILE.gguf --models ./models             # download a model (Hugging Face or any https address)
mouli-serve fit ./models/model.gguf                                  # will it fit? how fast?
mouli-serve serve --models ./models --keys keys.txt                  # a folder of .gguf files
mouli-serve serve --models ./models --no-auth                        # just trying it: no key, this computer only
```

Open `http://127.0.0.1:8080/` for a built-in chat page (paste the key; answers stream in). Server options, the queue, `/metrics`, agents and `web.fetch`: `crates/mouli-serve/deploy/README.md`.

## Operating system and hardware

| Crate | Purpose |
|---|---|
| `moulid` | Init (PID 1), console, networking, Wi-Fi, persistence, inference-server supervisor |
| `mouli-utility` | The system-related functions in one crate: network, Wi-Fi and Bluetooth, time (dates, network time), hardware probe and run plan, `/proc` parsers, filesystem labels and partition tables, power off and restart, terminal prompts |
| `mouli-update` | Signed OS updates, A/B slots, boot counting and rollback |
| `mouli-sdv` | Experimental software-defined-vehicle development environment (not safety-certified) |

## Models and inference

| Crate | Purpose |
|---|---|
| `mouli-llm` | The model engine in one crate: GGUF reader and writer (`gguf`), dequantisation (`quant`), tokenizer, tensors, weight storage with cache, expert store and block sources (`weights`), CPU kernels and the forward pass, the theory layer (`theory`: robust score, gap law, calibration, cascade, TIES merge), weight analysis (`compress`) and selective-loading plans (`sparse`: hot expert sets, neuron slicing, memory tiers) |
| `mouli-hosted` | Hosted-model chat client (streaming) over MOULI's own HTTPS |
| `mouli-http`, `mouli-tls`, `mouli-pki`, `mouli-crypto` | Own HTTP/1.1 client, TLS 1.3 client, X.509 verification, crypto primitives |

## Governed interface and applications

| Crate | Purpose |
|---|---|
| `mouli-interface` | The governed workspace: sessions, intents, policy, approvals, data washing, routing, audit |
| `mouli-apps` | Sheet, Studio, CRM and Code as governed capabilities |
| `mouli-studio-suite` | The creator suite: word, spreadsheet, charts, presentation, PDF, image, database. Its workbook and document are what the Sheet and Studio applications edit. |
| `mouli-code` | Unified-diff engine, patch policy, atomic apply and exact rollback |
| `mouli-project` | Project management: tasks, dependencies, critical path, kanban. The model and schedule need only serde; the server, SQLite and assistant call are the `server` feature. The OS Project application (`mouli-apps`) uses the core. |
| `mouli-mail`, `mouli-web` | Mail server, browser agent layer |
| `mouli-business` | Business in one crate, one feature each: `crm` (leads, pipeline with approvals, cases, renewals, consent), `ops` (the ERP engine: sales, procurement, inventory, manufacturing, HR, projects), `biz` (local-first CRM/ERP monolith), `service` (agentic HTTP service). Commands `mouli-ops`, `mouli-biz`, `mouli-business`. |
| `mouli-data` | Data application |
| `mouli-utility` | System functions: network, Wi-Fi, time, hardware, disks, power, and the read-only `inventory` (processes, disks, network, health report) that replaced `mouli-system` |

## Screens and desktop

| Crate | Purpose |
|---|---|
| `mouli-screen` | Screens as dependency-free state machines: chat, models, approvals, audit, security, review, sheet, studio, code editor |
| `mouli-desk` | Classic desktop (windows, menu bar, icons, pointer) drawn in software |
| `mouli-device` | Controller joining the screens to the governed workspace |
| `mouli-shell` | Runs the screens on a Linux framebuffer and keyboard |
| `mouli-player` | Video and YouTube player: safe address parsing, queue, hands-free Shorts autoplay, player state machine, mpv control, local bridge to YouTube's own player; has a screen (F10) but no decoder, browser engine or sound output in the image yet |

## Agents, memory and research

| Crate | Purpose |
|---|---|
| `mouli-agentic` | Everything about agents in one crate: object model and event bus (`kernel`), local retrieval, knowledge graph and ontology (`memory`), agent-memory primitives (`agentmem`), cognitive primitives (`cognition`), multi-agent control plane (`orchestra`), scheduled jobs (`jobs`), the agent loop (`runtime`) sibling-system adapters and the AI data graph (`graph`: conversations, messages, models, files, tool calls and approvals as typed, timed nodes and edges, saved as an append-only log) |
| `mouli-systems` | The platform services in one crate: model gateway (`gateway`), identity (`identity`, `auth`), security (`security`, `gate`), scheduler (`sched`), system state (`store`), integrations (`topstar`, `comms`, `mesh`), monitoring (`monitor`), billing (`billing`), bring-your-own-key vault (`keys`), data washing with GDPR and DPDP profiles (`wash`) and privacy duties (`privacy`) |
| `mouli-forge`, `mouli-neuro` | Versioned agent manifests, spiking runtime |
| `mouli-lab` | Aetheron research harness with gradient checks (no real-data results yet) |

## Product specifications (no code yet)

`specs/` holds 19 specification folders (architecture, chemistry, cloud, commerce, compliance, connect, drug,
edu, finance, health, insure, intelligence, legal, logistics, master-prompts, materials, quantum, solver, work).
They are plans, not crates, and are not built.

## Build and test

```
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
os/build.sh        # the boot image (needs Buildroot and the musl target; see os/README.md)
```

## Licence

MOULI is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE). You may use, study and
change it freely. If you distribute it, sell it, or let others use a modified version over a network (for example
as a hosted service), you must offer them the complete source of your version under the same licence.

**Commercial licence.** If you want to sell or host MOULI without publishing your changes, a commercial licence is
available: open an issue titled "Commercial licence" in this repository. Contributions are accepted on the terms
in [CONTRIBUTING.md](CONTRIBUTING.md), which is what allows the project to offer such licences.

The boot image bundles other software under its own licences (`os/release/LICENSE.txt`).
