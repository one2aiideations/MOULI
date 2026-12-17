# Crate map

Generated from `cargo metadata`: each MOULI crate, what it is, and the MOULI crates it uses.

55 crates.

| crate | what it is | uses |
|---|---|---|
| mouli-adapters | MOULI adapters to sibling systems (TOPSTAR first) | - |
| mouli-agentmem | Agent-memory primitives (provenance, consolidation, decay, access control, audit journal, snapshot codec, replication log/merge/anti-entropy/repair/sc | - |
| mouli-agents | MOULI scheduled agents: schedules, due queue, runner and tamper-evident audit log | - |
| mouli-auth | MOULI-AUTH / MOULIONE core: tenants, org hierarchy, principals, deny-by-default policy, maker-checker approvals and signed short-lived authorization e | mouli-interface |
| mouli-biz | MOULI-BUSINESS monolith: local-first CRM/ERP core with a hash-chained audit log, a small decision model, finance ledger and a private peer network | - |
| mouli-business | Unified MOULI agentic business operating system | - |
| mouli-code | MOULI-CODE core: a real unified-diff engine (parse, strict apply, reverse, generate), patch quality policy, patch minimisation and run budgets for AI  | - |
| mouli-cognition | MOULI cognitive primitives: hypervectors, spiking net, active inference, causal graph, memory, workspace | - |
| mouli-comms | MOULI native communication: end-to-end encrypted messages, ordered conversations, call signalling | - |
| mouli-compress | MOULI weight analysis and compression planning: entropy, outliers, quantisation error, pruning threshold, low-rank error (from the 55D research engine | - |
| mouli-core | MOULI object model: kernel objects, capability registry, cognitive engine and agent lifecycle | - |
| mouli-crm | MOULI-CRM domain core: leads, accounts, contacts, governed pipeline with approvals, cases with SLAs, renewals and account health, consent, timeline, a | mouli-auth, mouli-interface |
| mouli-crypto | MOULI's own cryptographic primitives for the TLS client: HMAC and HKDF over SHA-256, ChaCha20-Poly1305, X25519 | - |
| mouli-data | Local-first unified data authority for the MOULI operating system | - |
| mouli-device | MOULI-DEVICE: the controller that connects the on-device screens to the governed workspace (policy, approvals, audit chain) and to code review/apply | mouli-code, mouli-interface, mouli-screen |
| mouli-engine | MOULI inference engine: CPU reference kernels for transformer inference | - |
| mouli-forge | MOULI agent forge: immutable versioned agent manifests, bounded candidate generation, deterministic evaluation (normalised from AgentBox) | - |
| mouli-gate | MOULI permission gate for AI-initiated actions | - |
| mouli-gateway | MOULI gateway: newline-delimited JSON protocol over a local Unix socket that lets any application or agent use the governed interface workspace, with  | mouli-interface |
| mouli-gguf | GGUF model file reader and writer | - |
| mouli-hosted | Hosted-model chat client (OpenAI-compatible, streaming) over MOULI's own HTTPS, with API key storage | mouli-gateway, mouli-http, mouli-pki |
| mouli-http | MOULI's own HTTP/1.1 client with streaming bodies, over plain loopback TCP or its own TLS | mouli-pki, mouli-tls |
| mouli-hw | MOULI hardware probe and run plan (Rust port of userspace/moulid/mouli_hw.c) | - |
| mouli-identity | MOULI identity layer: DID registry, signed semantic frames, human-presence friction, I/O gates | - |
| mouli-interface | MOULI main interface: governed conversation workspace shared by all applications (sessions, intents, artifacts, approvals, policy, data washing, model | - |
| mouli-lab | MOULI-LAB: a standard-library-only research harness for the Aetheron dendritic model: gradient-checked layers, MLP/EWC baselines, a Split-MNIST contin | - |
| mouli-llm | MOULI CPU forward pass for llama-family GGUF models (RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache, sampler) | mouli-engine, mouli-gguf, mouli-quant |
| mouli-mail | MOULI-MAIL: AI-native mail server (SMTP submission, minimal IMAP, HTTP API) | mouli-web |
| mouli-memory | MOULI local memory: BM25 and vector retrieval, knowledge graph with spreading activation, rank fusion | - |
| mouli-mesh | MOULI device mesh: node health, fault-tolerant task dispatch, chunked file sync with version vectors | - |
| mouli-model | MOULI model index, manifest, bounded tensor reads and tiered MoE expert store | mouli-tensor |
| mouli-neuro | MOULI event-driven spiking runtime: CPU-friendly sparse compute with local learning | - |
| mouli-ops | MOULI-BUSINESS operations engine: sales, procurement, inventory, manufacturing, HR, projects and service | - |
| mouli-orchestra | MOULI multi-agent orchestration: registry, routing, consensus, governance, resilience, gated self-repair | - |
| mouli-pki | MOULI's own certificate handling for the TLS client: DER, X.509, RSA and ECDSA signature verification, chain and hostname checks | mouli-crypto |
| mouli-project | MOULI-PROJECT: local-first project management (tasks, dependencies, critical path, kanban, REST API, optional desktop UI) | - |
| mouli-quant | MOULI dequantisation of GGUF tensor blocks (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K) to f32 | mouli-gguf |
| mouli-runtime | MOULI agent runtime loop: sensors, cognition, model step, tools, gated actions | mouli-cognition, mouli-engine |
| mouli-sched | MOULI heterogeneous compute placement with thermal-aware migration (CPU, iGPU, dGPU, NPU) | - |
| mouli-screen | MOULI-SCREEN: the on-device screens (chat, models, approvals, audit, security, code review) as dependency-free Rust state machines drawn into a charac | - |
| mouli-sdv | MOULI-SDV: AI-native software development environment for vehicles: vehicle-OS building blocks, simulators and test models to develop and verify again | - |
| mouli-security | MOULI-SECURITY core: rule trees, anomaly detectors, risk scoring, case state machine and tamper-evident evidence | - |
| mouli-sheet | MOULI-SHEET: spreadsheet core (cells, formulas, dependency-ordered recalculation) | - |
| mouli-shell | MOULI-SHELL: runs the mouli-screen interface on a Linux framebuffer and keyboard (framebuffer writer, console takeover, raw keyboard input, event loop | mouli-screen |
| mouli-store | MOULI system state store: in-memory key-value map with checksummed append-only log and compaction | - |
| mouli-studio | MOULI-STUDIO: one creative/office application (documents, spreadsheets via mouli-sheet, and fail-closed engine stubs) | mouli-sheet |
| mouli-system | MOULI-SYSTEM — AI-native universal operating-system control centre | - |
| mouli-tensor | MOULI tensor layout, views and bump arena | - |
| mouli-theory | MOULI theory layer: robust score S, gap law, calibration, cascade planning, TIES merging | - |
| mouli-tls | MOULI's own TLS 1.3 client (ChaCha20-Poly1305, X25519) with certificate and host verification | mouli-crypto, mouli-pki |
| mouli-tokenizer | MOULI tokenizers built from GGUF metadata: SentencePiece-style (llama) and byte-level BPE (gpt2) | mouli-gguf |
| mouli-topstar | TOPSTAR core domain model for MOULI: capabilities, responsibility, devices, protocol, sessions, execution records, journal, audit (from topstar-core) | - |
| mouli-update | MOULI OS update system: signed manifests, A/B slots, boot counting and rollback | - |
| mouli-web | MOULI browser agent layer: readable text, page intents, consent-gated actions, rate limits | - |
| moulid | MOULI init (PID 1) and AI service supervisor | mouli-gguf, mouli-hosted, mouli-http, mouli-hw, mouli-interface, mouli-pki |

## Design-only directories (no code yet)

These folders under `crates/` hold a README and a design document and are not Cargo packages:
mouli-architecture, mouli-cloud, mouli-commerce, mouli-connect, mouli-edu, mouli-erp,
mouli-finance, mouli-health, mouli-insure, mouli-intelligence, mouli-legal, mouli-logistics,
mouli-master-prompts, mouli-work.
- mouli-studio-suite (brought in 2026-11-26, branch studio-suite): the 13k-line ChatGPT Studio as lib+bin; 175 tests; clippy clean under workspace lints; NOT the same as crates/mouli-studio (small model used by mouli-apps/device office feature). Lint fixes were mechanical; too_many_arguments allowed on 2 fns. Deps: miniz_oxide, png 0.17, jpeg-decoder, jpeg-encoder. ODT export refused.
