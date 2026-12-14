# Architecture in one page

```
client (OpenAI SDK, curl, your app)
        |  HTTP (put TLS in front)
   mouli-serve ---------------- keys, tenants, rate limits, fair queue, /metrics, /v1/fit
        |            \
        |             agents: sessions, tools (files, web.fetch), approvals, audit chain, jobs
        |                         |  (mouli-interface, mouli-systems, mouli-agentic)
   engine thread per model (prefix cache keeps conversations fast)
        |
   mouli-llm ------ GGUF reader, tokenizer, quantised kernels (AVX2), memory planner, Backend trait
        |                                                          |
   CPU (default)                                     mouli-gpu (wgpu: Vulkan, Metal, DX12), optional
```

## Where to look

| You want to | Look at |
|---|---|
| Load a model, run a forward pass | `crates/mouli-llm` (`Model::open`, `Session`) |
| Know if a model fits a machine | `mouli_llm::plan`, `mouli-serve fit`, `GET /v1/fit` |
| Add a weight format | `GgmlType` and `quant` in `mouli-llm` (block layout, then a test that builds a block by hand) |
| Run products on a GPU | `mouli-gpu` implements `mouli_llm::backend::Backend` |
| Change the HTTP API | `crates/mouli-serve/src/api.rs` |
| Add an agent tool | implement `Application` (see `crates/mouli-serve/src/tools.rs`) and register it in `main.rs` |
| Understand approvals and audit | `crates/mouli-interface` |
| Measure speed | `bench/` |

## Principles

- The server crate has no `unsafe`; the engine confines it to one kernel module that is entered only after the CPU
  is checked.
- Anything an agent can do goes through the governed interface, not around it.
- A claim in the README has a number and a way to reproduce it.
- Ideas may come from other projects; code is written here.

The OS image (`os/`, `crates/moulid`) and the desktop screens are a separate, earlier track; see `os/README.md`
and `docs/MOULI_OS_ARCHITECTURE.md`.
