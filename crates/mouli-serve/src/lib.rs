//! MOULI Server: a headless model server with an OpenAI-compatible HTTP API.
//!
//! - [`http`]: the HTTP/1.1 server side, with hard limits.
//! - [`auth`]: API keys, stored only as hashes.
//! - [`api`]: routes, validation, rate limits, streaming; works with any [`api::Backend`].
//! - [`agent`]: the governed gateway behind HTTP, as the person each key stands for.
//! - [`mcp`]: the same governed tools over the Model Context Protocol, at `POST /mcp`.
//! - [`store`]: the agent's saved state (sessions, owners, approvals, audit chain).
//! - [`tools`]: what the agent can call (a per-tenant file store).
//! - [`engine`]: the real backend, `mouli-llm` over a folder of GGUF models.
//!
//! This serves plain HTTP. For the internet, put it behind a TLS proxy (Caddy, nginx) or bind it
//! to a private address; `mouli-tls` has no server side yet.
#![forbid(unsafe_code)]

pub mod agent;
pub mod api;
pub mod archive;
pub mod auth;
pub mod batch;
pub mod browser;
pub mod compat;
pub mod config;
pub mod dist;
pub mod engine;
pub mod fit;
pub mod gate;
pub mod guard;
pub mod health;
pub mod http;
pub mod jobs;
pub mod jsonmode;
pub mod mcp;
pub mod metrics;
pub mod pull;
pub mod store;
pub mod tools;
pub mod ui;
pub mod upstream;
pub mod usage;
pub mod vault;
pub mod web;
pub mod weights;
