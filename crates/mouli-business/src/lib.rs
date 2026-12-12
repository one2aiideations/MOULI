//! MOULI-BUSINESS: everything about running a business, in one crate, one feature per part.
//!
//! | Module | Feature | What it is |
//! |---|---|---|
//! | [`crm`] | `crm` | CRM domain core: leads, accounts, contacts, a governed pipeline with approvals, cases with SLAs, renewals, consent, timeline. Pure library; this is the only part the OS image links (through `mouli-apps`). |
//! | [`ops`] | `ops` | Operations engine on SQLite: sales, procurement, inventory, manufacturing, HR and payroll, projects and service, with a tenant-scoped schema, a hash-chained audit log and an HTTP API. Command: `mouli-ops`. |
//! | [`biz`] | `biz` | The local-first CRM/ERP monolith: ledger, approvals, knowledge search, a small decision model, encrypted sync with private peers. Command: `mouli-biz`. |
//! | [`service`] | `service` | The agentic business HTTP service (axum). Command: `mouli-business`. |
//!
//! The ERP specification lives in `docs/ERP-SPEC.md`; `ops` is the part of it that exists. `ops` and
//! `biz` overlap (both keep sales and stock records), and have not been reconciled: they were
//! merged here unchanged, with their tests.
//!
//! Default features turn everything on so the workspace builds and tests all of it; the OS image
//! depends on this crate with `default-features = false, features = ["crm"]`.
#![recursion_limit = "1024"]

#[cfg(feature = "biz")]
pub mod biz;
#[cfg(feature = "crm")]
pub mod crm;
#[cfg(feature = "ops")]
pub mod ops;
#[cfg(feature = "service")]
pub mod service;
