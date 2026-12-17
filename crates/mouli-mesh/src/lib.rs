//! What each machine can do ([`profile`]) and how to split a model across machines to match
//! ([`schedule`]). The `mouli-meshd` program announces profiles on the local network and prints a
//! plan; `mouli-serve stage` and `mouli-serve serve --pipeline` do the splitting itself.

pub mod agent;
pub mod profile;
pub mod registry;
pub mod schedule;
