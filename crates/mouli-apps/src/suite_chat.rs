//! The studio suite's chat panel, managed from the OS.
//!
//! The suite draws the panel and reports what was typed and which mode is chosen; it never runs a
//! model or a tool itself. The OS decides what each mode may do and runs everything through the
//! workspace, so policy, approval and the audit chain apply exactly as for any other capability:
//!
//! | Mode | May call |
//! |---|---|
//! | Ask | capabilities that only read |
//! | Edit | read and write (local, undoable changes) |
//! | Agent | everything, with consequential calls held for a second person's approval |

use mouli_interface::{Error, Reply, Result, Risk, Workspace};
use mouli_studio_suite::studio_ui::{CapabilitySpec, ChatMode};
use std::collections::BTreeMap;

/// Whether `mode` may call a capability of this risk.
#[must_use]
pub fn allowed(mode: ChatMode, risk: Risk) -> bool {
    match mode {
        ChatMode::Ask => risk == Risk::Read,
        ChatMode::Edit => matches!(risk, Risk::Read | Risk::Write),
        ChatMode::Agent => true,
    }
}

/// The capabilities `mode` may call, for the panel's list and for the model's tool list.
#[must_use]
pub fn capabilities_for(ws: &Workspace, mode: ChatMode) -> Vec<CapabilitySpec> {
    ws.capability_specs()
        .into_iter()
        .filter(|s| allowed(mode, s.risk))
        .cloned()
        .collect()
}

/// Runs a capability the chat asked for. Refuses, before anything reaches the workspace, a
/// capability that is unknown or that the chosen mode may not use.
///
/// # Errors
/// [`Error::NotFound`] for an unknown capability, [`Error::Invalid`] when the mode forbids it, and
/// the workspace's own errors otherwise.
pub fn call(
    ws: &mut Workspace,
    mode: ChatMode,
    tenant: &str,
    session: &str,
    capability: &str,
    args: BTreeMap<String, String>,
) -> Result<Reply> {
    let risk = ws
        .capability_specs()
        .into_iter()
        .find(|s| s.name == capability)
        .map(|s| s.risk)
        .ok_or_else(|| Error::NotFound(format!("capability {capability}")))?;
    if !allowed(mode, risk) {
        return Err(Error::Invalid(format!(
            "{capability} is {risk:?}; {mode:?} mode may not use it"
        )));
    }
    ws.call(tenant, session, capability, args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::register;
    use mouli_interface::{Permissions, Policy};

    fn setup() -> (Workspace, crate::Apps, String) {
        let mut ws = Workspace::new(Policy::default(), Default::default()).unwrap();
        let apps = register(&mut ws).unwrap();
        ws.add_role(Permissions::new("owner", &["*"]));
        let s = ws.open_session("acme", "olga", "owner").unwrap();
        (ws, apps, s)
    }

    fn args(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn each_mode_sees_only_what_it_may_call() {
        let (ws, _apps, _s) = setup();
        let names = |m| -> Vec<String> {
            capabilities_for(&ws, m)
                .into_iter()
                .map(|c| c.name)
                .collect()
        };
        let (ask, edit, agent) = (
            names(ChatMode::Ask),
            names(ChatMode::Edit),
            names(ChatMode::Agent),
        );
        assert!(ask.contains(&"sheet.get".to_string()));
        assert!(!ask.contains(&"sheet.set".to_string()));
        assert!(edit.contains(&"sheet.set".to_string()));
        assert!(!edit.contains(&"sheet.clear".to_string()), "consequential");
        assert!(agent.contains(&"sheet.clear".to_string()));
        assert!(ask.len() < edit.len() && edit.len() < agent.len());
    }

    #[test]
    fn a_mode_cannot_call_what_it_may_not_and_nothing_is_run() {
        let (mut ws, apps, s) = setup();
        let ask = call(
            &mut ws,
            ChatMode::Ask,
            "acme",
            &s,
            "sheet.set",
            args(&[("cell", "A1"), ("value", "9")]),
        );
        assert!(matches!(ask, Err(Error::Invalid(_))), "{ask:?}");
        assert!(apps.book.borrow().sheets[0].nonempty_cells() == 0);
        let none = call(&mut ws, ChatMode::Agent, "acme", &s, "no.such", args(&[]));
        assert!(matches!(none, Err(Error::NotFound(_))));
    }

    #[test]
    fn edit_mode_writes_through_the_gate_and_agent_mode_is_held_for_approval() {
        let (mut ws, apps, s) = setup();
        let r = call(
            &mut ws,
            ChatMode::Edit,
            "acme",
            &s,
            "sheet.set",
            args(&[("cell", "A1"), ("value", "9")]),
        )
        .unwrap();
        assert!(matches!(r, Reply::Done(_)));
        assert_eq!(
            crate::book::BookExt::get_raw(&*apps.book.borrow(), 0, 0, 0).as_deref(),
            Some("9")
        );
        let held = call(
            &mut ws,
            ChatMode::Agent,
            "acme",
            &s,
            "sheet.clear",
            args(&[("range", "A1:A1")]),
        )
        .unwrap();
        assert!(matches!(held, Reply::AwaitingApproval { .. }), "{held:?}");
        assert_eq!(apps.book.borrow().sheets[0].nonempty_cells(), 1, "not yet");
    }
}
