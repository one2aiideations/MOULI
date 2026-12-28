//! The device controller.
//!
//! The screens only show data and report what the person chose ([`Action`]). This crate carries
//! those choices out through the governed workspace, so every message, capability call,
//! approval and code change goes through one gate and lands in one tamper-evident audit chain,
//! and then refreshes the screens from that real state.
//!
//! The model itself stays behind the [`Backend`] trait: the controller picks the route and
//! washes the text; the backend only turns a prompt into an answer.
#![forbid(unsafe_code)]

mod accounts;
mod keep;
mod patch;
mod roles;
mod rulepack;
mod security;
mod signin;

#[cfg(feature = "office")]
use mouli_apps::Apps;
use mouli_interface::routing::Route;
use mouli_interface::{Reply, Workspace};
use mouli_screen::key::Key;
use mouli_screen::screen::Action;
use mouli_screen::screen::Tab;
use mouli_screen::screens::{AppRow, ApprovalRow, AuditRow, Chain, Role};
use mouli_screen::shell::Shell;

pub use keep::{restore, Restored};
pub use patch::{CommentError, PatchError, MAX_COMMENT_CHARS, MAX_QUEUE};
pub use roles::{add_default_roles, CLERK, OWNER, VIEWER};

/// Something that can answer a prompt with the model the workspace chose.
pub trait Backend {
    /// Runs `prompt` on `route`.
    ///
    /// # Errors
    /// A message for the person when the model could not answer.
    fn complete(&mut self, route: &Route, prompt: &str) -> Result<String, String>;
}

/// What the caller (the program that owns the hardware) still has to do after a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Nothing more; the screens are up to date.
    Handled,
    /// Power off.
    Quit,
    /// Restart.
    Reboot,
    /// A request only the host can carry out (loading a model, Wi-Fi, hardware report...).
    Host(Action),
}

const RESTORED: &str = "Earlier conversation restored. The model does not remember it.";

/// The principal and role the model's tool calls run as.
pub const AGENT_USER: &str = "agent:chat";
/// The workspace role the host must define for [`Device::run_agent`] to work.
pub const AGENT_ROLE: &str = "agent";

/// The screens, the workspace and the signed-in person.
pub struct Device<B: Backend> {
    /// The interface to draw and feed keys to.
    pub shell: Shell,
    ws: Workspace,
    backend: B,
    tenant: String,
    user: String,
    role: String,
    session: String,
    patch: patch::PatchSlot,
    keeper: Option<keep::Keeper>,
    accounts: Option<accounts::Accounts>,
    accounts_error: Option<String>,
    locked: bool,
    export_dir: Option<std::path::PathBuf>,
    /// Minutes east of UTC, for judging the hour of day in audit records.
    utc_offset_min: i32,
    #[cfg(feature = "office")]
    apps: Option<Apps>,
    #[cfg(feature = "office")]
    store: Option<AppStore>,
    #[cfg(feature = "office")]
    player: Option<mouli_apps::SharedPlayer>,
    agent: Option<String>,
}

#[cfg(feature = "office")]
/// Where the applications are saved, and what was last written there.
struct AppStore {
    dir: std::path::PathBuf,
    saved: (String, String, String),
}

impl<B: Backend> Device<B> {
    /// Signs `user` in (acting as `role`) and opens a conversation.
    ///
    /// # Errors
    /// The workspace's error when the role is unknown or a name is blank.
    pub fn new(
        mut ws: Workspace,
        backend: B,
        tenant: &str,
        user: &str,
        role: &str,
    ) -> mouli_interface::Result<Self> {
        let session = ws.open_session(tenant, user, role)?;
        let mut d = Device {
            shell: Shell::new(),
            ws,
            backend,
            tenant: tenant.into(),
            user: user.into(),
            role: role.into(),
            session,
            patch: patch::PatchSlot::default(),
            keeper: None,
            accounts: None,
            accounts_error: None,
            locked: false,
            export_dir: None,
            utc_offset_min: 0,
            #[cfg(feature = "office")]
            apps: None,
            #[cfg(feature = "office")]
            store: None,
            #[cfg(feature = "office")]
            player: None,
            agent: None,
        };
        d.shell.apps.set(apps_rows());
        d.refresh();
        Ok(d)
    }

    #[cfg(feature = "office")]
    /// Connects the applications whose capabilities are registered in the workspace, so the Sheet
    /// and Studio screens show their real state.
    pub fn attach_apps(&mut self, apps: Apps) {
        self.apps = Some(apps);
        self.refresh();
    }

    #[cfg(feature = "office")]
    /// Connects the player registered in the workspace (see `mouli_apps::register_player`), so the
    /// Player screen shows its real state and its keys control it through the governed gate.
    pub fn attach_player(&mut self, player: mouli_apps::SharedPlayer) {
        self.player = Some(player);
        self.refresh();
    }

    #[cfg(feature = "office")]
    /// Passes on what the player's backend reported (the video ended, an error, the position ...).
    /// The host calls this as events arrive from mpv or from the YouTube page.
    pub fn player_event(&mut self, event: mouli_player::Event) {
        if let Some(p) = &self.player {
            p.borrow_mut().on_event(event);
        }
        self.refresh();
    }

    /// Connects the Code application registered in the workspace (see `mouli_apps::register_code`).
    /// From then on applying, undoing and rejecting a change on the review screen are capability
    /// calls: applying and undoing need a second person's approval.
    pub fn attach_code(&mut self, state: mouli_apps::SharedCode) {
        self.patch = patch::PatchSlot::with(state);
        self.refresh();
    }

    /// Opens a project folder for the Code application and lists its files in the editor.
    ///
    /// # Errors
    /// [`PatchError`] when the folder cannot be opened.
    pub fn open_project(&mut self, root: &std::path::Path) -> Result<(), PatchError> {
        self.patch.state.borrow_mut().open(root)?;
        self.call("code.files", Vec::new());
        self.refresh();
        Ok(())
    }

    #[cfg(feature = "office")]
    /// Keeps the applications' data in `dir`: loads what is there now, then saves after every
    /// change. Call after [`Device::attach_apps`].
    ///
    /// # Errors
    /// A message when no applications are attached, or a saved file is damaged (nothing is
    /// changed and nothing will be overwritten until it is fixed or removed).
    pub fn keep_apps_in(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let apps = self
            .apps
            .as_ref()
            .ok_or("no applications are attached")?
            .clone();
        apps.load(dir)?;
        let saved = (
            mouli_apps::workbook_text(&apps.book.borrow()),
            mouli_apps::doc_text(&apps.doc.borrow()),
            mouli_apps::project_text(&apps.project.borrow()).unwrap_or_default(),
        );
        self.store = Some(AppStore {
            dir: dir.to_path_buf(),
            saved,
        });
        self.refresh();
        Ok(())
    }

    #[cfg(feature = "office")]
    /// Writes the applications' data if it changed since the last save.
    fn save_apps(&mut self) {
        let (Some(apps), Some(store)) = (&self.apps, &mut self.store) else {
            return;
        };
        let now = (
            mouli_apps::workbook_text(&apps.book.borrow()),
            mouli_apps::doc_text(&apps.doc.borrow()),
            mouli_apps::project_text(&apps.project.borrow()).unwrap_or_default(),
        );
        if now == store.saved {
            return;
        }
        match apps.save(&store.dir) {
            Ok(()) => store.saved = now,
            Err(e) => {
                let msg = format!("Could not save: {e}");
                self.shell.sheet.message = msg.clone();
                self.shell.studio.message = msg;
            }
        }
    }

    /// One capability line: its risk and whether this role may run it.
    fn capability_line(&self, s: &mouli_interface::CapabilitySpec) -> String {
        let risk = match s.risk {
            mouli_interface::Risk::Read => "reads",
            mouli_interface::Risk::Write => "changes",
            mouli_interface::Risk::Consequential => "needs approval",
        };
        let who = if self.ws.role_can(&self.role, &s.name) {
            "you may"
        } else {
            "not for your role"
        };
        format!("  {}  {risk}; {who}", s.name)
    }

    /// `/apps`: the list of applications and tools; `/apps <name>`: one entry in detail. Any
    /// registered capability the list does not claim is shown too, so the two cannot drift apart
    /// unseen.
    fn apps_text(&self, arg: &str) -> String {
        let catalog = mouli_interface::Catalog::builtin();
        let specs = self.ws.capability_specs();
        let arg = arg.trim();
        if arg.is_empty() {
            let mut out = catalog.overview();
            let stray = catalog.unlisted(&specs);
            if !stray.is_empty() {
                out.push_str("\n\nRegistered but not in the list:\n");
                let lines: Vec<String> = specs
                    .iter()
                    .filter(|s| stray.contains(&s.name.as_str()))
                    .map(|s| self.capability_line(s))
                    .collect();
                out.push_str(&lines.join("\n"));
            }
            return out;
        }
        let Some(entry) = catalog.get(arg) else {
            let near: Vec<&str> = catalog.search(arg).iter().take(4).map(|e| e.name).collect();
            return if near.is_empty() {
                format!("No application or tool matches \"{arg}\". /apps lists them.")
            } else {
                format!(
                    "No application or tool called \"{arg}\". Did you mean: {}?",
                    near.join(", ")
                )
            };
        };
        let mut out = catalog.detail(entry);
        let lines: Vec<String> = specs
            .iter()
            .filter(|s| {
                let prefix = s.name.split('.').next().unwrap_or(&s.name);
                entry.capabilities.contains(&prefix)
            })
            .map(|s| self.capability_line(s))
            .collect();
        if !lines.is_empty() {
            out.push_str("Capabilities:\n");
            out.push_str(&lines.join("\n"));
        }
        out.trim_end().to_string()
    }

    /// The artifact store: the newest version of each file the workspace holds.
    fn files_text(&self) -> String {
        let all = self.ws.artifacts().latest_of_each();
        if all.is_empty() {
            return "The artifact store is empty.".into();
        }
        let lines: Vec<String> = all
            .iter()
            .map(|a| {
                format!(
                    "  {}  v{}  {:?}  {} bytes  sha {}",
                    a.name,
                    a.version,
                    a.kind,
                    a.len,
                    a.sha256.chars().take(12).collect::<String>()
                )
            })
            .collect();
        format!("{} file(s):\n{}", all.len(), lines.join("\n"))
    }

    /// What the person can press and run: the screens with their keys, then every registered
    /// capability the signed-in role may use.
    fn help_text(&self) -> String {
        let mut t = String::from("Screens: ");
        let keys: Vec<String> = mouli_screen::screen::Tab::ALL
            .iter()
            .map(|tab| format!("{} {}", tab.key_name(), tab.label()))
            .collect();
        t.push_str(&keys.join(", "));
        t.push_str(
            "\nCommands: /help, /apps [name], /files, /save [name], /unlock <name>, /contrast on|off, /textsize 1-3, /signin <name> <role>, /<capability> name=value",
        );
        let mine: Vec<String> = self
            .ws
            .help()
            .into_iter()
            .filter(|(name, _)| self.ws.role_can(&self.role, name))
            .map(|(name, what)| format!("  /{name}  {what}"))
            .collect();
        if mine.is_empty() {
            t.push_str("\nYour role may not run any capability.");
        } else {
            t.push_str(&format!(
                "\nYou ({}) may run:\n{}",
                self.role,
                mine.join("\n")
            ));
        }
        t
    }

    /// Shows the signed-in person's saved conversation. The model does not remember it: each
    /// start opens a new conversation in the workspace.
    fn restore_chat(&mut self, keeper: &mut keep::Keeper) {
        let mut msgs = keeper.load_chat(&self.user);
        msgs.retain(|m| !(m.role == Role::Notice && m.text == RESTORED));
        if msgs.is_empty() {
            return;
        }
        self.shell.chat.messages = msgs;
        self.notice(RESTORED);
    }

    /// Marks a security finding as seen: written to the audit chain under the signed-in person's
    /// name together with what it said, so it comes back if it changes. The broken-chain
    /// finding can be acknowledged but keeps counting in the risk score.
    fn acknowledge_finding(&mut self, id: &str) {
        let Some(f) = self
            .shell
            .security
            .findings
            .iter()
            .find(|f| f.id == id)
            .cloned()
        else {
            self.shell.security.message = "That finding is gone.".into();
            return;
        };
        self.audit_event("finding.ack", &format!("{}|{}", f.id, f.title), "ok");
        self.shell.security.message = if f.severity == mouli_screen::screens::Severity::Critical {
            "Marked as seen. It still counts toward the risk until it is fixed.".into()
        } else {
            String::new()
        };
    }

    /// Writes the evidence for one finding to a new text file in the export folder: what the
    /// finding says, the audit records behind it, and the chain head so the file can be matched
    /// to the log later. Writes an audit record naming the file.
    fn export_finding(&mut self, id: &str) -> Result<String, String> {
        let dir = self
            .export_dir
            .clone()
            .ok_or("there is no data disk to save to")?;
        let f = self
            .shell
            .security
            .findings
            .iter()
            .find(|f| f.id == id)
            .cloned()
            .ok_or("that finding is gone")?;
        let text = security::evidence(&self.ws, &f, &self.user);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let slug: String =
            f.id.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(48)
                .collect();
        let (path, mut file) = (1..)
            .find_map(|i| {
                let p = dir.join(format!("evidence-{slug}-{i}.txt"));
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&p)
                    .ok()
                    .map(|file| (p, file))
            })
            .ok_or("no free file name")?;
        std::io::Write::write_all(&mut file, text.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let shown = path.display().to_string();
        self.audit_event("finding.export", &format!("{}|{shown}", f.id), "ok");
        Ok(shown)
    }

    /// Writes an event of the host (for example a screenshot) into the audit chain as the
    /// signed-in person.
    pub fn record_event(&mut self, action: &str, subject: &str, outcome: &str) {
        self.audit_event(action, subject, outcome);
        self.refresh();
    }

    /// Gives audit records from now on a wall-clock time (see [`Workspace::set_clock`]).
    pub fn set_clock(&mut self, clock: fn() -> u64) {
        self.ws.set_clock(clock);
    }

    /// Sets the time zone (minutes east of UTC) used to tell what hour of the day a record was
    /// written. Findings are worked out again at the next refresh.
    pub fn set_utc_offset_min(&mut self, minutes: i32) {
        self.utc_offset_min = minutes;
    }

    /// Sets the folder `/save` writes answers into (created when first used).
    pub fn set_export_dir(&mut self, dir: &std::path::Path) {
        self.export_dir = Some(dir.to_path_buf());
    }

    /// Writes the last answer to a new file in the export folder and says where.
    fn save_answer(&mut self, name: Option<&str>) -> Result<String, String> {
        let dir = self
            .export_dir
            .clone()
            .ok_or("nothing can be saved: there is no data disk")?;
        let text = self
            .shell
            .chat
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant)
            .map(|m| m.text.clone())
            .ok_or("there is no answer to save yet")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let file = match name {
            Some(n) => {
                let ok = !n.is_empty()
                    && n.len() <= 64
                    && !n.starts_with('.')
                    && n.chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
                if !ok {
                    return Err("use letters, digits, . - _ in the name".into());
                }
                n.to_string()
            }
            None => (1..)
                .map(|i| format!("answer-{i}.txt"))
                .find(|f| !dir.join(f).exists())
                .unwrap_or_default(),
        };
        let path = dir.join(&file);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!("{file} already exists; pick another name")
                } else {
                    e.to_string()
                }
            })?;
        std::io::Write::write_all(&mut f, text.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| e.to_string())?;
        self.audit_event("answer.save", &file, "ok");
        Ok(path.display().to_string())
    }

    /// Signs another person in on this device (for example a second person who must approve what
    /// the first asked for). The conversation screen is cleared, a new conversation is opened
    /// for them, and the sign-in is written to the audit chain under their name.
    ///
    /// # Errors
    /// A message for a blank name or an unknown role; nothing changes then.
    pub fn switch_user(&mut self, user: &str, role: &str) -> Result<(), String> {
        let id = self
            .ws
            .open_session(&self.tenant, user.trim(), role)
            .map_err(|e| e.to_string())?;
        self.refresh(); // keeps the previous person's conversation before the screen is cleared
        let previous = std::mem::replace(&mut self.user, user.trim().to_string());
        self.role = role.to_string();
        self.session = id;
        self.shell.chat.clear();
        if let Some(mut k) = self.keeper.take() {
            self.restore_chat(&mut k);
            self.keeper = Some(k);
        }
        self.audit_event("signin", &format!("{role} (was {previous})"), "ok");
        self.refresh();
        Ok(())
    }

    /// The id of the conversation the device is working in.
    pub fn session(&self) -> &str {
        &self.session
    }

    /// The workspace (read-only), for status lines and tests.
    pub fn workspace(&self) -> &Workspace {
        &self.ws
    }

    /// The signed-in user.
    pub fn user(&self) -> &str {
        &self.user
    }

    /// The signed-in user's role.
    pub fn role(&self) -> &str {
        &self.role
    }

    /// Whether the signed-in user's role holds `permission` (the same check the gate makes).
    pub fn may(&self, permission: &str) -> bool {
        self.ws.role_can(&self.role, permission)
    }

    /// Feeds one key to the interface and carries out whatever it asked for.
    pub fn on_key(&mut self, key: Key) -> Outcome {
        // Locked: only the conversation takes keys, so no other screen can be reached.
        let action = if self.locked {
            mouli_screen::screen::Screen::on_key(&mut self.shell.chat, key)
        } else {
            self.shell.on_key(key)
        };
        self.run(action)
    }

    /// Carries out one action directly, as if a screen had asked for it. The controller makes
    /// its own checks (for example before applying a patch), so it does not rely on the screen
    /// having refused first.
    pub fn run(&mut self, action: Action) -> Outcome {
        let outcome = self.perform(action);
        self.refresh();
        outcome
    }

    fn perform(&mut self, action: Action) -> Outcome {
        if self.locked {
            return self.perform_locked(action);
        }
        match action {
            Action::None | Action::Show(_) => Outcome::Handled,
            Action::Secret { token, text } => {
                self.secret_entered(&token, text.expose());
                Outcome::Handled
            }
            Action::Quit => Outcome::Quit,
            Action::Reboot => Outcome::Reboot,
            Action::Send(text) => {
                self.send(&text);
                Outcome::Handled
            }
            Action::NewConversation => {
                match self.ws.open_session(&self.tenant, &self.user, &self.role) {
                    Ok(id) => {
                        self.session = id;
                        self.shell.chat.clear();
                    }
                    Err(e) => self.notice(&e.to_string()),
                }
                Outcome::Handled
            }
            Action::SwitchUser => {
                self.notice(&format!(
                    "Signed in as {} ({}). To work as someone else type: /signin <name> <role>   (roles: {})",
                    self.user,
                    self.role,
                    self.ws.role_names().join(", ")
                ));
                Outcome::Handled
            }
            Action::AckFinding(id) => {
                self.acknowledge_finding(&id);
                Outcome::Handled
            }
            Action::ExportFinding(id) => {
                self.shell.security.message = match self.export_finding(&id) {
                    Ok(path) => format!("Evidence saved to {path}"),
                    Err(e) => format!("Evidence not saved: {e}"),
                };
                Outcome::Handled
            }
            Action::Decide { id, approve } => {
                self.decide(&id, approve);
                Outcome::Handled
            }
            Action::RefreshSecurity => Outcome::Handled, // refresh() below recomputes it
            Action::Call { capability, args } => {
                self.call(&capability, args);
                Outcome::Handled
            }
            Action::ApplyPatch => {
                self.apply_patch();
                Outcome::Handled
            }
            Action::RollbackPatch => {
                self.rollback_patch();
                Outcome::Handled
            }
            Action::NextPatch => {
                patch::next(self);
                Outcome::Handled
            }
            Action::SetHunk { file, hunk, keep } => {
                patch::set_hunk(self, file, hunk, keep);
                Outcome::Handled
            }
            Action::RejectPatch => {
                self.reject_patch();
                Outcome::Handled
            }
            other @ (Action::ChooseModel(_)
            | Action::RescanModels
            | Action::RescanStorage
            | Action::Navigate(_)
            | Action::DeleteStorage(_)
            | Action::Wifi
            | Action::Hosted
            | Action::HardwareInfo
            | Action::Setting { .. }
            | Action::WifiScan
            | Action::Store(_)
            | Action::WifiJoin { .. }) => Outcome::Host(other),
        }
    }

    fn notice(&mut self, text: &str) {
        self.shell.chat.push(Role::Notice, text);
    }

    /// Runs a tool call made by the model in Chat, and returns the text the model should see.
    ///
    /// The model acts as its own principal, `agent:chat`, with the workspace role `agent`, never as
    /// the person: the same policy, approvals and audit apply, and a change that needs approval is
    /// held for the *person* to decide (four-eyes would refuse the person approving their own
    /// request). What happened is also shown in the conversation.
    pub fn run_agent(&mut self, command: &str) -> String {
        let session = match self.agent.clone() {
            Some(s) => s,
            None => match self.ws.open_session(&self.tenant, AGENT_USER, AGENT_ROLE) {
                Ok(s) => {
                    self.agent = Some(s.clone());
                    s
                }
                Err(e) => {
                    let text = format!("The agent cannot act: {e}");
                    self.notice(&text);
                    return text;
                }
            },
        };
        let shown: String = command.chars().take(160).collect();
        self.notice(&format!("Agent: {shown}"));
        let text = match self.ws.submit(&self.tenant, &session, command) {
            Ok(Reply::Done(out)) => {
                self.shell.chat.push(Role::Tool, &out.text);
                out.text
            }
            Ok(Reply::AwaitingApproval { id }) => {
                let text = format!(
                    "The change is held for the person's approval ({id}); it has not been made. Tell them to review it under F3."
                );
                self.notice(&format!(
                    "The agent's request is waiting for your approval ({id}). Press F3 to review it."
                ));
                text
            }
            Ok(Reply::Refused { by }) => {
                let text = format!("Refused by {by}.");
                self.notice(&text);
                text
            }
            Ok(Reply::Chat { .. }) => {
                let text = "That is not a tool.".to_string();
                self.notice(&text);
                text
            }
            Err(e) => {
                let text = e.to_string();
                self.notice(&text);
                text
            }
        };
        self.refresh();
        text
    }

    fn send(&mut self, text: &str) {
        match text.trim() {
            "/apps" => {
                let t = self.apps_text("");
                self.notice(&t);
                return;
            }
            "/files" => {
                let t = self.files_text();
                self.notice(&t);
                return;
            }
            _ => {}
        }
        if let Some(rest) = text.trim().strip_prefix("/apps ") {
            let t = self.apps_text(rest);
            self.notice(&t);
            return;
        }
        if let Some(rest) = text.trim().strip_prefix("/unlock") {
            if rest.is_empty() || rest.starts_with(' ') {
                let target = rest.trim();
                if target.is_empty() {
                    let who = self.ws.locked_out();
                    self.notice(&if who.is_empty() {
                        "Nobody is locked out.".to_string()
                    } else {
                        format!("Locked out: {}. Type /unlock <name>.", who.join(", "))
                    });
                } else {
                    let (user, role) = (self.user.clone(), self.role.clone());
                    match self.ws.clear_lockout(&user, &role, target) {
                        Ok(()) => self.notice(&format!("{target} can act again.")),
                        Err(e) => self.notice(&format!("Not unlocked: {e}")),
                    }
                }
                return;
            }
        }
        if let Some(rest) = text.trim().strip_prefix("/save") {
            if rest.is_empty() || rest.starts_with(' ') {
                let name = Some(rest.trim()).filter(|n| !n.is_empty());
                match self.save_answer(name) {
                    Ok(path) => self.notice(&format!("Saved the last answer to {path}")),
                    Err(e) => self.notice(&format!("Not saved: {e}")),
                }
                return;
            }
        }
        if text.trim() == "/help" {
            let help = self.help_text();
            self.notice(&help);
            return;
        }
        if let Some(rest) = text.strip_prefix("/signin") {
            if rest.is_empty() || rest.starts_with(' ') {
                self.signin_command(rest);
                return;
            }
        }
        if self.account_command(text.trim()) {
            return;
        }
        self.shell.chat.push(Role::User, text);
        match self.ws.submit(&self.tenant, &self.session, text) {
            Ok(Reply::Chat {
                route,
                prompt,
                washed,
            }) => match self.backend.complete(&route, &prompt) {
                Ok(answer) => {
                    if let Err(e) = self.ws.record_reply(&self.tenant, &self.session, &answer) {
                        self.notice(&format!("The answer could not be kept: {e}"));
                    }
                    self.shell.chat.push(Role::Assistant, &answer);
                    if washed {
                        self.notice("Private details were removed before this left the machine.");
                    }
                }
                Err(e) => {
                    self.ws
                        .record_event(&self.user, "chat", &route.model, &format!("failed: {e}"));
                    self.notice(&format!("The model could not answer: {e}"));
                }
            },
            Ok(Reply::Done(out)) => self.shell.chat.push(Role::Tool, &out.text),
            Ok(Reply::AwaitingApproval { id }) => self.notice(&format!(
                "Held for approval ({id}). Someone else must approve it under F3."
            )),
            Ok(Reply::Refused { by }) => self.notice(&format!("Refused by {by}.")),
            Err(e) => self.notice(&e.to_string()),
        }
    }

    /// Shows `text` on the screen of the application that owns `capability` (or in the chat).
    fn app_message(&mut self, capability: &str, text: &str) {
        match capability.split('.').next() {
            Some("code") if matches!(capability, "code.files" | "code.read" | "code.edit") => {
                self.shell.editor.message = text.to_string();
            }
            Some("code") => self.shell.review.message = text.to_string(),
            Some("sheet") => self.shell.sheet.message = text.to_string(),
            Some("studio") => self.shell.studio.message = text.to_string(),
            Some("project") => self.shell.project.message = text.to_string(),
            Some("player") => self.shell.player.message = text.to_string(),
            _ => self.notice(text),
        }
    }

    /// Runs a capability a screen asked for, through the same gate as the chat.
    fn call(&mut self, capability: &str, args: Vec<(String, String)>) {
        #[cfg(feature = "office")]
        if capability.starts_with("player.") && self.player.is_none() {
            self.app_message(capability, "The player is not connected.");
            return;
        }
        if capability.starts_with("code.") && !self.patch.gated {
            self.app_message(capability, "The Code application is not connected.");
            return;
        }
        let args: std::collections::BTreeMap<String, String> = args.into_iter().collect();
        let path = args.get("path").cloned().unwrap_or_default();
        match self.ws.call(&self.tenant, &self.session, capability, args) {
            Ok(Reply::Done(out)) => {
                self.app_message(capability, "");
                self.deliver(capability, &path, &out.text);
            }
            Ok(Reply::AwaitingApproval { id }) => self.app_message(
                capability,
                &format!("Held for approval ({id}). Someone else must approve it under Approvals."),
            ),
            Ok(Reply::Refused { by }) => self.app_message(capability, &format!("Refused by {by}.")),
            Ok(Reply::Chat { .. }) => {}
            Err(e) => self.app_message(capability, &e.to_string()),
        }
    }

    /// Hands what a capability returned to the screen that asked for it.
    fn deliver(&mut self, capability: &str, path: &str, text: &str) {
        match capability {
            // Controls such as play, pause and seek show their result in the screen itself; only
            // the actions with something to say (a title was added, an item taken out) get a line.
            "player.add" | "player.remove" | "player.rate" | "player.clear" | "player.stop" => {
                self.shell.player.message = text.to_string();
            }
            cap if cap.starts_with("player.") => self.shell.player.message.clear(),
            "code.files" => {
                let files = text.lines().map(str::to_string).collect();
                self.shell.editor.set_files(files);
            }
            "code.read" => {
                if let Err(m) = self.shell.editor.load(path, text) {
                    self.shell.editor.message = m;
                }
            }
            "code.edit" => {
                self.shell.editor.mark_saved();
                self.shell.editor.message =
                    "Sent for review. Approve it under F6 to write the file.".into();
            }
            _ => {}
        }
    }

    /// Runs a Code capability for the review screen and shows the outcome there.
    pub(crate) fn call_patch(&mut self, capability: &str) {
        self.call(capability, Vec::new());
    }

    fn decide(&mut self, id: &str, approve: bool) {
        let was_applied = patch::is_applied(self);
        self.decide_inner(id, approve);
        patch::note_origin(self, was_applied, "applied on approval by");
    }

    fn decide_inner(&mut self, id: &str, approve: bool) {
        match self
            .ws
            .decide(&self.tenant, id, &self.user, &self.role, approve)
        {
            Ok(Reply::Done(out)) => {
                self.shell.chat.push(Role::Tool, &out.text);
                self.shell.approvals.message = format!("{id} approved and run.");
            }
            Ok(Reply::Refused { .. }) => self.shell.approvals.message = format!("{id} refused."),
            Ok(_) => self.shell.approvals.message.clear(),
            Err(e) => self.shell.approvals.message = e.to_string(),
        }
    }

    /// Keeps the audit chain (append-only, synced) and the held approvals in `dir`, and writes
    /// everything that is new at once. Load the saved state first with [`restore`].
    ///
    /// # Errors
    /// A message when the directory or an existing file cannot be read.
    pub fn keep_state_in(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let mut keeper = keep::Keeper::open(dir)?;
        match accounts::Accounts::open(dir) {
            Ok(a) => self.accounts = Some(a),
            // A damaged accounts file must never open the device: it stays locked.
            Err(e) => self.accounts_error = Some(e),
        }
        let alert = keeper.check_checkpoint(&self.ws);
        self.restore_chat(&mut keeper);
        self.keeper = Some(keeper);
        if let Some(why) = alert {
            // Written into the chain so the finding outlives this start.
            self.audit_event("checkpoint.failed", &why, "alert");
        }
        self.refresh();
        Ok(())
    }

    /// Rebuilds the approvals, audit and security screens from the workspace.
    pub fn refresh(&mut self) {
        if let Some(k) = &mut self.keeper {
            if let Err(e) = k.save(&self.ws, &self.user, &self.shell.chat.messages) {
                self.shell.approvals.message = format!("Could not save the audit log: {e}");
            }
        }
        let can_approve = self.ws.role_can(&self.role, "approve");
        let rows: Vec<ApprovalRow> = self
            .ws
            .pending_approvals()
            .into_iter()
            .map(|(id, action, detail)| {
                let requester = self.ws.approval_requester(id).unwrap_or("?").to_string();
                let own = requester == self.user;
                let (can_decide, why_not) = if own {
                    (
                        false,
                        "You asked for this yourself; someone else must decide.".to_string(),
                    )
                } else if !can_approve {
                    (
                        false,
                        format!("Your role ({}) cannot approve requests.", self.role),
                    )
                } else {
                    (true, String::new())
                };
                ApprovalRow {
                    id: id.to_string(),
                    capability: action.to_string(),
                    requester,
                    detail: detail.to_string(),
                    can_decide,
                    why_not,
                }
            })
            .collect();
        self.shell.approvals.set_rows(rows);

        let audit = self.ws.audit();
        let chain = match audit.verify() {
            Ok(()) => Chain::Verified,
            Err(i) => Chain::Broken(i as u64 + 1),
        };
        let records: Vec<AuditRow> = audit
            .records()
            .iter()
            .map(|r| AuditRow {
                seq: r.seq + 1,
                time: format!("t{}", r.tick),
                actor: r.actor.clone(),
                action: r.action.clone(),
                target: r.subject.clone(),
                outcome: r.outcome.clone(),
                hash: r.hash.clone(),
            })
            .collect();
        self.shell.audit.set(records, chain);

        let (score, findings) = security::assess(&self.ws, self.utc_offset_min);
        self.shell.security.set(score, findings);
        #[cfg(feature = "office")]
        {
            self.save_apps();
            self.refresh_apps();
            self.refresh_player();
        }
        patch::sync(self);
    }

    #[cfg(feature = "office")]
    /// Copies the player's state into its screen.
    fn refresh_player(&mut self) {
        use mouli_screen::screens::{PlayerRow, PlayerView};
        let Some(p) = &self.player else { return };
        let s = p.borrow().snapshot();
        self.shell.player.set_view(PlayerView {
            state: s.state.to_string(),
            failure: s.failure,
            now: s.now,
            position: s.position,
            duration: s.duration,
            volume: s.volume,
            muted: s.muted,
            speed: s.speed,
            autoplay: s.autoplay,
            shorts: s.shorts,
            shuffle: s.shuffle,
            repeat: s.repeat.to_string(),
            queue: s
                .queue
                .into_iter()
                .map(|r| PlayerRow {
                    title: r.title,
                    kind: r.kind.to_string(),
                    current: r.current,
                })
                .collect(),
        });
    }

    #[cfg(feature = "office")]
    /// Copies the applications' state into their screens.
    fn refresh_apps(&mut self) {
        use mouli_screen::screens::sheet::{MAX_COLS, MAX_ROWS};
        use mouli_screen::screens::{SheetCell, StudioBlock};
        let Some(apps) = &self.apps else { return };
        {
            let book = apps.book.borrow();
            if let Some(sheet) = book.sheets.get(book.active) {
                // The suite counts from 1, the screen from 0.
                let cells = sheet
                    .cells()
                    .filter(|(k, _)| k.0 <= MAX_ROWS && k.1 <= MAX_COLS)
                    .take(20_000)
                    .filter_map(|(k, cell)| {
                        Some((
                            (k.0 - 1, k.1 - 1),
                            SheetCell {
                                shown: cell.value.display(),
                                raw: cell.raw()?,
                            },
                        ))
                    })
                    .collect();
                self.shell.sheet.set_cells(&sheet.name, cells);
            }
        }
        {
            use mouli_screen::screens::{ProjectRow, TaskRow};
            let store = apps.project.borrow();
            let screen = &mut self.shell.project;
            screen.projects = store
                .projects
                .iter()
                .take(500)
                .map(|p| ProjectRow {
                    id: p.id.clone(),
                    name: p.name.clone(),
                })
                .collect();
            screen.refreshed();
            let tasks = screen
                .project_id()
                .map(|id| store.project_tasks(id))
                .unwrap_or_default();
            // The tasks on the critical path are starred; a plan that cannot be made shows none.
            let plan = mouli_project::schedule::critical_path(&tasks).unwrap_or_default();
            screen.tasks = tasks
                .iter()
                .take(2000)
                .enumerate()
                .map(|(i, t)| TaskRow {
                    id: t.id.clone(),
                    title: t.title.clone(),
                    status: t.status.clone(),
                    critical: plan.get(i).is_some_and(|r| r.critical),
                })
                .collect();
            screen.refreshed();
        }
        let doc = apps.doc.borrow();
        self.shell.studio.blocks = doc
            .blocks
            .iter()
            .map(|b| StudioBlock {
                heading: matches!(b.kind, mouli_studio_suite::word::BlockKind::Heading { .. }),
                text: mouli_studio_suite::word::WordDocument::block_text(b),
            })
            .collect();
    }

    /// Puts a proposed change (unified diff text) under review for the files below `root`.
    ///
    /// # Errors
    /// [`PatchError`] when the diff cannot be read or does not fit the files.
    pub fn propose_patch(&mut self, root: &std::path::Path, diff: &str) -> Result<(), PatchError> {
        patch::propose(self, root, diff, "unknown")
    }

    /// Like [`Device::propose_patch`], and records who proposed the change (for example the
    /// model's file name, or `user`) in the audit trail with the proposal and again when the
    /// change is applied. The label is shortened and cleaned of control characters.
    ///
    /// # Errors
    /// [`PatchError`] when the folder cannot be opened or the text is not an acceptable change.
    pub fn propose_patch_by(
        &mut self,
        root: &std::path::Path,
        diff: &str,
        proposer: &str,
    ) -> Result<(), PatchError> {
        patch::propose(self, root, diff, proposer)
    }

    /// Puts a change under review now when none is waiting for a decision, otherwise at the back
    /// of a queue (at most [`MAX_QUEUE`]); `n` on the review screen brings up the next one once
    /// the current one is applied, rejected or rolled back. Returns how many are waiting.
    ///
    /// # Errors
    /// [`PatchError`] when it is reviewed now and cannot be, or the queue is full.
    pub fn queue_patch_by(
        &mut self,
        root: &std::path::Path,
        diff: &str,
        proposer: &str,
    ) -> Result<usize, PatchError> {
        patch::queue(self, root, diff, proposer)
    }

    /// Keeps a comment on one line of a file in the change under review, in the audit trail under
    /// the signed-in person's name.
    ///
    /// # Errors
    /// [`CommentError`] when nothing is under review, the file is not part of the change, the
    /// line is 0, or the text is empty.
    pub fn comment_on_patch(
        &mut self,
        path: &str,
        line: usize,
        text: &str,
    ) -> Result<(), CommentError> {
        patch::comment(self, path, line, text)
    }

    fn apply_patch(&mut self) {
        patch::apply(self);
    }

    fn rollback_patch(&mut self) {
        patch::rollback(self);
    }

    fn reject_patch(&mut self) {
        patch::reject(self);
    }

    pub(crate) fn audit_event(&mut self, action: &str, subject: &str, outcome: &str) {
        let user = self.user.clone();
        self.ws.record_event(&user, action, subject, outcome);
    }
}

/// The rows of the Apps screen, from the catalogue. An entry opens a screen only if it has one
/// and that screen is a tab.
fn apps_rows() -> Vec<AppRow> {
    let catalog = mouli_interface::Catalog::builtin();
    catalog
        .entries()
        .iter()
        .map(|e| AppRow {
            name: e.name.to_string(),
            kind: match e.kind {
                mouli_interface::Kind::App => "application",
                mouli_interface::Kind::Tool => "tool",
            }
            .to_string(),
            status: e.status.label().to_string(),
            purpose: e.purpose.to_string(),
            examples: e.examples.join("; "),
            opens: e.opens.and_then(|id| {
                Tab::ALL
                    .into_iter()
                    .find(|t| format!("{t:?}").eq_ignore_ascii_case(id))
            }),
        })
        .collect()
}
