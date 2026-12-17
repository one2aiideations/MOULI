//! The one list of what MOULI has: every application and tool, what it is for, how it is asked
//! for, and how far it can be trusted.
//!
//! The list is data. `/apps`, the Apps window and the model's tool prompt are meant to read from
//! it, so they cannot disagree. An entry does not mean the thing ships in the OS image: the
//! [`Status`] says whether it works, was never tried, or is only planned or research.
//!
//! The registry in [`crate::capability`] holds what can be *called*; this holds what a person
//! can *find*. [`Catalog::unlisted`] compares the two so a capability can never go unlisted.

use crate::capability::CapabilitySpec;

/// An application is where you spend time and keep work; a tool is opened briefly, used and closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Own window, own data, long sessions.
    App,
    /// Brief, single purpose.
    Tool,
}

/// How far an entry can be trusted. Honest labels, not marketing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Status {
    /// Covered by tests and by the boot test in CI.
    Works,
    /// Code and tests exist; nobody has used it on a real screen.
    Untested,
    /// Code exists but has known gaps that make it unsafe to rely on.
    Unverified,
    /// An experiment; not meant to be used.
    Research,
    /// Not written yet.
    Planned,
}

impl Status {
    /// The word shown to people.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Works => "works",
            Self::Untested => "untested",
            Self::Unverified => "unverified",
            Self::Research => "research",
            Self::Planned => "planned",
        }
    }

    /// Whether the entry can be opened or called now. Research, unverified and planned entries
    /// show an explanation instead.
    #[must_use]
    pub fn usable(self) -> bool {
        matches!(self, Self::Works | Self::Untested)
    }
}

/// Something an entry needs in order to be useful.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// A model is loaded.
    Model,
    /// A network connection.
    Network,
    /// The data disk, so work is kept after power-off.
    DataDisk,
}

impl Need {
    /// The word shown to people.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Model => "a model",
            Self::Network => "network",
            Self::DataDisk => "the data disk",
        }
    }
}

/// One application or tool.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    /// Short lowercase id, the word typed after `/apps`.
    pub id: &'static str,
    /// Name shown in menus.
    pub name: &'static str,
    /// Application or tool.
    pub kind: Kind,
    /// Grouping for tools (`system`, `governance`, `viewer`, `utility`); empty for applications.
    pub group: &'static str,
    /// One line.
    pub purpose: &'static str,
    /// Things a person might type to ask for it; used for search and for the model's prompt.
    pub examples: &'static [&'static str],
    /// How far to trust it.
    pub status: Status,
    /// What it needs.
    pub needs: &'static [Need],
    /// The screen it opens, as the id the desktop knows; `None` if it has no screen yet.
    pub opens: Option<&'static str>,
    /// Capability prefixes it owns (`sheet` owns `sheet.add`).
    pub capabilities: &'static [&'static str],
}

const fn app(
    id: &'static str,
    name: &'static str,
    purpose: &'static str,
    examples: &'static [&'static str],
    status: Status,
) -> Entry {
    Entry {
        id,
        name,
        kind: Kind::App,
        group: "",
        purpose,
        examples,
        status,
        needs: &[],
        opens: None,
        capabilities: &[],
    }
}

const fn tool(
    id: &'static str,
    name: &'static str,
    group: &'static str,
    purpose: &'static str,
    examples: &'static [&'static str],
    status: Status,
) -> Entry {
    Entry {
        id,
        name,
        kind: Kind::Tool,
        group,
        purpose,
        examples,
        status,
        needs: &[],
        opens: None,
        capabilities: &[],
    }
}

impl Entry {
    const fn opens(mut self, screen: &'static str) -> Self {
        self.opens = Some(screen);
        self
    }

    const fn needs(mut self, needs: &'static [Need]) -> Self {
        self.needs = needs;
        self
    }

    const fn owns(mut self, prefixes: &'static [&'static str]) -> Self {
        self.capabilities = prefixes;
        self
    }
}

/// Everything MOULI has, in the order it is shown.
const BUILTIN: &[Entry] = &[
    app(
        "chat",
        "Chat",
        "Talk to the model; every action it takes goes through approval and the audit log",
        &["ask a question", "summarise this file", "new conversation"],
        Status::Works,
    )
    .opens("chat")
    .needs(&[Need::Model]),
    app(
        "code",
        "Code",
        "Edit code, review changes, apply patches that can be rolled back",
        &["open main.rs", "show changed files", "review this patch"],
        Status::Untested,
    )
    .opens("editor")
    .owns(&["code"]),
    app(
        "browser",
        "Browser",
        "Read web pages with MOULI's own engine",
        &["open a web page", "read this article"],
        Status::Untested,
    )
    .opens("browser")
    .needs(&[Need::Network]),
    app(
        "studio",
        "Studio",
        "Documents, spreadsheets and slides in one place",
        &[
            "new spreadsheet",
            "add a heading",
            "sum column B",
            "make a slide",
        ],
        Status::Untested,
    )
    .opens("studio")
    .needs(&[Need::DataDisk])
    .owns(&["sheet", "studio"]),
    app(
        "player",
        "Player",
        "Play media and keep a queue",
        &["play music", "what is playing", "queue a file"],
        Status::Untested,
    )
    .opens("player")
    .owns(&["player"]),
    app(
        "business",
        "Business",
        "Customers, deals, sales, stock, purchasing, manufacturing, people and projects",
        &["list my leads", "forecast the pipeline", "show open orders"],
        Status::Untested,
    )
    .needs(&[Need::DataDisk])
    .owns(&["crm"]),
    app(
        "mail",
        "Mail",
        "Send and read mail",
        &["check my mail", "write to Asha"],
        Status::Unverified,
    )
    .needs(&[Need::Network]),
    app(
        "project",
        "Project",
        "Tasks, milestones, sprints and the critical path",
        &[
            "add a task",
            "show the critical path",
            "what is due this week",
        ],
        Status::Untested,
    )
    .needs(&[Need::DataDisk])
    .owns(&["project"]),
    app(
        "forge",
        "Forge",
        "Create, version and score agents; changes need approval and are off by default",
        &["create an agent", "compare two agent versions"],
        Status::Research,
    ),
    app(
        "lab",
        "Lab",
        "Experiments with the Aetheron neuron model",
        &["run the neuron benchmark"],
        Status::Research,
    ),
    app(
        "neuro",
        "Neuro",
        "An event-driven spiking-network runtime",
        &["simulate a small network"],
        Status::Research,
    ),
    tool(
        "models",
        "Models",
        "system",
        "Choose, load and download a model",
        &[
            "change the model",
            "download a model",
            "which model is loaded",
        ],
        Status::Works,
    )
    .opens("models"),
    tool(
        "storage",
        "Storage",
        "system",
        "Disks, folders and files",
        &[
            "show my files",
            "how much space is left",
            "find the data disk",
        ],
        Status::Untested,
    )
    .opens("storage"),
    tool(
        "wifi",
        "Wi-Fi",
        "system",
        "Scan and join wireless networks",
        &["connect to wifi", "list networks"],
        Status::Untested,
    )
    .opens("wifi"),
    tool(
        "settings",
        "Settings",
        "system",
        "Look, text size, contrast and keyboard layout",
        &["make the text bigger", "switch to dark", "high contrast"],
        Status::Works,
    )
    .opens("settings"),
    tool(
        "approvals",
        "Approvals",
        "governance",
        "Say yes or no to actions waiting for approval",
        &["what is waiting for approval", "approve the last request"],
        Status::Untested,
    )
    .opens("approvals"),
    tool(
        "audit",
        "Audit",
        "governance",
        "Read the tamper-evident log of what was asked and done",
        &["show recent actions", "who approved the last change"],
        Status::Untested,
    )
    .opens("audit"),
    tool(
        "security",
        "Security",
        "governance",
        "Security findings and cases",
        &["show security findings"],
        Status::Untested,
    )
    .opens("security"),
    tool(
        "review",
        "Code Review",
        "governance",
        "Review a code change before it is applied",
        &["review the pending patch"],
        Status::Untested,
    )
    .opens("review"),
    tool(
        "preview",
        "Preview",
        "viewer",
        "Open a page or a markdown file",
        &["preview this file"],
        Status::Untested,
    )
    .opens("preview"),
    tool(
        "calculator",
        "Calculator",
        "utility",
        "Do sums: brackets, percent, powers, square roots",
        &["calculate 12.5 percent of 840", "what is 7 times 365"],
        Status::Untested,
    )
    .opens("calculator"),
    tool(
        "notes",
        "Notes",
        "utility",
        "Short notes that are kept",
        &["take a note", "show my notes"],
        Status::Untested,
    )
    .opens("notes")
    .needs(&[Need::DataDisk]),
    tool(
        "todo",
        "To-do",
        "utility",
        "A list of things to do",
        &["add a to-do", "what is on my list"],
        Status::Untested,
    )
    .opens("todo")
    .needs(&[Need::DataDisk]),
    tool(
        "timer",
        "Timer",
        "utility",
        "Stopwatch with laps, and a countdown",
        &["start a timer for ten minutes", "stopwatch"],
        Status::Untested,
    )
    .opens("timer"),
];

/// The list of applications and tools.
#[derive(Debug, Clone)]
pub struct Catalog {
    entries: Vec<Entry>,
}

impl Catalog {
    /// Everything MOULI has.
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            entries: BUILTIN.to_vec(),
        }
    }

    /// All entries, in display order.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// One entry by id or by name, ignoring case.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&Entry> {
        let id = id.trim();
        self.entries
            .iter()
            .find(|e| e.id.eq_ignore_ascii_case(id) || e.name.eq_ignore_ascii_case(id))
    }

    /// The entries of one kind, in display order.
    #[must_use]
    pub fn of_kind(&self, kind: Kind) -> Vec<&Entry> {
        self.entries.iter().filter(|e| e.kind == kind).collect()
    }

    /// Entries that match `query`, best first. Every word of the query must match somewhere
    /// (name, id, purpose or an example); a name or id match ranks above an example, which ranks
    /// above the purpose. An empty query matches nothing.
    #[must_use]
    pub fn search(&self, query: &str) -> Vec<&Entry> {
        let words: Vec<String> = query
            .split_whitespace()
            .map(str::to_lowercase)
            .filter(|w| w.len() > 1)
            .collect();
        if words.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(u32, usize, &Entry)> = Vec::new();
        for (order, e) in self.entries.iter().enumerate() {
            let name = e.name.to_lowercase();
            let purpose = e.purpose.to_lowercase();
            let mut total = 0;
            let mut all = true;
            for w in &words {
                let score = if name.contains(w.as_str()) || e.id.contains(w.as_str()) {
                    6
                } else if e
                    .examples
                    .iter()
                    .any(|x| x.to_lowercase().contains(w.as_str()))
                {
                    3
                } else if purpose.contains(w.as_str()) {
                    1
                } else {
                    0
                };
                if score == 0 {
                    all = false;
                    break;
                }
                total += score;
            }
            if all {
                hits.push((total, order, e));
            }
        }
        hits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        hits.into_iter().map(|(_, _, e)| e).collect()
    }

    /// Capabilities whose prefix no entry claims. Empty when the list is complete.
    #[must_use]
    pub fn unlisted<'a>(&self, specs: &[&'a CapabilitySpec]) -> Vec<&'a str> {
        specs
            .iter()
            .map(|s| s.name.as_str())
            .filter(|name| {
                let prefix = name.split('.').next().unwrap_or(name);
                !self
                    .entries
                    .iter()
                    .any(|e| e.capabilities.contains(&prefix))
            })
            .collect()
    }

    /// The overview shown by `/apps`: applications first, then tools by group.
    #[must_use]
    pub fn overview(&self) -> String {
        let line = |e: &Entry| format!("  {:<12} {:<10} {}", e.name, e.status.label(), e.purpose);
        let mut out = String::from("Applications\n");
        for e in self.of_kind(Kind::App) {
            out.push_str(&line(e));
            out.push('\n');
        }
        for group in ["system", "governance", "viewer", "utility"] {
            let tools: Vec<&Entry> = self
                .entries
                .iter()
                .filter(|e| e.kind == Kind::Tool && e.group == group)
                .collect();
            if tools.is_empty() {
                continue;
            }
            out.push_str(&format!("\nTools: {group}\n"));
            for e in tools {
                out.push_str(&line(e));
                out.push('\n');
            }
        }
        out.push_str("\nType /apps <name> for details and examples.");
        out
    }

    /// Details of one entry: what it is, how to ask for it, what it needs and how far to trust it.
    #[must_use]
    pub fn detail(&self, e: &Entry) -> String {
        let kind = match e.kind {
            Kind::App => "application",
            Kind::Tool => "tool",
        };
        let mut out = format!("{} ({kind}, {})\n{}\n", e.name, e.status.label(), e.purpose);
        if !e.needs.is_empty() {
            let needs: Vec<&str> = e.needs.iter().map(|n| n.label()).collect();
            out.push_str(&format!("Needs: {}\n", needs.join(", ")));
        }
        out.push_str("Try: ");
        out.push_str(&e.examples.join("; "));
        out.push('\n');
        out.push_str(match e.status {
            Status::Works => "",
            Status::Untested => "Tests pass, but it has not been tried on a real screen yet.\n",
            Status::Unverified => {
                "Not ready to rely on: it has known gaps, so it does not open yet.\n"
            }
            Status::Research => "An experiment; it does not open.\n",
            Status::Planned => "Planned; it does not exist yet.\n",
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capability::Risk;

    #[test]
    fn ids_and_names_are_unique_and_every_entry_is_described_and_askable() {
        let c = Catalog::builtin();
        let mut ids = std::collections::BTreeSet::new();
        for e in c.entries() {
            assert!(ids.insert(e.id), "duplicate id {}", e.id);
            assert!(e.id.chars().all(|ch| ch.is_ascii_lowercase()), "{}", e.id);
            assert!(!e.purpose.is_empty(), "{} has no purpose", e.id);
            assert!(!e.examples.is_empty(), "{} has no examples", e.id);
            assert_eq!(e.kind == Kind::Tool, !e.group.is_empty(), "{} group", e.id);
        }
    }

    #[test]
    fn the_split_is_eleven_applications_and_thirteen_tools() {
        let c = Catalog::builtin();
        assert_eq!(c.of_kind(Kind::App).len(), 11);
        assert_eq!(c.of_kind(Kind::Tool).len(), 13);
    }

    #[test]
    fn only_entries_that_can_be_trusted_get_a_screen_and_every_screen_is_unique() {
        let c = Catalog::builtin();
        let mut screens = std::collections::BTreeSet::new();
        for e in c.entries() {
            if let Some(s) = e.opens {
                assert!(
                    e.status.usable(),
                    "{} opens a screen but is {}",
                    e.id,
                    e.status.label()
                );
                assert!(screens.insert(s), "two entries open {s}");
            }
            if !e.status.usable() {
                assert!(e.opens.is_none(), "{}", e.id);
            }
        }
    }

    #[test]
    fn search_ranks_names_over_examples_over_purpose_and_needs_every_word() {
        let c = Catalog::builtin();
        assert_eq!(c.search("spreadsheet")[0].id, "studio");
        assert_eq!(c.search("calculator")[0].id, "calculator");
        assert_eq!(c.search("wifi")[0].id, "wifi");
        // The name beats an example that mentions the same word.
        assert_eq!(c.search("code")[0].id, "code");
        assert!(c.search("spreadsheet zebra").is_empty());
        assert!(c.search("").is_empty());
        assert!(c.search("   ").is_empty());
        assert!(c.search("a").is_empty(), "one-letter words are ignored");
    }

    #[test]
    fn get_finds_by_id_or_name_ignoring_case() {
        let c = Catalog::builtin();
        assert_eq!(c.get("Code Review").unwrap().id, "review");
        assert_eq!(c.get(" STUDIO ").unwrap().id, "studio");
        assert!(c.get("nope").is_none());
    }

    #[test]
    fn unlisted_reports_capabilities_nobody_claims() {
        let c = Catalog::builtin();
        let ok = CapabilitySpec::new("sheet.add", "x", Risk::Write);
        let stray = CapabilitySpec::new("zebra.run", "x", Risk::Read);
        assert_eq!(c.unlisted(&[&ok, &stray]), vec!["zebra.run"]);
        assert!(c.unlisted(&[&ok]).is_empty());
    }

    #[test]
    fn overview_lists_apps_then_tools_with_status_and_never_hides_an_entry() {
        let c = Catalog::builtin();
        let text = c.overview();
        assert!(text.starts_with("Applications\n"));
        for e in c.entries() {
            assert!(text.contains(e.name), "{} missing from /apps", e.name);
        }
        assert!(text.contains("Mail") && text.contains("unverified"));
        assert!(text.find("Applications").unwrap() < text.find("Tools: system").unwrap());
        assert!(text.ends_with("details and examples."));
    }

    #[test]
    fn detail_is_honest_about_what_cannot_be_opened() {
        let c = Catalog::builtin();
        let mail = c.detail(c.get("mail").unwrap());
        assert!(mail.contains("unverified") && mail.contains("does not open yet"));
        let forge = c.detail(c.get("forge").unwrap());
        assert!(forge.contains("An experiment"));
        let mut planned = *c.get("notes").unwrap();
        planned.status = Status::Planned;
        assert!(c.detail(&planned).contains("does not exist yet"));
        let chat = c.detail(c.get("chat").unwrap());
        assert!(chat.contains("Needs: a model") && chat.contains("Try: "));
    }
}
