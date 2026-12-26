//! Store: apps that can be installed from the MOULI app store.
//!
//! The host fetches the signed list and does the work; this screen shows the rows it is given and
//! asks for one thing at a time, as the words of an `/apps` command. Enter installs, updates or
//! runs the selected app, Delete removes it (its data stays) and F5 reads the list again.

use crate::grid::{fit, theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Cursor, Screen};

/// What is on this device for an app on the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreState {
    /// Not installed.
    Available,
    /// Installed and as new as the list.
    Installed,
    /// Installed, and the list has a newer version.
    Update,
}

/// One app on the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreRow {
    /// The id commands use.
    pub id: String,
    /// The name shown.
    pub name: String,
    /// The version the list offers.
    pub version: String,
    /// One line about it.
    pub summary: String,
    /// Download size in MB.
    pub size_mb: u64,
    /// Whether it may use the network (any address: the sandbox cannot choose hosts).
    pub network: bool,
    /// What is installed here.
    pub state: StoreState,
}

/// The Store screen.
#[derive(Debug, Clone, Default)]
pub struct StoreScreen {
    /// The apps on the list.
    pub rows: Vec<StoreRow>,
    /// The selection.
    pub cursor: Cursor,
    /// What happened last.
    pub message: String,
    /// True while the host is working; keys that would ask for more are ignored.
    pub busy: bool,
    asked: bool,
}

impl StoreScreen {
    /// Called by the host when the screen is shown: true once, to read the list.
    pub fn wants_first_load(&mut self) -> bool {
        if self.asked {
            return false;
        }
        self.asked = true;
        self.busy = true;
        true
    }

    /// The host finished: what it did (may be empty) and the list as it is now.
    pub fn loaded(&mut self, note: String, list: Result<Vec<StoreRow>, String>) {
        self.busy = false;
        self.message = note;
        match list {
            Ok(rows) => self.rows = rows,
            Err(e) => {
                self.rows.clear();
                self.message = if self.message.is_empty() {
                    e
                } else {
                    format!("{} {e}", self.message)
                };
            }
        }
        self.cursor.clamp(self.rows.len());
    }

    fn ask(&mut self, command: String) -> Action {
        self.busy = true;
        self.asked = true;
        self.message.clear();
        Action::Store(command)
    }

    fn selected(&self) -> Option<&StoreRow> {
        self.rows.get(self.cursor.selected)
    }
}

impl Screen for StoreScreen {
    fn on_key(&mut self, key: Key) -> Action {
        let len = self.rows.len();
        match key {
            Key::Up => self.cursor.step(-1, len),
            Key::Down => self.cursor.step(1, len),
            Key::PageUp => self.cursor.step(-8, len),
            Key::PageDown => self.cursor.step(8, len),
            Key::Home => self.cursor.jump(false, len),
            Key::End => self.cursor.jump(true, len),
            _ if self.busy => {}
            Key::F(5) => return self.ask(String::new()),
            Key::Enter => {
                let Some(row) = self.selected() else {
                    return Action::None;
                };
                let command = match row.state {
                    StoreState::Available => format!("install {}", row.id),
                    StoreState::Update => "update".to_string(),
                    StoreState::Installed => format!("run {}", row.id),
                };
                return self.ask(command);
            }
            Key::Delete => {
                if let Some(row) = self.selected() {
                    if row.state != StoreState::Available {
                        let command = format!("remove {}", row.id);
                        return self.ask(command);
                    }
                }
            }
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("App store"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 30 || inner.h < 6 {
            return;
        }
        let top = inner.y + 1;
        let height = inner.h.saturating_sub(4);
        let first = self
            .cursor
            .selected
            .saturating_sub(height.saturating_sub(1));
        for (line, (i, row)) in self
            .rows
            .iter()
            .enumerate()
            .skip(first)
            .take(height)
            .enumerate()
        {
            let on = i == self.cursor.selected;
            let (fg, bg) = if on {
                (theme::bg(), theme::accent())
            } else {
                (theme::text(), theme::bg())
            };
            let state = match row.state {
                StoreState::Available => "",
                StoreState::Installed => "installed",
                StoreState::Update => "update",
            };
            let text = format!(
                "{:<24} {:<10} {state}",
                fit(&row.name, 24),
                fit(&row.version, 10),
            );
            g.text_fit(inner.x + 1, top + line, inner.w - 2, &text, fg, bg);
        }
        let status = if self.busy {
            "Working...".to_string()
        } else if !self.message.is_empty() {
            self.message.clone()
        } else if let Some(row) = self.selected() {
            let network = if row.network {
                "can use the network"
            } else {
                "no network"
            };
            // The network first: a long summary is cut at the edge.
            format!("{} MB, {network}: {}", row.size_mb, row.summary)
        } else {
            "The store offers no apps.".to_string()
        };
        g.text_fit(
            inner.x + 1,
            inner.y + inner.h - 2,
            inner.w - 2,
            &status.replace('\n', " "),
            theme::dim(),
            theme::bg(),
        );
    }

    fn hints(&self) -> String {
        "Enter install, update or run  Delete remove  F5 refresh".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, state: StoreState) -> StoreRow {
        StoreRow {
            id: id.into(),
            name: format!("The {id}"),
            version: "1.0.0".into(),
            summary: "keeps things".into(),
            size_mb: 3,
            network: true,
            state,
        }
    }

    #[test]
    fn enter_and_delete_ask_for_what_fits_the_row() {
        let mut s = StoreScreen::default();
        assert!(s.wants_first_load());
        assert!(!s.wants_first_load());
        assert_eq!(
            s.on_key(Key::Enter),
            Action::None,
            "busy until the list is in"
        );
        let rows = vec![
            row("new", StoreState::Available),
            row("old", StoreState::Update),
            row("here", StoreState::Installed),
        ];
        s.loaded(String::new(), Ok(rows.clone()));
        assert_eq!(s.on_key(Key::Delete), Action::None, "nothing to remove");
        assert_eq!(s.on_key(Key::Enter), Action::Store("install new".into()));
        assert_eq!(s.on_key(Key::F(5)), Action::None, "one thing at a time");
        s.loaded("done".into(), Ok(rows.clone()));
        s.on_key(Key::Down);
        assert_eq!(s.on_key(Key::Enter), Action::Store("update".into()));
        s.loaded(String::new(), Ok(rows.clone()));
        s.on_key(Key::Down);
        assert_eq!(s.on_key(Key::Enter), Action::Store("run here".into()));
        s.loaded(String::new(), Ok(rows.clone()));
        assert_eq!(s.on_key(Key::Delete), Action::Store("remove here".into()));
        s.loaded(String::new(), Ok(rows));
        assert_eq!(s.on_key(Key::F(5)), Action::Store(String::new()));
    }

    #[test]
    fn a_failure_is_shown_and_an_old_list_is_not() {
        let mut s = StoreScreen::default();
        s.loaded(String::new(), Ok(vec![row("a", StoreState::Available)]));
        s.loaded(
            "a was not installed.".into(),
            Err("The clock is not set.".into()),
        );
        assert!(s.rows.is_empty() && !s.busy);
        assert_eq!(s.message, "a was not installed. The clock is not set.");
    }
}
