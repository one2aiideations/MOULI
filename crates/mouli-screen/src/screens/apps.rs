//! Apps: everything MOULI has, with a search line.
//!
//! The host fills the list from the catalogue (`mouli_interface::Catalog`), so this screen holds
//! no list of its own. Typing narrows the list; every word must match somewhere. Enter opens the
//! selected entry if it has a screen, and says why it does not otherwise.

use crate::grid::{fit, theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Cursor, Screen, Tab};

/// One line of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppRow {
    /// Name shown.
    pub name: String,
    /// `application` or `tool`.
    pub kind: String,
    /// How far to trust it (`works`, `untested`, ...).
    pub status: String,
    /// One line about it.
    pub purpose: String,
    /// What a person might type to ask for it, shown under the list.
    pub examples: String,
    /// The screen it opens, if it has one.
    pub opens: Option<Tab>,
}

impl AppRow {
    fn haystack(&self) -> String {
        format!("{} {} {}", self.name, self.purpose, self.examples).to_lowercase()
    }
}

/// The Apps screen.
#[derive(Debug, Clone, Default)]
pub struct AppsScreen {
    /// Every entry, applications first.
    pub rows: Vec<AppRow>,
    /// What has been typed.
    pub query: String,
    /// The selection within the matching rows.
    pub cursor: Cursor,
    /// A message under the list.
    pub message: String,
}

impl AppsScreen {
    /// Replaces the list.
    pub fn set(&mut self, rows: Vec<AppRow>) {
        self.rows = rows;
        self.cursor = Cursor::default();
    }

    /// Indexes of the rows that match the query; all of them when it is empty.
    #[must_use]
    pub fn matching(&self) -> Vec<usize> {
        let words: Vec<String> = self
            .query
            .split_whitespace()
            .map(str::to_lowercase)
            .collect();
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                let h = r.haystack();
                words.iter().all(|w| h.contains(w.as_str()))
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// The selected row.
    #[must_use]
    pub fn selected(&self) -> Option<&AppRow> {
        self.matching()
            .get(self.cursor.selected)
            .and_then(|&i| self.rows.get(i))
    }
}

impl Screen for AppsScreen {
    fn on_key(&mut self, key: Key) -> Action {
        let len = self.matching().len();
        match key {
            Key::Up => self.cursor.step(-1, len),
            Key::Down => self.cursor.step(1, len),
            Key::PageUp => self.cursor.step(-8, len),
            Key::PageDown => self.cursor.step(8, len),
            Key::Home => self.cursor.jump(false, len),
            Key::End => self.cursor.jump(true, len),
            Key::Char(c) if !c.is_control() && self.query.chars().count() < 40 => {
                self.query.push(c);
                self.cursor = Cursor::default();
                self.message.clear();
            }
            Key::Backspace => {
                self.query.pop();
                self.cursor = Cursor::default();
            }
            Key::Esc => {
                self.query.clear();
                self.cursor = Cursor::default();
                self.message.clear();
            }
            Key::Enter => {
                let Some(row) = self.selected() else {
                    return Action::None;
                };
                match row.opens {
                    Some(tab) => return Action::Show(tab),
                    None => {
                        self.message = format!("{} does not open yet ({}).", row.name, row.status);
                    }
                }
            }
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("Apps"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 30 || inner.h < 8 {
            return;
        }
        let search = format!("Find: {}_", self.query);
        g.text_fit(
            inner.x + 1,
            inner.y,
            inner.w - 2,
            &search,
            theme::text(),
            theme::bg(),
        );
        let rows = self.matching();
        let list_top = inner.y + 2;
        let list_h = inner.h.saturating_sub(6);
        if rows.is_empty() {
            g.text(
                inner.x + 2,
                list_top,
                "Nothing matches.",
                theme::dim(),
                theme::bg(),
            );
        } else {
            let top = self.cursor.window(list_h);
            let name_w = 14usize.min(inner.w.saturating_sub(20));
            for (n, &i) in rows.iter().enumerate().skip(top).take(list_h) {
                let row = &self.rows[i];
                let y = list_top + (n - top);
                let sel = n == self.cursor.selected;
                let bg = if sel { theme::select() } else { theme::bg() };
                g.fill(Rect::new(inner.x, y, inner.w, 1), bg);
                g.text(
                    inner.x + 1,
                    y,
                    if sel { ">" } else { " " },
                    theme::accent(),
                    bg,
                );
                g.text_fit(
                    inner.x + 3,
                    y,
                    name_w,
                    &fit(&row.name, name_w),
                    theme::text(),
                    bg,
                );
                let col = inner.x + 4 + name_w;
                let status = format!("{:<10}", row.status);
                g.text(col, y, &status, theme::dim(), bg);
                let room = inner.w.saturating_sub(col - inner.x + 12);
                if room > 4 {
                    g.text_fit(
                        col + 11,
                        y,
                        room,
                        &fit(&row.purpose, room),
                        theme::dim(),
                        bg,
                    );
                }
            }
        }
        let foot = inner.y + inner.h;
        if let Some(row) = self.selected() {
            let line = format!("{} ({}). Try: {}", row.name, row.kind, row.examples);
            g.text_fit(
                inner.x + 1,
                foot - 3,
                inner.w - 2,
                &line,
                theme::text(),
                theme::bg(),
            );
        }
        if !self.message.is_empty() {
            g.text_fit(
                inner.x + 1,
                foot - 2,
                inner.w - 2,
                &self.message,
                theme::warn(),
                theme::bg(),
            );
        }
    }

    fn hints(&self) -> String {
        "type to search  Up/Down choose  Enter open  Esc clear".into()
    }

    fn paste_text(&mut self, text: &str) {
        for c in text.chars().filter(|c| !c.is_control()) {
            if self.query.chars().count() >= 40 {
                break;
            }
            self.query.push(c);
        }
        self.cursor = Cursor::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(name: &str, purpose: &str, examples: &str, opens: Option<Tab>) -> AppRow {
        AppRow {
            name: name.into(),
            kind: "application".into(),
            status: if opens.is_some() { "works" } else { "planned" }.into(),
            purpose: purpose.into(),
            examples: examples.into(),
            opens,
        }
    }

    fn screen() -> AppsScreen {
        let mut s = AppsScreen::default();
        s.set(vec![
            row(
                "Chat",
                "Talk to the model",
                "ask a question",
                Some(Tab::Chat),
            ),
            row(
                "Studio",
                "Documents and sheets",
                "new spreadsheet",
                Some(Tab::Studio),
            ),
            row("Calculator", "Do sums", "calculate 12 percent", None),
        ]);
        s
    }

    fn type_text(s: &mut AppsScreen, t: &str) {
        for c in t.chars() {
            s.on_key(Key::Char(c));
        }
    }

    #[test]
    fn typing_narrows_the_list_and_every_word_must_match() {
        let mut s = screen();
        assert_eq!(s.matching().len(), 3);
        type_text(&mut s, "spread");
        assert_eq!(s.selected().unwrap().name, "Studio");
        type_text(&mut s, " zebra");
        assert!(s.matching().is_empty() && s.selected().is_none());
        s.on_key(Key::Esc);
        assert_eq!(s.matching().len(), 3);
    }

    #[test]
    fn paste_fills_the_search_line_on_one_line_up_to_its_limit() {
        let mut s = screen();
        s.paste_text("spread\nsheet");
        assert_eq!(s.query, "spreadsheet");
        s.paste_text(&"x".repeat(100));
        assert_eq!(s.query.chars().count(), 40);
    }

    #[test]
    fn enter_opens_a_screen_or_says_it_does_not_open_yet() {
        let mut s = screen();
        s.on_key(Key::Down);
        assert_eq!(s.on_key(Key::Enter), Action::Show(Tab::Studio));
        s.on_key(Key::Down);
        assert_eq!(s.on_key(Key::Enter), Action::None);
        assert!(s.message.contains("does not open yet (planned)"));
        s.on_key(Key::Backspace);
        assert!(s.query.is_empty());
        let mut empty = AppsScreen::default();
        assert_eq!(empty.on_key(Key::Enter), Action::None);
    }

    #[test]
    fn draws_the_list_the_selection_and_tiny_areas_without_panicking() {
        let s = screen();
        for (w, h) in [(80, 24), (30, 8), (10, 3), (200, 60)] {
            let mut g = Grid::new(w, h);
            s.draw(&mut g, Rect::new(0, 0, w, h));
        }
        let mut g = Grid::new(80, 24);
        s.draw(&mut g, Rect::new(0, 0, 80, 24));
        let t = g.to_text();
        assert!(
            t.contains("Find: _") && t.contains("Chat") && t.contains("Calculator"),
            "{t}"
        );
        assert!(t.contains("Try: ask a question"), "{t}");
    }
}
