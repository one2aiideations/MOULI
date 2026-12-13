//! To-do: a list of things to do. Type and press Enter to add; Enter or Space on an empty line
//! ticks the chosen one off. With a data disk the list is kept, otherwise it lasts until power-off
//! and the screen says so.

use crate::grid::{theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Cursor, Screen};
use crate::textstore::{escape, unescape};

/// Most items kept.
pub const MAX_ITEMS: usize = 500;
/// Longest item, in characters.
pub const MAX_TEXT: usize = 200;

/// One thing to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TodoItem {
    /// What to do.
    pub text: String,
    /// Whether it is done.
    pub done: bool,
}

/// The To-do screen.
#[derive(Debug, Clone, Default)]
pub struct TodoScreen {
    /// The list, in the order added.
    pub items: Vec<TodoItem>,
    input: String,
    cursor: Cursor,
    /// Whether a data disk keeps the list.
    pub kept: bool,
    dirty: bool,
    /// A message under the list.
    pub message: String,
}

impl TodoScreen {
    /// The list as the text to keep: one `[ ] text` or `[x] text` line per item.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.items
            .iter()
            .map(|i| format!("[{}] {}\n", if i.done { 'x' } else { ' ' }, escape(&i.text)))
            .collect()
    }

    /// Replaces the list with what [`Self::to_text`] wrote. Lines that are not items are skipped.
    pub fn load(&mut self, text: &str) {
        self.items = text
            .lines()
            .filter_map(|l| {
                let done = match l.get(..4)? {
                    "[x] " => true,
                    "[ ] " => false,
                    _ => return None,
                };
                let t: String = unescape(&l[4..]).chars().take(MAX_TEXT).collect();
                (!t.trim().is_empty()).then_some(TodoItem { text: t, done })
            })
            .take(MAX_ITEMS)
            .collect();
        self.cursor = Cursor::default();
        self.dirty = false;
    }

    /// True once after the list changed, so the host knows to keep it.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// The line being typed.
    #[must_use]
    pub fn input(&self) -> &str {
        &self.input
    }

    fn add(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.items.len() >= MAX_ITEMS {
            self.message = format!("The list is full ({MAX_ITEMS}). Remove something first.");
            return;
        }
        self.items.push(TodoItem { text, done: false });
        self.cursor.selected = self.items.len() - 1;
        self.input.clear();
        self.dirty = true;
        self.message.clear();
    }

    fn toggle(&mut self) {
        if let Some(i) = self.items.get_mut(self.cursor.selected) {
            i.done = !i.done;
            self.dirty = true;
        }
    }
}

impl Screen for TodoScreen {
    fn on_key(&mut self, key: Key) -> Action {
        let len = self.items.len();
        match key {
            Key::Char(' ') if self.input.is_empty() => self.toggle(),
            Key::Char(c) if !c.is_control() => {
                if self.input.chars().count() < MAX_TEXT {
                    self.input.push(c);
                }
                self.message.clear();
            }
            Key::Backspace => {
                self.input.pop();
            }
            Key::Esc => self.input.clear(),
            Key::Enter => {
                if self.input.trim().is_empty() {
                    self.toggle();
                } else {
                    self.add();
                }
            }
            Key::Up => self.cursor.step(-1, len),
            Key::Down => self.cursor.step(1, len),
            Key::PageUp => self.cursor.step(-8, len),
            Key::PageDown => self.cursor.step(8, len),
            Key::Home => self.cursor.jump(false, len),
            Key::End => self.cursor.jump(true, len),
            Key::Delete if self.cursor.selected < len => {
                let gone = self.items.remove(self.cursor.selected);
                self.cursor.clamp(self.items.len());
                self.dirty = true;
                self.message = format!("Removed: {}", gone.text);
            }
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("To-do"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 24 || inner.h < 6 {
            return;
        }
        let done = self.items.iter().filter(|i| i.done).count();
        let head = format!("{} to do, {done} done", self.items.len() - done);
        let keep = if self.kept {
            ""
        } else {
            "  (not kept after power-off: no data disk)"
        };
        g.text_fit(
            inner.x + 1,
            inner.y,
            inner.w - 2,
            &format!("{head}{keep}"),
            theme::dim(),
            theme::bg(),
        );
        let list_top = inner.y + 2;
        let list_h = inner.h.saturating_sub(5);
        if self.items.is_empty() {
            g.text(
                inner.x + 2,
                list_top,
                "Nothing yet. Type something below.",
                theme::dim(),
                theme::bg(),
            );
        } else {
            let top = self.cursor.window(list_h);
            for (i, item) in self.items.iter().enumerate().skip(top).take(list_h) {
                let y = list_top + (i - top);
                let sel = i == self.cursor.selected;
                let bg = if sel { theme::select() } else { theme::bg() };
                g.fill(Rect::new(inner.x, y, inner.w, 1), bg);
                let mark = if item.done { "[x]" } else { "[ ]" };
                let fg = if item.done {
                    theme::dim()
                } else {
                    theme::text()
                };
                g.text(inner.x + 1, y, mark, theme::accent(), bg);
                g.text_fit(inner.x + 5, y, inner.w - 6, &item.text, fg, bg);
            }
        }
        let foot = inner.y + inner.h;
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
        g.text_fit(
            inner.x + 1,
            foot - 1,
            inner.w - 2,
            &format!("Add: {}_", self.input),
            theme::text(),
            theme::bg(),
        );
    }

    fn hints(&self) -> String {
        "type + Enter add  Enter/Space tick  Up/Down choose  Delete remove  Esc clear".into()
    }

    fn copy_text(&self) -> Option<String> {
        if !self.input.is_empty() {
            return Some(self.input.clone());
        }
        self.items.get(self.cursor.selected).map(|i| i.text.clone())
    }

    fn cut_text(&mut self) -> Option<String> {
        (!self.input.is_empty()).then(|| std::mem::take(&mut self.input))
    }

    fn paste_text(&mut self, text: &str) {
        for c in text.chars().map(|c| if c.is_control() { ' ' } else { c }) {
            if self.input.chars().count() >= MAX_TEXT {
                break;
            }
            self.input.push(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(s: &mut TodoScreen, text: &str) {
        for c in text.chars() {
            s.on_key(Key::Char(c));
        }
        s.on_key(Key::Enter);
    }

    #[test]
    fn typing_and_enter_add_and_enter_or_space_on_an_empty_line_tick_off() {
        let mut s = TodoScreen::default();
        add(&mut s, "buy milk");
        add(&mut s, "call Asha");
        assert_eq!(s.items.len(), 2);
        assert_eq!(s.input(), "");
        s.on_key(Key::Enter);
        assert!(s.items[1].done, "the newest is chosen, so it is ticked");
        s.on_key(Key::Up);
        s.on_key(Key::Char(' '));
        assert!(s.items[0].done);
        s.on_key(Key::Enter);
        assert!(!s.items[0].done, "ticking again undoes it");
        // A space typed first does not start an item with a blank.
        s.on_key(Key::Char(' '));
        s.on_key(Key::Char('x'));
        assert_eq!(s.input(), "x");
        s.on_key(Key::Esc);
        assert_eq!(s.input(), "");
    }

    #[test]
    fn delete_removes_the_chosen_item_and_says_which() {
        let mut s = TodoScreen::default();
        add(&mut s, "a");
        add(&mut s, "b");
        s.on_key(Key::Up);
        s.on_key(Key::Delete);
        assert_eq!(
            s.items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(),
            ["b"]
        );
        assert!(s.message.contains("Removed: a"));
        s.on_key(Key::Delete);
        s.on_key(Key::Delete);
        assert!(s.items.is_empty());
    }

    #[test]
    fn the_list_is_kept_as_text_and_comes_back_the_same() {
        let mut s = TodoScreen::default();
        add(&mut s, "line \\ with a backslash");
        add(&mut s, "second");
        s.on_key(Key::Enter);
        let text = s.to_text();
        assert_eq!(text, "[ ] line \\\\ with a backslash\n[x] second\n");
        let mut t = TodoScreen::default();
        t.load(&text);
        assert_eq!(t.items, s.items);
        assert!(!t.take_dirty(), "loading is not a change");
        // Damaged lines are skipped; blank items and over-long ones are tamed.
        t.load(&format!(
            "junk\n[?] x\n[ ] \n[x] ok\n[ ] {}\n",
            "z".repeat(500)
        ));
        assert_eq!(t.items.len(), 2);
        assert_eq!(t.items[1].text.chars().count(), MAX_TEXT);
    }

    #[test]
    fn changes_set_dirty_once_and_limits_hold() {
        let mut s = TodoScreen::default();
        assert!(!s.take_dirty());
        add(&mut s, "x");
        assert!(s.take_dirty());
        assert!(!s.take_dirty());
        s.on_key(Key::Enter);
        assert!(s.take_dirty());
        for i in 0..MAX_ITEMS + 5 {
            add(&mut s, &format!("item {i}"));
        }
        assert_eq!(s.items.len(), MAX_ITEMS);
        assert!(s.message.contains("full"));
        s.paste_text(&"y".repeat(400));
        assert_eq!(s.input().chars().count(), MAX_TEXT);
    }

    #[test]
    fn copy_cut_and_paste_work_on_the_line_or_the_chosen_item() {
        let mut s = TodoScreen::default();
        assert_eq!(s.copy_text(), None);
        add(&mut s, "milk");
        assert_eq!(s.copy_text().as_deref(), Some("milk"));
        s.paste_text("two\nlines");
        assert_eq!(s.input(), "two lines");
        assert_eq!(s.cut_text().as_deref(), Some("two lines"));
        assert_eq!(s.cut_text(), None);
    }

    #[test]
    fn draws_empty_full_and_tiny_without_panicking_and_says_when_not_kept() {
        let mut s = TodoScreen::default();
        for (w, h) in [(80, 24), (24, 6), (10, 3), (200, 60)] {
            let mut g = Grid::new(w, h);
            s.draw(&mut g, Rect::new(0, 0, w, h));
        }
        add(&mut s, "buy milk");
        add(&mut s, "call Asha");
        s.on_key(Key::Enter);
        let mut g = Grid::new(70, 14);
        s.draw(&mut g, Rect::new(0, 0, 70, 14));
        let t = g.to_text();
        assert!(
            t.contains("1 to do, 1 done")
                && t.contains("not kept")
                && t.contains("[x] call Asha")
                && t.contains("Add: _"),
            "{t}"
        );
        s.kept = true;
        let mut g = Grid::new(70, 14);
        s.draw(&mut g, Rect::new(0, 0, 70, 14));
        assert!(!g.to_text().contains("not kept"));
    }
}
